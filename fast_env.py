"""The dinosaur game again, but as NumPy arrays: thousands of games at once.

The real game runs one level at a time, which is far too slow for the number
of steps PPO needs here. This copies its rules exactly (test_train_ai.py plays
both side by side) and gives the same 19-number observation. Only the random
generator differs, so levels follow the same rules but aren't the same levels.

Used for training only. Scores always come from the real game.
"""

import common  # noqa: F401  (sets up paths, must come first)
import gymnasium as gym
import main as game
import numpy as np
import pygame
from main import Dinosaur as Dino
from main import Obstacle
from stable_baselines3.common.vec_env import VecEnv

SLOTS = 5  # more obstacles than ever fit on screen
FAR = 10**6  # x of an empty slot
SMALL, LARGE, BIRD = range(3)  # same order as Obstacle.KINDS


def _sizes():
    pygame.init()
    assets = game.load_assets()
    dino = np.array([
        [image.get_size() for image in assets["running"]],
        [image.get_size() for image in assets["ducking"]],
        [assets["jumping"].get_size()] * 2,
    ])
    # [kind][picture]; a bird always keeps the hitbox of its first picture
    obstacles = np.array([
        [image.get_size() for image in assets["small_cactus"]],
        [image.get_size() for image in assets["large_cactus"]],
        [assets["bird"][0].get_size()] * 3,
    ])
    return dino, obstacles


class FastGames:
    """`n` independent games. step() advances all of them by one step."""

    def __init__(self, n, seed=None):
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.dino_sizes, self.obstacle_sizes = _sizes()
        self.bird_y = np.array(list(Obstacle.BIRD_Y.values()))
        self.points = np.zeros(n, np.int64)
        self.speed = np.zeros(n, np.int64)
        self.y = np.zeros(n, np.int64)
        self.w = np.zeros(n, np.int64)
        self.h = np.zeros(n, np.int64)
        self.vel = np.zeros(n)
        self.jumping = np.zeros(n, bool)
        self.ducking = np.zeros(n, bool)
        self.anim = np.zeros(n, np.int64)
        self.gap = np.zeros(n, np.int64)
        # obstacles, oldest first: x, y, width, height, kind
        self.ob = np.zeros((n, SLOTS, 5), np.int64)
        self.count = np.zeros(n, np.int64)
        self.reset(np.arange(n))

    def reset(self, which, points=0):
        self.points[which] = points
        self.speed[which] = np.minimum(game.START_SPEED + self.points[which] // 100, game.MAX_GAME_SPEED)
        self.y[which] = Dino.Y_POS
        self.w[which], self.h[which] = self.dino_sizes[0, 0]
        self.vel[which] = Dino.JUMP_VEL
        self.jumping[which] = self.ducking[which] = False
        self.anim[which] = self.gap[which] = self.count[which] = 0
        self.ob[which] = (FAR, 0, 0, 0, 0)

    def step(self, action):
        """Returns which games crashed. Those stay as they are until reset()."""
        self._move_dino(action)
        self._spawn()
        self.ob[:, :, 0] -= self.speed[:, None] * (self.ob[:, :, 0] < FAR)
        x, y, w, h = (self.ob[:, :, i] for i in range(4))
        crashed = (
            (x < (Dino.X_POS + self.w)[:, None]) & (x + w > Dino.X_POS)
            & (y < (self.y + self.h)[:, None]) & (y + h > self.y[:, None])
        ).any(1)

        gone = np.flatnonzero((x[:, 0] + w[:, 0] < 0) & (self.count > 0))
        if len(gone):
            self.ob[gone, :-1] = self.ob[gone, 1:]
            self.ob[gone, -1] = (FAR, 0, 0, 0, 0)
            self.count[gone] -= 1

        self.points += ~crashed
        faster = ~crashed & (self.points % 100 == 0)
        self.speed = np.minimum(self.speed + faster, game.MAX_GAME_SPEED)
        return crashed

    STATE = ("points", "speed", "y", "w", "h", "vel", "jumping", "ducking", "anim", "gap", "ob", "count")

    def save(self):
        """Everything about all games, except the random generator."""
        return {name: getattr(self, name).copy() for name in self.STATE}

    def load(self, which, state):
        for name, values in state.items():
            getattr(self, name)[which] = values

    def hit(self, which):
        """What each crashed game ran into: 0 cactus, 1 low, 2 middle, 3 high bird."""
        x, y, w, _, kind = np.moveaxis(self.ob[which], 2, 0)
        touching = (x < (Dino.X_POS + self.w[which])[:, None]) & (x + w > Dino.X_POS)
        rows, first = np.arange(len(which)), touching.argmax(1)
        height = np.searchsorted(-self.bird_y, -y[rows, first])  # bird_y goes low, mid, high
        return np.where(kind[rows, first] == BIRD, 1 + height, 0)

    def _move_dino(self, action):
        was_jumping = self.jumping.copy()
        duck, jump = action == game.DUCK, action == game.JUMP

        air = was_jumping
        vel = np.where(air & duck, np.maximum(self.vel - Dino.FAST_FALL_ACCEL, Dino.MAX_FAST_FALL_VEL), self.vel)
        # pygame rounds .5 up when it stores a position
        y = np.where(air, np.floor(self.y - vel * 4 + 0.5).astype(np.int64), self.y)
        landed = air & (y >= Dino.Y_POS)
        flying = air & ~landed
        vel = np.where(flying, np.maximum(vel - Dino.GRAVITY, Dino.MAX_FAST_FALL_VEL), vel)

        takeoff = jump & ~was_jumping
        ground = ~flying & ~takeoff
        self.vel = np.where(takeoff, Dino.JUMP_VEL, np.where(landed, 0.0, vel))
        self.jumping = flying | takeoff
        self.ducking = np.where(ground, duck, np.where(takeoff, False, self.ducking))
        self.y = np.where(flying, y, np.where(ground & duck, Dino.Y_POS_DUCK, Dino.Y_POS))
        # In the air the hitbox keeps the size of the jumping picture.
        posture = np.where(ground, duck.astype(np.int64), 2)
        size = self.dino_sizes[posture, self.anim // 5]
        self.w, self.h = size[:, 0], size[:, 1]
        self.anim = np.where(ground, (self.anim + 1) % 10, self.anim)

    def _spawn(self):
        last = self.ob[np.arange(self.n), np.maximum(self.count - 1, 0)]
        room = (self.count == 0) | (last[:, 0] + last[:, 2] < game.SCREEN_WIDTH - self.gap)
        new = np.flatnonzero(room)
        if len(new) == 0:
            return
        rng, k = self.rng, len(new)
        kind = (rng.random(k) * np.where(self.points[new] >= game.BIRD_MIN_SCORE, 3, 2)).astype(np.int64)
        size = self.obstacle_sizes[kind, rng.integers(0, 3, k)]
        y = np.choose(kind, [
            Obstacle.CACTUS_Y["small_cactus"],
            Obstacle.CACTUS_Y["large_cactus"],
            self.bird_y[rng.integers(0, 3, k)],
        ])
        self.ob[new, self.count[new]] = np.stack(
            [np.full(k, game.SCREEN_WIDTH), y, size[:, 0], size[:, 1], kind], axis=1
        )
        self.count[new] += 1

        speed = self.speed[new]
        progress = (speed - game.START_SPEED) / (game.MAX_GAME_SPEED - game.START_SPEED)
        shortest = game.MIN_GAP_STEPS_EASY - (game.MIN_GAP_STEPS_EASY - game.MIN_GAP_STEPS_HARD) * progress
        self.gap[new] = ((shortest + rng.random(k) * game.GAP_SPREAD_STEPS) * speed).astype(np.int64)

    def observe(self):
        """Same numbers as dino_env.state_to_observation(), one row per game."""
        obs = np.zeros((self.n, 19), np.float32)
        obs[:, 0] = self.y / game.SCREEN_HEIGHT
        obs[:, 1] = np.where(self.jumping, self.vel, 0) / abs(Dino.MAX_FAST_FALL_VEL)
        obs[:, 2] = self.jumping
        obs[:, 3] = self.ducking
        obs[:, 4] = self.speed / game.MAX_GAME_SPEED
        # At most one obstacle can be behind the dino but still on screen.
        behind = ((self.count > 0) & (self.ob[:, 0, 0] + self.ob[:, 0, 2] < Dino.X_POS)).astype(np.int64)
        rows = np.arange(self.n)
        for i in range(2):
            x, y, w, h, kind = self.ob[rows, behind + i].T
            there = x < FAR
            distance = np.clip(x - Dino.X_POS - self.w, 0, game.SCREEN_WIDTH) / game.SCREEN_WIDTH
            at = 5 + 7 * i
            obs[:, at] = np.where(there, distance, 1.0)
            obs[:, at + 1] = y / game.SCREEN_HEIGHT
            obs[:, at + 2] = w / game.SCREEN_WIDTH
            obs[:, at + 3] = h / game.SCREEN_HEIGHT
            for k in (SMALL, LARGE, BIRD):
                obs[:, at + 4 + k] = there & (kind == k)
        return obs


class FastDinoVecEnv(VecEnv):
    """FastGames for Stable-Baselines3.

    Reward is 0 per step and -1 for crashing. Games start at a random score up
    to `random_start_max`, otherwise early agents would never live long enough
    to meet birds or high speed. They never see anyone else play.

    A `retry_share` of the games does something else: it goes back to a moment
    22-30 steps before a recent crash and tries again. The obstacle that caused
    the crash isn't on screen yet at that point, but the short gap in front of
    it is already decided, so this is practice for exactly the spots that go
    wrong. What counts as a hard spot changes along with the agent.
    """

    RETRY_BACK = (22, 30)  # steps before the crash
    RETRY_STEPS = 80  # long enough to get past the hard part
    RETRY_POOL = 4096  # only the most recent crashes

    def __init__(self, n_envs, seed=None, random_start_max=10_000, max_steps=2000, retry_share=0.0):
        super().__init__(
            n_envs,
            gym.spaces.Box(-1.0, 1.0, (19,), np.float32),
            gym.spaces.Discrete(3),
        )
        self.games = FastGames(n_envs, seed)
        self.random_start_max = random_start_max
        self.steps = np.zeros(n_envs, np.int64)
        self.retries = np.arange(n_envs) < round(n_envs * retry_share)
        self.limit = np.where(self.retries, self.RETRY_STEPS, max_steps)
        self.history = [None] * (self.RETRY_BACK[1] + 1)
        self.clock = 0
        self.pool = None
        self.pooled = 0
        self.clear_stats()

    def clear_stats(self):
        """Numbers for the charts, from the normal games only."""
        self.lengths = []
        self.crashes = np.zeros(4, np.int64)  # cactus, low, middle and high bird
        self.airtime = self.fast_fall = 0

    def _restart(self, which):
        self.steps[which] = 0
        points = self.games.rng.integers(0, self.random_start_max + 1, len(which))
        self.games.reset(which, points)
        again = which[self.retries[which]]
        if self.pooled and len(again):
            chosen = self.games.rng.integers(0, min(self.pooled, self.RETRY_POOL), len(again))
            self.games.load(again, {name: values[chosen] for name, values in self.pool.items()})

    def _remember(self, crashed):
        """Put the moment before each crash in the pool."""
        low, high = self.RETRY_BACK
        which = np.flatnonzero(crashed & (self.steps > high))
        if len(which) == 0:
            return
        back = self.games.rng.integers(low, high + 1, len(which))
        if self.pool is None:
            self.pool = {name: np.repeat(values[:1], self.RETRY_POOL, axis=0) for name, values in self.history[0].items()}
        for steps_back in np.unique(back):
            some = which[back == steps_back]
            past = self.history[(self.clock - steps_back) % len(self.history)]
            slots = (self.pooled + np.arange(len(some))) % self.RETRY_POOL
            for name, values in past.items():
                self.pool[name][slots] = values[some]
            self.pooled += len(some)

    def reset(self):
        self._restart(np.arange(self.num_envs))
        return self.games.observe()

    def step_async(self, actions):
        self._actions = np.asarray(actions)

    def step_wait(self):
        if self.retries.any():
            self.history[self.clock % len(self.history)] = self.games.save()
        normal = ~self.retries
        flying = self.games.jumping & normal
        self.airtime += flying.sum()
        self.fast_fall += (flying & (self._actions == game.DUCK)).sum()

        crashed = self.games.step(self._actions)
        self.steps += 1
        truncated = ~crashed & (self.steps >= self.limit)
        done = crashed | truncated
        obs = self.games.observe()
        infos = [{} for _ in range(self.num_envs)]
        over = np.flatnonzero(done)
        if len(over):
            for i in over:
                infos[i] = {"terminal_observation": obs[i].copy(), "TimeLimit.truncated": bool(truncated[i])}
            self.lengths.extend(self.steps[done & normal].tolist())
            self.crashes += np.bincount(self.games.hit(np.flatnonzero(crashed & normal)), minlength=4)
            if self.retries.any():
                self.clock += 1  # so the state before this step counts as 1 back
                self._remember(crashed)
                self.clock -= 1
            self._restart(over)
            obs = self.games.observe()
        self.clock += 1
        return obs, -crashed.astype(np.float32), done, infos

    def close(self):
        pass

    def seed(self, seed=None):
        self.games.rng = np.random.default_rng(seed)
        return [seed] * self.num_envs

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None)] * len(self._get_indices(indices))

    def set_attr(self, attr_name, value, indices=None):
        raise NotImplementedError

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))
