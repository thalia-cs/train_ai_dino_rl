import os
import pickle
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import charts
import common
import gymnasium as gym
import numpy as np
import pygame
import torch
from charts import TrainingLog
from common import DEFAULT_MODEL, GAME_FOLDER_NAMES, LinearSchedule, find_game, load_model, make_env, model_frames, score
from dino_env import rule_based_policy, state_to_observation
from fast_env import FastDinoVecEnv, FastGames
from main import (
    GAP_SPREAD_STEPS,
    MIN_GAP_STEPS_HARD,
    SCREEN_WIDTH,
    Game,
    Obstacle,
    load_assets,
)


class FindGameTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.parent = Path(folder.name)
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("DINO_GAME_DIR", None)

    def add_game(self, name):
        folder = self.parent / name
        folder.mkdir()
        (folder / "dino_env.py").touch()
        return folder

    def test_every_folder_name_is_found(self):
        for name in GAME_FOLDER_NAMES:
            with self.subTest(name=name):
                folder = self.add_game(name)
                self.assertEqual(find_game(self.parent), folder)
                (folder / "dino_env.py").unlink()

    def test_environment_variable_wins(self):
        self.add_game(GAME_FOLDER_NAMES[0])
        custom = self.add_game("somewhere-else")
        os.environ["DINO_GAME_DIR"] = str(custom)
        self.assertEqual(find_game(self.parent), custom)

    def test_missing_game_says_what_to_do(self):
        with self.assertRaises(SystemExit) as caught:
            find_game(self.parent)
        self.assertIn("git clone " + common.GAME_URL, str(caught.exception))


class FastEnvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pygame.init()
        cls.assets = load_assets()

    def play_both(self, seed, points, policy, steps=1500):
        """Play the real and the fast game side by side, returns steps played."""
        real = Game(self.assets, seed=seed)
        real.points = points
        real.game_speed = min(20 + points // 100, 50)
        fast = FastGames(1)
        fast.reset(np.array([0]), points)
        rng = random.Random(seed)

        for step in range(steps):
            seen = {id(o) for o in real.obstacles}
            action = policy(real.get_state(), rng)
            crashed = real.update(action)
            new = [o for o in real.obstacles if id(o) not in seen]

            # The random generators differ, so hand over what the real game spawned.
            def spawn():
                last = fast.ob[0, max(fast.count[0] - 1, 0)]
                room = fast.count[0] == 0 or last[0] + last[2] < SCREEN_WIDTH - fast.gap[0]
                self.assertEqual(room, bool(new))
                for o in new:
                    kind = Obstacle.KINDS.index(o.kind)
                    fast.ob[0, fast.count[0]] = (SCREEN_WIDTH, o.rect.y, o.rect.w, o.rect.h, kind)
                    fast.count[0] += 1
                    fast.gap[0] = real.next_gap

            fast._spawn = spawn
            self.assertEqual(fast.step(np.array([action]))[0], crashed, f"seed {seed} step {step}")
            if crashed:
                return step
            np.testing.assert_allclose(
                fast.observe()[0], state_to_observation(real.get_state()), atol=1e-6, err_msg=f"seed {seed} step {step}"
            )
        return steps

    def test_same_as_the_real_game_with_random_actions(self):
        for seed in range(40):
            self.play_both(seed, (0, 300, 1500, 2950, 5000)[seed % 5], lambda state, rng: rng.choice([0, 0, 0, 1, 2]))

    def test_same_as_the_real_game_in_long_games(self):
        played = sum(self.play_both(seed, seed * 700, lambda state, rng: rule_based_policy(state)) for seed in range(6))
        self.assertGreater(played, 5000)

    def test_obstacles_follow_the_same_rules(self):
        games = FastGames(4000, seed=0)
        games.reset(np.arange(4000), 5000)
        games._spawn()
        kinds = np.bincount(games.ob[:, 0, 4], minlength=3) / 4000
        np.testing.assert_allclose(kinds, 1 / 3, atol=0.04)
        birds = games.ob[games.ob[:, 0, 4] == 2, 0, 1]
        self.assertEqual(set(birds.tolist()), set(Obstacle.BIRD_Y.values()))
        self.assertGreaterEqual(games.gap.min(), MIN_GAP_STEPS_HARD * 50)
        self.assertLess(games.gap.max(), (MIN_GAP_STEPS_HARD + GAP_SPREAD_STEPS) * 50)

        games.reset(np.arange(4000), 0)
        games._spawn()
        self.assertEqual(set(games.ob[:, 0, 4].tolist()), {0, 1})  # no birds early on

    def test_retries_start_shortly_before_a_crash(self):
        env = FastDinoVecEnv(64, seed=0, retry_share=0.5)
        env.RETRY_BACK = (25, 25)
        env.reset()
        rng = np.random.default_rng(0)
        past, checked = [], 0
        for step in range(400):
            past.append(env.games.save())
            steps, pooled = env.steps + 1, env.pooled
            _, rewards, _, _ = env.step(rng.integers(0, 3, 64) if step % 3 == 0 else np.zeros(64, int))
            for i, which in enumerate(np.flatnonzero((rewards < 0) & (steps > 25))):
                for name, values in past[-25].items():
                    np.testing.assert_array_equal(env.pool[name][(pooled + i) % env.RETRY_POOL], values[which])
                checked += 1
        self.assertGreater(checked, 20)

    def test_vec_env_only_punishes_crashing(self):
        env = FastDinoVecEnv(64, seed=0, max_steps=50)
        env.reset()
        crashes = timeouts = 0
        for _ in range(200):
            _, rewards, dones, infos = env.step(np.zeros(64, int))
            for reward, done, info in zip(rewards, dones, infos):
                self.assertEqual("terminal_observation" in info, bool(done))
                if done:
                    self.assertEqual(reward, 0 if info["TimeLimit.truncated"] else -1)
                    crashes += reward < 0
                    timeouts += reward == 0
                else:
                    self.assertEqual(reward, 0)
        self.assertGreater(crashes, 0)
        self.assertGreater(timeouts, 0)


class FrameTests(unittest.TestCase):
    def test_newest_frame_comes_last(self):
        plain, stacked = make_env(1, 100), make_env(1, 100, frames=3)
        first, _ = plain.reset(seed=4)
        obs, _ = stacked.reset(seed=4)
        np.testing.assert_array_equal(obs, np.concatenate([np.zeros(38), first]))
        frames = [np.zeros(19), np.zeros(19), first]
        for action in (0, 1, 0, 0, 2):
            frames.append(plain.step(action)[0])
            np.testing.assert_array_equal(stacked.step(action)[0], np.concatenate(frames[-3:]))

    def test_rescaling_treats_every_frame_the_same(self):
        space = gym.spaces.Box(-1, 1, (57,), np.float32)
        obs = torch.rand(5, 57)
        together = common.RescaledObservation(space)(obs)
        alone = [common.RescaledObservation(gym.spaces.Box(-1, 1, (19,), np.float32))(part) for part in obs.split(19, 1)]
        torch.testing.assert_close(together, torch.cat(alone, 1))
        self.assertTrue(torch.isfinite(common.RescaledObservation(space)(torch.zeros(1, 57))).all())


class ChartTests(unittest.TestCase):
    def test_writes_numbers_and_picture(self):
        with tempfile.TemporaryDirectory() as folder:
            log = TrainingLog(folder)
            log.add(1000, game_length=20.5, crash_cactus=3, crash_low_bird=1)
            log.add(2000, game_length=30.0, crash_cactus=0, crash_low_bird=0, validation_mean=50)
            log.save()
            x_label, series = charts.read(folder)
            self.assertEqual(x_label, "training steps")
            self.assertEqual(series["game_length"], ((1000, 2000), (20.5, 30.0)))
            self.assertEqual(series["validation_mean"], ((2000,), (50,)))
            self.assertEqual(charts.crash_rates(series)[0], ("cactus", ((1000, 2000), [3000, 1500])))
            charts.draw([folder, folder], Path(folder) / "comparison.png")
            for name in ("training.png", "comparison.png"):
                self.assertGreater((Path(folder) / name).stat().st_size, 10_000)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model(DEFAULT_MODEL)

    def test_shipped_model_plays_well(self):
        results = score(
            lambda obs, info: int(self.model.predict(obs, deterministic=True)[0]),
            seeds=range(10_000, 10_003),
            max_steps=3000,
            frames=model_frames(self.model),
        )
        self.assertEqual(results, [3000] * 3)

    def test_schedule_is_saved_by_name_not_as_bytecode(self):
        schedule = pickle.loads(pickle.dumps(LinearSchedule(0.1)))
        self.assertAlmostEqual(schedule(1.0), 0.1)
        self.assertAlmostEqual(schedule(0.5), 0.05)
        self.assertEqual(LinearSchedule.__module__, "common")


if __name__ == "__main__":
    unittest.main()
