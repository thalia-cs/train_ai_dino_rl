"""My first try: PPO and DQN one real game at a time. It got stuck, use train.py.

Kept because the README talks about it.

    python first_try.py                          # saves to runs/ppo
    python first_try.py --algo dqn --name dqn
    python first_try.py --bc-steps 200000        # start from a copy of the rule bot
"""

import argparse
import json
import time

import common  # noqa: F401  (sets up paths, must come first)
import gymnasium as gym
import numpy as np
import torch
from charts import TrainingLog
from common import ENV_ID, RUNS_DIR, LinearSchedule, make_env, rule_bot, score
from dino_env import state_to_observation
from main import MAX_GAME_SPEED, START_SPEED
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

# Separate from the final evaluation levels in common.EVAL_SEEDS.
VALIDATION_SEEDS = range(20_000, 20_010)
VALIDATION_MAX_STEPS = 10_000


class RandomStart(gym.Wrapper):
    """Start some episodes mid-game, at a random score.

    Without this the agent spends most of its time in the first 300 points,
    where there are no birds yet, learns "see obstacle -> jump", and then
    keeps jumping into high birds forever (my first runs got stuck at ~650
    steps, 26 of 30 deaths were high birds).
    """

    def __init__(self, env, chance, max_score):
        super().__init__(env)
        self.chance = chance
        self.max_score = max_score

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        if self.np_random.random() < self.chance:
            game = self.env.unwrapped._env.game
            game.points = int(self.np_random.integers(0, self.max_score))
            game.game_speed = min(START_SPEED + game.points // 100, MAX_GAME_SPEED)
            obs = np.asarray(state_to_observation(game.get_state()), dtype=np.float32)
        return obs, info


class SaveBest(BaseCallback):
    def __init__(self, out_dir, frame_skip, every):
        super().__init__()
        self.log = TrainingLog(out_dir)
        self.out_dir = out_dir
        self.frame_skip = frame_skip
        self.every = every
        self.next_eval = every
        self.best = -1

    def _on_step(self):
        if self.num_timesteps < self.next_eval:
            return True
        self.next_eval += self.every

        results = score(
            lambda obs, info: int(self.model.predict(obs, deterministic=True)[0]),
            frame_skip=self.frame_skip,
            seeds=VALIDATION_SEEDS,
            max_steps=VALIDATION_MAX_STEPS,
        )
        mean = sum(results) / len(results)
        self.logger.record("eval/mean_steps", mean)
        self.logger.record("eval/worst_steps", min(results))
        self.log.add(self.num_timesteps, validation_mean=mean, validation_worst=min(results))
        self.log.save()
        marker = ""
        if mean > self.best:
            self.best = mean
            self.model.save(self.out_dir / "best_model")
            marker = "  <- new best, saved"
        print(f"[{self.num_timesteps:>10,}] validation mean {mean:7.0f}  worst {min(results):6d}{marker}", flush=True)
        return True


def pretrain_from_rule_bot(model, args, demo_steps, epochs=30):
    """Behaviour cloning: teach the PPO policy to copy the rule bot first.

    Also fits the value head on the demo returns, otherwise the random critic
    wrecks the copied policy in the first few PPO updates.
    """
    env = RandomStart(
        make_env(args.frame_skip, max_steps=VALIDATION_MAX_STEPS),
        chance=args.random_start,
        max_score=args.random_start_max,
    )
    observations, actions, returns = [], [], []
    obs, info = env.reset(seed=args.seed)
    episode_rewards = []
    while len(observations) < demo_steps:
        action = rule_bot(obs, info)
        observations.append(obs)
        actions.append(action)
        obs, reward, terminated, truncated, info = env.step(action)
        episode_rewards.append(reward)
        if terminated or truncated:
            episode_returns, ret = [], 0.0
            for r in reversed(episode_rewards):
                ret = r + args.gamma * ret
                episode_returns.append(ret)
            returns.extend(reversed(episode_returns))
            episode_rewards = []
            obs, info = env.reset()
    # drop the unfinished episode
    observations, actions = observations[: len(returns)], actions[: len(returns)]
    env.close()

    policy = model.policy
    obs_t = torch.as_tensor(np.array(observations), device=policy.device)
    act_t = torch.as_tensor(actions, device=policy.device)
    ret_t = torch.as_tensor(returns, dtype=torch.float32, device=policy.device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)
    print(f"behaviour cloning on {len(act_t):,} rule-bot steps", flush=True)
    for epoch in range(epochs):
        order = torch.randperm(len(act_t))
        for start in range(0, len(order), 1024):
            idx = order[start : start + 1024]
            values, log_prob, _ = policy.evaluate_actions(obs_t[idx], act_t[idx])
            value_loss = torch.nn.functional.mse_loss(values.flatten(), ret_t[idx])
            loss = -log_prob.mean() + 1e-4 * value_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        predicted = policy.get_distribution(obs_t).distribution.probs.argmax(1)
    print(f"  copies the rule bot {float((predicted == act_t).float().mean()):.1%} of the time", flush=True)


def build_model(args, env):
    common_kwargs = dict(
        gamma=args.gamma,
        policy_kwargs={"net_arch": [256, 256]},
        tensorboard_log=str(RUNS_DIR / "tb"),
        seed=args.seed,
        verbose=0,
    )
    if args.algo == "dqn":
        return DQN(
            "MlpPolicy",
            env,
            learning_rate=args.lr,
            buffer_size=500_000,
            learning_starts=20_000,
            batch_size=256,
            train_freq=4,
            target_update_interval=10_000,
            exploration_fraction=0.1,
            exploration_final_eps=0.01,
            **common_kwargs,
        )
    return PPO(
        "MlpPolicy",
        env,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=10,
        learning_rate=LinearSchedule(args.lr) if args.lr_decay else args.lr,
        gae_lambda=0.95,
        ent_coef=args.ent_coef,
        **common_kwargs,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="ppo")
    parser.add_argument("--algo", choices=("ppo", "dqn"), default="ppo")
    parser.add_argument("--timesteps", type=float, default=10e6)
    parser.add_argument("--frame-skip", type=int, default=4)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--eval-every", type=float, default=500_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--random-start", type=float, default=0.5,
                        help="share of training episodes that start at a random score")
    parser.add_argument("--random-start-max", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-decay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--n-steps", type=int, default=512, help="PPO rollout length per env")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--bc-steps", type=int, default=0,
                        help="PPO only: first copy the rule bot for this many demo steps")
    args = parser.parse_args()

    out_dir = RUNS_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n")

    env = make_vec_env(
        ENV_ID,
        n_envs=args.n_envs,
        seed=args.seed,
        vec_env_cls=SubprocVecEnv,
        wrapper_class=RandomStart,
        wrapper_kwargs={"chance": args.random_start, "max_score": args.random_start_max},
        # Cap episodes so one great run can't hog a whole rollout.
        env_kwargs={"frame_skip": args.frame_skip, "max_steps": VALIDATION_MAX_STEPS},
    )
    model = build_model(args, env)
    if args.bc_steps:
        if args.algo != "ppo":
            parser.error("--bc-steps only works with PPO")
        pretrain_from_rule_bot(model, args, args.bc_steps)

    started = time.time()
    model.learn(
        total_timesteps=int(args.timesteps),
        callback=SaveBest(out_dir, args.frame_skip, int(args.eval_every)),
        tb_log_name=args.name,
    )
    model.save(out_dir / "final_model")
    env.close()
    print(f"done in {(time.time() - started) / 60:.1f} min, models in {out_dir}/")


if __name__ == "__main__":
    main()
