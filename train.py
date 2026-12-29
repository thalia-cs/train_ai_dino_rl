"""Train the dino with reinforcement learning: PPO, from scratch.

    python train.py                                    # saves to runs/rl
    python train.py --name one-frame --stack 1         # compare without stacking
    python train.py --device cuda                      # use an NVIDIA card

No teacher, no rule bot, no demonstrations. The agent only ever gets -1 for
crashing. Besides the models, runs/<name>/ gets metrics.csv and training.png.
"""

import argparse
import json
import time

import common  # noqa: F401  (sets up paths, must come first)
import numpy as np
import torch
from charts import CRASHES, TrainingLog
from common import RUNS_DIR, LinearSchedule, RescaledObservation
from fast_env import FastDinoVecEnv, FastGames
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecFrameStack

VALIDATION_GAMES = 256
VALIDATION_MAX_STEPS = 10_000


def validate(model, seed=1, games=VALIDATION_GAMES, max_steps=VALIDATION_MAX_STEPS):
    """Steps survived from a normal start, always playing the best action."""
    sim = FastGames(games, seed)
    frames = np.zeros((games, *model.observation_space.shape), np.float32)
    steps = np.full(games, max_steps)
    alive = np.ones(games, bool)
    for step in range(1, max_steps + 1):
        with torch.no_grad():
            frames = np.concatenate([frames[:, 19:], sim.observe()], axis=1)  # just the newest unless stacked
            obs = torch.from_numpy(frames).to(model.device)
            action = model.policy._predict(obs, deterministic=True).cpu().numpy()
        crashed = sim.step(action)
        steps[crashed & alive] = step
        alive &= ~crashed
        if not alive.any():
            break
    return steps


class SaveBest(BaseCallback):
    """Tests the agent now and then, keeps the best one and the charts."""

    def __init__(self, out_dir, every):
        super().__init__()
        self.log = TrainingLog(out_dir)
        self.out_dir = out_dir
        self.every = every
        self.next = every
        self.best = -1
        self.started = time.time()

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        row = self._training_numbers()
        if self.num_timesteps < self.next:
            if row:
                self.log.add(self.num_timesteps, **row)
            return
        self.next += self.every
        self.test(row)

    def _training_numbers(self):
        env = self.training_env
        if not env.lengths:
            return {}
        # what SB3 noted down during the update that just finished
        update = self.model.logger.name_to_value
        row = {
            "game_length": np.mean(env.lengths),
            "fast_fall": env.fast_fall / max(env.airtime, 1),
            **dict(zip(CRASHES, env.crashes)),
            "entropy": -update["train/entropy_loss"],
            "explained_variance": update["train/explained_variance"],
            "policy_change": update["train/approx_kl"],
        }
        env.clear_stats()
        return {name: round(float(value), 5) for name, value in row.items()}

    def test(self, row):
        steps = validate(self.model)
        self.log.add(
            self.num_timesteps,
            **row,
            validation_mean=round(float(steps.mean()), 1),
            validation_worst=int(steps.min()),
            validation_survived=round(float(np.mean(steps >= VALIDATION_MAX_STEPS)), 4),
        )
        self.log.save()
        marker = ""
        if steps.mean() >= self.best:  # on a tie the later one, it has practised more
            self.best = steps.mean()
            self.model.save(self.out_dir / "best_model")
            marker = "  <- new best, saved"
        print(
            f"[{self.num_timesteps:>12,}] validation mean {steps.mean():6.0f}  worst {steps.min():6d}"
            f"  survived {np.mean(steps >= VALIDATION_MAX_STEPS):4.0%}"
            f"  ({(time.time() - self.started) / 60:.1f} min){marker}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="rl")
    parser.add_argument("--timesteps", type=float, default=20e6)
    parser.add_argument("--n-envs", type=int, default=1024)
    parser.add_argument("--n-steps", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.98)
    parser.add_argument("--ent-coef", type=float, default=0.0003)
    parser.add_argument("--eval-every", type=float, default=2e6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start-max", type=int, default=10_000, help="episodes start at a random score up to this")
    parser.add_argument("--retry-share", type=float, default=0.0,
                        help="share of the games that practise the moments before recent crashes")
    parser.add_argument("--stack", type=int, default=3, help="show the network this many frames at once")
    parser.add_argument("--device", default="cpu", help="cuda to use an NVIDIA card")
    parser.add_argument("--raw", action="store_true", help="feed the 19 numbers in unscaled, for comparison")
    args = parser.parse_args()

    out_dir = RUNS_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({**vars(args), "algo": "ppo", "frame_skip": 1}, indent=2) + "\n")

    policy_kwargs = {"net_arch": [128, 128]}
    if not args.raw:
        policy_kwargs["features_extractor_class"] = RescaledObservation
    env = FastDinoVecEnv(args.n_envs, args.seed, random_start_max=args.start_max, retry_share=args.retry_share)
    if args.stack > 1:
        env = VecFrameStack(env, args.stack)
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.epochs,
        learning_rate=LinearSchedule(args.lr),
        gamma=args.gamma,
        ent_coef=args.ent_coef,
        policy_kwargs=policy_kwargs,
        seed=args.seed,
        device=args.device,
    )
    tester = SaveBest(out_dir, int(args.eval_every))
    model.learn(int(args.timesteps), callback=tester)
    model.save(out_dir / "final_model")
    tester.test(tester._training_numbers())
    print(f"done, model, numbers and charts in {out_dir}/")


if __name__ == "__main__":
    main()
