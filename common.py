"""Shared bits: find the game, build envs, score agents on fixed levels."""

import json
import os
import sys
from pathlib import Path

# Training and evaluation never need a window. play.py sets DINO_SHOW_WINDOW.
if not os.environ.get("DINO_SHOW_WINDOW"):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

GAME_URL = "https://github.com/thalia-cs/dino-game-ai-env"
# The game lives in its own repo next to this folder. The first name is what
# `git clone` gives you, "-main" is GitHub's zip download, the rest are old
# names. Set DINO_GAME_DIR if you keep it somewhere else.
GAME_FOLDER_NAMES = (
    "dino-game-ai-env",
    "dino-game-ai-env-main",
    "chrome-dinosaur-forAI",
    "chrome-dinosaur-forAI-main",
)


def find_game(parent):
    """Folder containing dino_env.py, or exit with a message saying what to do."""
    if os.environ.get("DINO_GAME_DIR"):
        candidates = [Path(os.environ["DINO_GAME_DIR"])]
    else:
        candidates = [Path(parent) / name for name in GAME_FOLDER_NAMES]
    for folder in candidates:
        if (folder / "dino_env.py").exists():
            return folder
    looked = "\n".join(f"  {folder}" for folder in candidates)
    sys.exit(
        f"Can't find the game. Looked in:\n{looked}\n"
        f"Run `git clone {GAME_URL}` next to this folder, or set DINO_GAME_DIR."
    )


GAME_DIR = find_game(Path(__file__).resolve().parent.parent)
sys.path.insert(0, str(GAME_DIR))

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from gymnasium.wrappers import FlattenObservation, FrameStackObservation  # noqa: E402
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor  # noqa: E402

import dino_env  # noqa: E402,F401  (registers ChromeDino-v0)
from dino_env import rule_based_policy  # noqa: E402

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"
RUNS_DIR = HERE / "runs"
DEFAULT_MODEL = MODELS_DIR / "dino_rl.zip"

ENV_ID = "ChromeDino-v0"
# Evaluation levels. Training resets draw random level seeds from a huge
# range, so these are effectively unseen.
EVAL_SEEDS = range(10_000, 10_050)
EVAL_MAX_STEPS = 20_000


def make_env(frame_skip, max_steps=EVAL_MAX_STEPS, frames=1, **kwargs):
    """The real game. With `frames` > 1 the last few observations come in one row, newest last."""
    env = gym.make(ENV_ID, frame_skip=frame_skip, max_steps=max_steps, **kwargs)
    if frames > 1:
        env = FlattenObservation(FrameStackObservation(env, frames, padding_type="zero"))
    return env


def score(choose_action, frame_skip=1, seeds=EVAL_SEEDS, max_steps=EVAL_MAX_STEPS, frames=1):
    """Game steps survived on each level. choose_action(obs, info) -> action."""
    env = make_env(frame_skip, max_steps, frames)
    results = []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        while True:
            obs, _, terminated, truncated, info = env.step(choose_action(obs, info))
            if terminated or truncated:
                break
        results.append(info["steps"])
    env.close()
    return results


class LinearSchedule:
    """Learning rate going from `start` to 0. A class and not a lambda, so saved
    models can be loaded on any Python version."""

    def __init__(self, start):
        self.start = start

    def __call__(self, progress_remaining):
        return self.start * progress_remaining


class RescaledObservation(BaseFeaturesExtractor):
    """The same 19 numbers in units that make the decision easier to see.

    In the raw observation a harmless high bird and a deadly low one differ by
    0.23 in one input, and "how soon is it here" is a distance divided by a
    speed. This does those sums up front. It's fixed, nothing in it is learned.
    """

    def __init__(self, observation_space):
        frames = observation_space.shape[0] // 19  # more than 1 if stacked
        super().__init__(observation_space, features_dim=19 * frames)

    def forward(self, obs):
        return torch.cat([self._rescale(frame) for frame in obs.split(19, dim=1)], dim=1)

    def _rescale(self, obs):
        speed = (obs[:, 4:5] * 50).clamp(min=1)  # pixels per step
        parts = [(obs[:, 0:1] * 600 - 220) / 100, obs[:, 1:4] * 2, (speed - 35) / 15]
        for at in (5, 12):
            distance, y, width, height = (obs[:, at + i : at + i + 1] for i in range(4))
            there = (width > 0).float()
            arrives = distance * 1100 / speed / 10  # tens of steps
            leaves = (distance + width) * 1100 / speed / 10
            top, bottom = y * 600, (y + height) * 600
            parts += [there, arrives, leaves, there * (top - 290) / 50, there * (bottom - 330) / 50]
        parts += [obs[:, 11:12], obs[:, 18:19], obs[:, 5:6], obs[:, 12:13]]
        return torch.cat(parts, dim=1)


def rule_bot(obs, info):
    return rule_based_policy(info["state"])


def summarize(name, results, max_steps=EVAL_MAX_STEPS):
    results = sorted(results)
    n = len(results)
    cleared = sum(r >= max_steps for r in results)
    print(
        f"{name:<10} mean {sum(results) / n:8.0f}   median {results[n // 2]:6d}"
        f"   worst {results[0]:6d}   reached {max_steps} in {cleared}/{n}"
    )


def model_frames(model):
    """How many observations the model looks at at once."""
    return model.observation_space.shape[0] // 19


def model_frame_skip(model_path):
    """frame_skip a model was trained with, from the JSON saved next to it."""
    config = _model_config(model_path)
    if "frame_skip" not in config:
        raise SystemExit(f"No config found for {model_path}, pass --frame-skip")
    return config["frame_skip"]


def load_model(model_path):
    """Load a PPO or DQN model, whichever it was trained with."""
    from stable_baselines3 import DQN, PPO

    algo = _model_config(model_path).get("algo", "ppo")
    # Schedules only matter while training. Older runs saved theirs as a lambda,
    # i.e. raw bytecode, which crashes Python when another version unpickles it.
    unused = {"learning_rate": 0.0, "lr_schedule": lambda _: 0.0}
    return (DQN if algo == "dqn" else PPO).load(model_path, device="cpu", custom_objects=unused)


def _model_config(model_path):
    """The JSON saved next to a model: models/x.json or runs/<name>/config.json."""
    model_path = Path(model_path)
    for candidate in (model_path.with_suffix(".json"), model_path.parent / "config.json"):
        if candidate.exists():
            return json.loads(candidate.read_text())
    return {}
