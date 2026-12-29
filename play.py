"""Watch a trained model play in a window.

    python play.py                             # models/dino_rl.zip, random level
    python play.py --seed 7 --episodes 3
    python play.py --rule                      # watch the rule bot instead

Esc or closing the window stops it.
"""

import argparse
import os

os.environ["DINO_SHOW_WINDOW"] = "1"

from common import DEFAULT_MODEL, load_model, make_env, model_frame_skip, model_frames, rule_bot  # noqa: E402

import pygame  # noqa: E402


def quit_requested():
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            return True
        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", default=str(DEFAULT_MODEL))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--rule", action="store_true", help="play the rule-based bot")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="stop an episode after this many steps (the AI may never die)")
    args = parser.parse_args()

    if args.rule:
        frame_skip, frames, choose = 1, 1, rule_bot
    else:
        model = load_model(args.model)
        frame_skip, frames = model_frame_skip(args.model), model_frames(model)

        def choose(obs, info):
            return int(model.predict(obs, deterministic=True)[0])

    env = make_env(frame_skip, max_steps=args.max_steps, frames=frames, render_mode="human")
    seed = args.seed
    for _ in range(args.episodes):
        obs, info = env.reset(seed=seed)
        level = info["level_seed"]
        seed = None  # later episodes continue from the env's RNG
        while True:
            obs, _, terminated, truncated, info = env.step(choose(obs, info))
            if quit_requested():
                print(f"level {level}: stopped at {info['steps']} steps")
                env.close()
                return
            if terminated or truncated:
                break
        result = "crashed" if terminated else "still alive"
        print(f"level {level}: {info['steps']} steps ({result})")
    env.close()


if __name__ == "__main__":
    main()
