"""Compare a trained model with the rule-based bot on the same 50 levels.

    python evaluate.py                         # models/dino_rl.zip
    python evaluate.py --fast
    python evaluate.py runs/rl/best_model.zip  # one you trained yourself

--fast plays 1,024 levels in the copy of the game from fast_env.py instead.
50 levels can't tell two good models apart, that can.
"""

import argparse

import common  # noqa: F401
from common import (
    DEFAULT_MODEL,
    EVAL_MAX_STEPS,
    EVAL_SEEDS,
    load_model,
    model_frame_skip,
    model_frames,
    rule_bot,
    score,
    summarize,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", default=str(DEFAULT_MODEL))
    parser.add_argument("--frame-skip", type=int, default=None,
                        help="defaults to the value stored next to the model")
    parser.add_argument("--fast", action="store_true", help="1,024 simulated levels, without the rule bot")
    args = parser.parse_args()

    model = load_model(args.model)
    frame_skip = args.frame_skip or model_frame_skip(args.model)

    if args.fast:
        if frame_skip != 1:
            parser.error("--fast only works for models with frame_skip 1")
        from train import validate

        print("1024 simulated levels")
        summarize("AI", validate(model, seed=2024, games=1024, max_steps=EVAL_MAX_STEPS).tolist())
        return

    print(f"{len(EVAL_SEEDS)} levels, frame_skip={frame_skip}")
    summarize(
        "AI",
        score(lambda obs, info: int(model.predict(obs, deterministic=True)[0]), frame_skip, frames=model_frames(model)),
    )
    summarize("rule bot", score(rule_bot))


if __name__ == "__main__":
    main()
