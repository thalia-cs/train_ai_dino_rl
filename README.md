**English** | [繁體中文](README.zh-TW.md)

# train_ai_dino_rl

Reinforcement learning on the Chrome dinosaur game. Nobody shows it how to
play. It gets -1 when it crashes, and that's all it ever hears.

The game is my [dino-game-ai-env](https://github.com/thalia-cs/dino-game-ai-env).
If you'd rather see one that learned from a teacher, that's
[train_ai_dino](https://github.com/thalia-cs/train_ai_dino).

![The AI playing, with the keys it presses in the corner](images/playing.gif)

The two keys in the corner are what it's pressing. Down in mid-air makes it
drop faster.

## How good is it?

50 levels it had never seen, each game stopped at 20,000 steps:

|          |   mean | median |  worst | made it to 20,000 |
| -------- | -----: | -----: | -----: | ----------------: |
| this AI  | 20,000 | 20,000 | 20,000 |           50 / 50 |
| rule bot | 16,120 | 20,000 |  4,194 |           33 / 50 |

50 out of 50 could still be luck, so I also ran it on 9,216 levels in a faster
copy of the game. It didn't crash once. I'm sure there's a level out there that
gets it, I just haven't found it.

## Try it

You need Python 3.10 or newer. The game is a separate repo and has to sit right
next to this one:

```bash
git clone https://github.com/thalia-cs/dino-game-ai-env.git
git clone https://github.com/thalia-cs/train_ai_dino_rl.git
cd train_ai_dino_rl
python3 -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If you keep the game somewhere else, set `DINO_GAME_DIR` to that folder. If you
cloned it a while ago, `git pull` it to get the keys in the corner.

```bash
python play.py --max-steps 5000   # watch it play (Esc to quit)
python evaluate.py                # the table above, takes a while
python evaluate.py --fast         # 1,024 levels in the fast copy
python train.py                   # train your own, 10-15 minutes
```

You don't need a graphics card. `--device cuda` works, but the network is so
small that my 3060 Ti was only slightly faster than one CPU process.

## How it got here

This took a few tries, and most of my guesses were wrong.

### Stuck at 650 steps

My first attempt (`first_try.py`) was PPO and DQN with fairly normal settings.
Every run got stuck, the best ones at around 650 steps. They had all learned
"see something, jump". That's fine until high birds show up, which can't hurt
you unless you jump into them.

I figured it needed more practice. So I rewrote the game in NumPy
(`fast_env.py`), which plays a thousand games at once, and gave it 60 million
steps. Still 631.

The real problem was how the numbers looked. A deadly low bird and a harmless
high one differ by 0.23 in one of the inputs, and that's easy to miss. Now
there's a fixed layer in front of the network that turns the same 19 numbers
into friendlier units, like "how many steps until this gets here". After 5
million steps:

| input    | average steps (games stopped at 10,000) |
| -------- | --------------------------------------: |
| raw      |                                     574 |
| rescaled |                                   9,800 |

Same information, just easier to read.

### Stuck again, at 92%

After that it cleared about 92% of the levels and stayed there. It kept dying in
the same spot: top speed, two obstacles close together.

I tried three things. The number is how many of 1,024 levels each run cleared,
one number per run:

| What I tried                                   | Levels cleared          |
| ---------------------------------------------- | ----------------------- |
| nothing, for comparison                        | 945, 945                |
| practising the moments right before a crash    | 939, 945                |
| **showing it the last 3 frames instead of 1**  | 1,023, 978, 1,024, 1,024 |
| both of those                                  | 1,004, 999, 1,022       |
| the last 5 frames                              | 1,023                   |

I was pretty sure practising the hard spots would win and that extra frames
would do nothing. It was the other way round.

My best explanation: once an obstacle reaches the dino, the distance in the
observation stays at 0 until it's gone. With one frame you can't tell if it
just arrived or has nearly passed, so you don't know when it's safe to land.
With three frames you can work it out. To check, I let a one-frame agent see
the distance go below 0, and one run cleared all 1,024 levels. The other two
got 931 and 19 though, so it's possible that way, just not reliable.

![One frame compared with three](images/comparison.png)

## Training charts

Every run writes `metrics.csv` and `training.png` to `runs/<name>/` and keeps
them up to date while it trains. This is the run the model in `models/` comes
from:

![Training charts](images/training.png)

A few that may need explaining:

- **Validation** means 256 separate games, always playing its best move.
- **Crashes per million steps** has a stretched axis, otherwise you'd only see
  the first minute.
- **Explained variance** dropping looks bad but isn't. When it hardly crashes
  any more, there's nothing left to predict.

To put several runs in one picture: `python charts.py runs/a runs/b`.

Don't expect the same result every time. The model here is `--seed 3`, saved at
10 million steps, and it got a bit worse after that. That's why `best_model.zip`
and `final_model.zip` are both kept.

## What's in here

| File              | What it does                                      |
| ----------------- | ------------------------------------------------- |
| `train.py`        | trains it                                         |
| `fast_env.py`     | the game in NumPy, a thousand at once             |
| `evaluate.py`     | tests a model against the rule bot                |
| `play.py`         | opens a window so you can watch                   |
| `charts.py`       | saves the numbers and draws the charts            |
| `common.py`       | finds the game, loads models, rescales the input  |
| `first_try.py`    | the attempt that got stuck                        |
| `test_dino_rl.py` | tests, run them with `python -m unittest -v`      |

The tests also play the fast game next to the real one and check that every
step is the same.
