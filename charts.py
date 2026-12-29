"""Saves the numbers of a training run and draws them.

Training writes two files to runs/<name>/ and keeps them up to date as it goes:

    metrics.csv     all the numbers, one row per update
    training.png    the same as charts

    python charts.py runs/rl                    # draw a run again
    python charts.py runs/rl runs/one-frame     # compare runs in one picture
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window needed
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

# column in metrics.csv -> chart title, whether it's a share
TITLES = {
    "validation_mean": ("Steps survived in validation, average", False),
    "validation_worst": ("Steps survived in validation, worst game", False),
    "validation_survived": ("Validation games that reached the limit", True),
    "game_length": ("Steps per training game", False),
    "fast_fall": ("Airtime spent falling fast", True),
    "entropy": ("Randomness of its choices (entropy)", False),
    "explained_variance": ("How well it predicts crashes (explained variance)", False),
    "policy_change": ("Size of each update (KL divergence)", False),
}
# columns with the number of crashes into each kind of obstacle
CRASHES = {
    "crash_cactus": "cactus",
    "crash_low_bird": "low bird",
    "crash_middle_bird": "middle bird",
    "crash_high_bird": "high bird",
}


class TrainingLog:
    """Collects rows of numbers and rewrites metrics.csv and training.png."""

    def __init__(self, out_dir):
        self.out_dir = Path(out_dir)
        self.rows = []

    def add(self, steps, **values):
        self.rows.append({"training steps": steps, **values})

    def save(self):
        columns = list(dict.fromkeys(name for row in self.rows for name in row))
        with open(self.out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, columns)
            writer.writeheader()
            writer.writerows(self.rows)
        draw([self.out_dir], self.out_dir / "training.png")


def read(run):
    """metrics.csv as (x label, {column: (xs, ys)}), skipping empty cells."""
    with open(Path(run) / "metrics.csv", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    x_label, *names = rows[0]
    series = {}
    for name in names:
        points = [(float(row[x_label]), float(row[name])) for row in rows if row[name] not in ("", None)]
        if points:
            series[name] = tuple(zip(*points))
    return x_label, series


def smooth(ys, window):
    """Average over the last `window` points, so noisy per-update numbers are readable."""
    return [sum(ys[max(0, i - window + 1) : i + 1]) / (i + 1 - max(0, i - window + 1)) for i in range(len(ys))]


def crash_rates(series, window=20):
    """Crashes per million training steps for each kind of obstacle, over the last `window` updates."""
    lines = []
    for name, label in CRASHES.items():
        if name not in series:
            continue
        xs, counts = series[name]
        rates = []
        for i in range(len(xs)):
            first = max(0, i - window + 1)
            steps = xs[i] - (xs[first - 1] if first else 0)
            rates.append(sum(counts[first : i + 1]) / steps * 1e6)
        lines.append((label, (xs, rates)))
    return lines


def short(value, _=None):
    if abs(value) >= 1e6:
        return f"{value / 1e6:g}M"
    if abs(value) >= 1e4:
        return f"{value / 1e3:g}k"
    return f"{value:g}"


def draw(runs, path):
    """One run: every metric, plus what it crashed into. Several: one line per run."""
    data = [(Path(run).name, *read(run)) for run in runs]
    if len(data) > len(COLORS):
        raise SystemExit(f"At most {len(COLORS)} runs fit in one picture")
    x_label = data[0][1]
    panels = [name for name in TITLES if any(name in series for _, _, series in data)]
    if len(data) == 1 and any(name in data[0][2] for name in CRASHES):
        panels.insert(min(4, len(panels)), "crashes")

    across = min(3, len(panels))
    down = -(-len(panels) // across)
    figure, axes = plt.subplots(down, across, figsize=(4.6 * across, 3.1 * down), squeeze=False)
    axes = axes.flatten()
    for ax, panel in zip(axes, panels):
        if panel == "crashes":
            title, share = "Crashes per million steps, by obstacle", False
            lines = crash_rates(data[0][2])
        else:
            title, share = TITLES[panel]
            lines = [(name, series.get(panel)) for name, _, series in data]
        for (label, points), color in zip(lines, COLORS):
            if points is None:
                continue
            xs, ys = points
            if panel.startswith("validation"):
                ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=5, label=label, clip_on=False)
            elif panel == "crashes":
                ax.plot(xs, ys, color=color, linewidth=2, label=label)
            else:
                ax.plot(xs, smooth(ys, max(1, len(ys) // 40)), color=color, linewidth=2, label=label)
        _style(ax, title, share)
        if panel == "crashes":
            ax.set_yscale("symlog", linthresh=10)  # from tens of thousands down to 0
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(FuncFormatter(short))
            ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="best")
    for ax in axes[len(panels) :]:
        ax.remove()

    title = data[0][0] if len(data) == 1 else f"{len(data)} runs compared"
    figure.suptitle(title, x=0.012, ha="left", fontsize=14, fontweight="bold", color=INK)
    figure.supxlabel(x_label, fontsize=10, color=MUTED)
    top = 0.99
    if len(data) > 1:  # one legend for all charts, colours mean the same run everywhere
        handles = [plt.Line2D([], [], color=color, linewidth=2.5) for _, color in zip(data, COLORS)]
        names = [name for name, _, _ in data]
        figure.legend(handles, names, loc="upper left", bbox_to_anchor=(0.006, 1 - 0.36 / figure.get_figheight()),
                      ncols=min(len(names), 2 * across), frameon=False, fontsize=10, labelcolor=INK)
        top = 1 - (0.12 + 0.22 * -(-len(names) // (2 * across))) / figure.get_figheight()
    figure.tight_layout(rect=(0, 0, 1, top), h_pad=1.8, w_pad=1.8)
    figure.savefig(path, dpi=130, facecolor="white")
    plt.close(figure)


def _style(ax, title, share):
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#b5b5b5")
    ax.tick_params(length=0, labelsize=9, labelcolor=MUTED)
    ax.set_xlim(left=0)
    ax.xaxis.set_major_formatter(FuncFormatter(short))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0) if share else FuncFormatter(short))
    low, high = ax.get_ylim()
    if low >= 0 or min(min(line.get_ydata(), default=0) for line in ax.lines) >= 0:
        ax.set_ylim(0, max(high, 1e-9))
    if share:
        ax.set_ylim(top=min(ax.get_ylim()[1], 1.03))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="folders with a metrics.csv")
    parser.add_argument("--out", default=None, help="defaults to training.png, or runs/comparison.png for several")
    args = parser.parse_args()
    first = Path(args.runs[0])
    path = args.out or (first / "training.png" if len(args.runs) == 1 else first.parent / "comparison.png")
    draw(args.runs, path)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
