"""Draw the score of every experiment, with one dot per training seed.

    uv run python -m diagnostics.plot_experiments results/experiments/screening.json
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, INK, MUTED = "#257de0", "#191919", "#666666"
LABELS = {
    "version1": "version 1 (original)", "fixed": "fixed (both bugs)", "relative": "+ all 8 relative inputs",
    "bigger": "+ bigger network", "orthogonal": "+ orthogonal weights", "no_anneal": "+ no annealing",
    "only_own_gap": "+ ball to own paddle gap only", "only_opponent_gap": "+ ball to opponent gap only",
    "only_distance": "+ distance to paddle only", "only_rel_velocity": "+ relative velocity only",
    "only_flags": "+ approaching and visible only", "only_walls": "+ distance to walls only",
    "all_but_own_gap": "+ all except own paddle gap", "gap_tiny": "+ own paddle gap, tiny scale",
    "zoomed": "original heights, scaled up", "relative_no_anneal": "+ all 8, no annealing",
    "own_gap_no_anneal": "+ own paddle gap, no annealing",
}


def draw(results, path, title):
    def margins(name):
        return [seed["visual_10M"]["margin"] for seed in results[name].values()]
    names = sorted(results, key=lambda name: np.mean(margins(name)))
    figure, ax = plt.subplots(figsize=(10, 1.6 + 0.42 * len(names)))
    for y, name in enumerate(names):
        values = margins(name)
        ax.plot([-21, np.mean(values)], [y, y], color=BLUE, lw=8, alpha=0.25, solid_capstyle="butt")
        ax.scatter(values, [y] * len(values), color=BLUE, s=42, edgecolor="white", linewidth=1.2, zorder=3)
        ax.text(max(values) + 0.7, y, f"{np.mean(values):+.1f}", va="center", color=INK)
    ax.axvline(0, color=MUTED, lw=1)
    ax.text(0, len(names) - 0.4, "even with visual", color=MUTED, ha="center", va="bottom", fontsize=9)
    ax.set_yticks(range(len(names)), [LABELS.get(name, name) for name in names], color=INK)
    ax.set_xlim(-21, max(6, max(max(margins(n)) for n in names) + 4))
    ax.set_ylim(-0.6, len(names) + 0.1)
    ax.set_xlabel("average point margin against the finished visual agent (each dot is one training seed)",
                  color=MUTED)
    ax.set_title(title, loc="left", weight="bold", color=INK, pad=14)
    ax.tick_params(length=0, labelcolor=INK)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color="#eeeeee")
    ax.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(path, dpi=130, facecolor="white")


if __name__ == "__main__":
    source = Path(sys.argv[1])
    title = sys.argv[2] if len(sys.argv) > 2 else "Privileged agent after 2M training steps"
    draw(json.loads(source.read_text()), source.with_suffix(".png"), title)
