"""Chart how the taught student, the no-teacher agent and the original agent improved.

    uv run python -m diagnostics.plot_teaching OUT.png
"""
import json
import sys
from pathlib import Path

import matplotlib

from diagnostics.report import BLUE, INK, MUTED, ORANGE, STEPS_PER_ITERATION

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COPY_STEPS = 2.0


def curve(stage, offset=0.0):
    """(millions of steps, margin, low, high) at each snapshot, against the original agent."""
    data = json.loads(Path("results/teacher_student", f"{stage}.json").read_text())["curve_vs_visual"]
    points = []
    for name, result in data.items():
        s = result["counting_unfinished"]
        points.append((offset + int(name.split("_")[1]) * STEPS_PER_ITERATION / 1e6, s["margin"], s["low"], s["high"]))
    return sorted(points)


def main(out):
    # played as the finished agent against each snapshot, so the sign is flipped
    original = sorted((int(row["opponent"].split()[0].split("_")[1]) * STEPS_PER_ITERATION / 1e6, -row["average_score"])
                      for row in json.loads(Path("results/selfplay_progress.json").read_text())["results"]
                      if row["opponent"].startswith("snapshot"))
    # the improve run starts from the finished copy, so drop its duplicate first point
    student = curve("copy") + curve("improve", COPY_STEPS)[1:]
    scratch = curve("scratch")

    figure, ax = plt.subplots(figsize=(11, 6.3))
    ax.axvspan(0, COPY_STEPS, color=BLUE, alpha=0.07, lw=0)
    ax.text(COPY_STEPS / 2, 9.3, "copying\nthe teacher", ha="center", va="top", color=MUTED, fontsize=10)
    ax.text(COPY_STEPS + 0.15, 9.3, "student now learns with PPO, no teacher", va="top", color=MUTED, fontsize=10)
    for points, color in ((student, BLUE), (scratch, ORANGE)):
        x, margin, low, high = zip(*points)
        ax.fill_between(x, low, high, color=color, alpha=0.15, lw=0)
        ax.plot(x, margin, color=color, lw=2, marker="o", ms=6)
    ax.plot(*zip(*original), color=MUTED, lw=2, marker="o", ms=5)
    for text, y in (("student\n(teacher, then PPO)", student[-1][1] + 1.2), ("original visual agent\n(annealing)", original[-1][1] - 0.9),
                    ("no teacher\n(no annealing)", scratch[-1][1])):
        ax.text(10.25, y, text, va="center", color=INK)
    ax.plot([-0.3, 10.1], [0, 0], color=MUTED, lw=1)
    ax.set_xlim(-0.3, 13.2)
    ax.set_ylim(-22, 10)
    ax.set_xticks(range(0, 11, 2))
    ax.set_xlabel("training steps (millions)", color=MUTED)
    ax.set_ylabel("average margin against the finished original agent", color=MUTED)
    ax.set_title("A teacher gets the visual agent to the same level about 10 times sooner", loc="left",
                 weight="bold", color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#eeeeee")
    ax.set_axisbelow(True)
    figure.text(0.01, 0.005, "Each agent was trained once. About 20 games per point; shading is the 95% range from those games.",
                color=MUTED, fontsize=9)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(out, dpi=130, facecolor="white")


if __name__ == "__main__":
    main(sys.argv[1])
