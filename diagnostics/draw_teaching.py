"""Draw how the privileged agent teaches the visual agent, using a real game moment.

    uv run python -m diagnostics.draw_teaching OUT.png STUDENT.pt
"""
import sys

import matplotlib
import numpy as np

from diagnostics.draw_inputs import find_moment
from diagnostics.play import Agent
from diagnostics.report import BLUE, INK, MUTED, ORANGE
from privileged_experiment import observe
from teach import TEACHER

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INPUTS = ("ball x", "ball y", "ball speed x", "ball speed y", "own paddle y", "own paddle speed",
          "other paddle y", "other paddle speed", "own gap")


def movement(probs):
    """Combine the 6 buttons into stay, up and down (each exists with and without fire)."""
    return probs[[0, 2, 3]] + probs[[1, 4, 5]]


def box(ax, x, y, width, height, color, title, text=""):
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor="white", edgecolor=color, lw=2))
    middle = y + height / 2
    ax.text(x + width / 2, middle + (0.27 if text else 0), title, ha="center", va="center",
            weight="bold", fontsize=12, color=INK)
    if text:
        ax.text(x + width / 2, middle - 0.22, text, ha="center", va="center", fontsize=10, color=MUTED)


def arrow(ax, start, end, color=MUTED, bend=0.0):
    ax.annotate("", end, start, arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2,
                                            "connectionstyle": f"arc3,rad={bend}"})


def bars(ax, x, y, probs, color):
    for i, (name, p) in enumerate(zip(("stay", "up", "down"), probs)):
        height = y - 0.42 * i
        ax.text(x, height, name, va="center", fontsize=11, color=INK)
        ax.barh(height, 1.3 * p, 0.28, left=x + 0.6, color=color)
        ax.text(x + 0.68 + 1.3 * p, height, f"{p:.0%}", va="center", fontsize=11, color=INK)


def main(out, student_path):
    teacher, student = Agent(TEACHER), Agent(student_path)
    game, frames = find_moment(teacher)
    screen, stack = game.match.screen, np.array(game.views[0][0])
    numbers = observe(frames, teacher.options)[0]
    teacher_probs = movement(teacher.choose([numbers])[1][0])
    student_probs = movement(student.choose([stack])[1][0])

    figure, ax = plt.subplots(figsize=(15, 9.4))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 9.4)
    ax.axis("off")
    ax.text(0.2, 9.1, "Stage 1: copy the teacher", fontsize=16, weight="bold", color=INK)
    ax.text(4.5, 9.12, "repeated for every step of every game", fontsize=11, color=MUTED)

    ax.imshow(screen, extent=(0.2, 2.6, 4.35, 7.5), aspect="auto", interpolation="nearest", zorder=2)
    ax.text(1.4, 7.7, "One moment", ha="center", weight="bold", fontsize=12, color=INK)

    for i, frame in enumerate(stack):
        left = 3.75 + 0.2 * i
        ax.imshow(frame, extent=(left, left + 1.35, 6.75 - 0.13 * i, 8.25 - 0.13 * i), cmap="gray",
                  vmin=0, vmax=255, aspect="auto", zorder=3 + i)
    ax.text(4.75, 8.5, "Student sees 4 frames", ha="center", weight="bold", fontsize=12, color=BLUE)
    ax.text(4.75, 6.1, "4 x 84 x 84 = 28,224 pixel values", ha="center", fontsize=10, color=MUTED)

    ax.text(1.4, 4.0, "playing as green, on the right", ha="center", fontsize=9.5, color=MUTED)
    ax.text(4.75, 5.55, "Teacher sees 9 numbers", ha="center", weight="bold", fontsize=12, color=ORANGE)
    for i, (name, value) in enumerate(zip(INPUTS, numbers)):
        height = 5.2 - 0.235 * i
        ax.text(3.45, height, name, va="center", fontsize=9.5, color=INK)
        ax.text(5.85, height, f"{value:+.2f}", va="center", ha="right", fontsize=9.5, color=INK)

    box(ax, 6.6, 6.75, 2.3, 1.15, BLUE, "Visual network", "learning")
    box(ax, 6.6, 3.75, 2.3, 1.15, ORANGE, "Privileged network", "never changes")
    ax.text(9.5, 8.25, "Student's chances", weight="bold", fontsize=12, color=BLUE)
    bars(ax, 9.5, 7.75, student_probs, BLUE)
    ax.text(9.5, 5.25, "Teacher's chances", weight="bold", fontsize=12, color=ORANGE)
    bars(ax, 9.5, 4.75, teacher_probs, ORANGE)
    box(ax, 12.5, 5.3, 2.3, 1.3, INK, "How different?", "copy loss (KL)")

    arrow(ax, (2.7, 6.6), (3.65, 7.2), BLUE)
    arrow(ax, (2.7, 5.1), (3.55, 4.6), ORANGE)
    arrow(ax, (5.85, 7.3), (6.55, 7.3), BLUE)
    arrow(ax, (5.95, 4.3), (6.55, 4.3), ORANGE)
    arrow(ax, (8.95, 7.3), (9.45, 7.3), BLUE)
    arrow(ax, (8.95, 4.3), (9.45, 4.3), ORANGE)
    arrow(ax, (12.1, 7.1), (13.1, 6.65), BLUE)
    arrow(ax, (12.1, 4.6), (13.1, 5.25), ORANGE)
    ax.plot([13.65, 13.65, 7.75], [6.65, 8.7, 8.7], color=INK, lw=2)
    arrow(ax, (7.75, 8.72), (7.75, 7.95), INK)
    ax.text(10.7, 8.86, "adjust the student to be closer", ha="center", fontsize=11, color=INK)
    ax.plot([9.2, 9.2, 1.4], [7.3, 2.7, 2.7], color=BLUE, lw=2)
    arrow(ax, (1.4, 2.68), (1.4, 3.8), BLUE)
    ax.text(5.35, 2.86, "the student's own choice gets played, so it is corrected on its own mistakes",
            ha="center", fontsize=10.5, color=INK)

    ax.plot([0.2, 14.8], [2.35, 2.35], color="#dddddd", lw=1)
    ax.text(0.2, 1.95, "Stage 2: improve with PPO", fontsize=16, weight="bold", color=INK)
    ax.text(4.7, 1.97, "the teacher is no longer used", fontsize=11, color=MUTED)
    steps = (("Start", "student's weights"), ("Self-play", "8 games, both sides"),
             ("Points won and lost", "+1 / -1 rewards"), ("PPO update", "can pass the teacher"))
    for i, (title, text) in enumerate(steps):
        box(ax, 0.2 + 3.75 * i, 0.45, 2.9, 1.05, BLUE, title, text)
        if i:
            arrow(ax, (3.15 + 3.75 * (i - 1), 0.97), (3.9 + 3.75 * (i - 1), 0.97), BLUE)
    arrow(ax, (12.9, 0.4), (5.4, 0.4), BLUE, -0.05)
    figure.savefig(out, dpi=110, facecolor="white", bbox_inches="tight")
    print("student", student_probs.round(2), "teacher", teacher_probs.round(2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
