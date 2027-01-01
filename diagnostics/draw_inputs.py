"""Draw the 8 relative inputs on a real game screen.

    uv run python -m diagnostics.draw_inputs assets/relative-inputs-diagram.png
"""
import sys

import matplotlib
import numpy as np
import torch

from diagnostics.play import Agent, Recorder
from diagnostics.validate_ram import X_OFFSET, Y_OFFSET
from privileged_experiment import CENTERED_GAP, EXPERIMENTS, EXTRAS, observe

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
MEANING = {
    "own_gap": "ball height minus my paddle's height",
    "opponent_gap": "ball height minus opponent's height",
    "distance": "how far the ball is from my side",
    "relative_velocity": "ball's vertical speed minus my paddle's",
    "approaching": "1 if the ball is coming to me",
    "visible": "1 if the ball is in play",
    "to_top": "distance from the top wall",
    "to_bottom": "distance from the bottom wall",
}


def find_moment(agent):
    """Play until the ball approaches the right player and is clearly off its paddle."""
    torch.manual_seed(0)
    game = Recorder(1)
    for _ in range(3000):
        game.step(*[int(agent.choose([agent.look(game, side)])[0][0]) for side in (0, 1)])
        frames = np.array(game.history[-5:], dtype=int)
        x, y, right_y, left_y = frames[-1]
        if (frames[:, 1] > 0).all() and x > frames[0][0] and 115 < x < 150 and 75 < y < 175 \
                and 30 < abs(y - right_y) < 60 and abs(y - left_y) > 25:
            return game, frames
    raise SystemExit("No suitable moment found.")


def main(path):
    game, frames = find_moment(Agent("experiments/relative/seed_0/agent.pt"))
    screen = game.match.screen
    values = dict(zip(EXTRAS, observe(frames, EXPERIMENTS["relative"])[0][8:]))
    x, y, right_y, left_y = frames[-1]
    ball_x, ball_y = x - X_OFFSET + 1, y - Y_OFFSET + 2
    mine, other = (height + CENTERED_GAP + 2 - Y_OFFSET for height in (right_y, left_y))

    figure, (court, table) = plt.subplots(1, 2, figsize=(14, 8), width_ratios=[1, 1.15])
    court.imshow(screen, interpolation="nearest")
    court.axis("off")
    court.set_title("The right player's view", loc="left", weight="bold", color=INK)

    def measure(start, end, label, at, color="white"):
        court.annotate("", end, start, arrowprops={"arrowstyle": "<|-|>", "color": color, "lw": 2,
                                                   "shrinkA": 0, "shrinkB": 0})
        court.text(*at, label, color="white", fontsize=12, weight="bold", ha="center", va="center",
                   bbox={"facecolor": INK, "edgecolor": "none", "pad": 2.5})

    court.plot([ball_x, 138], [ball_y, ball_y], color="white", lw=1, ls=":")
    court.plot([22, ball_x], [ball_y, ball_y], color="white", lw=1, ls=":")
    measure((134, ball_y), (134, mine), "1", (127, (ball_y + mine) / 2), "#7cc0ff")
    measure((26, ball_y), (26, other), "2", (33, (ball_y + other) / 2))
    measure((ball_x + 2, ball_y), (132, ball_y), "3", ((ball_x + 134) / 2, ball_y + (9 if mine < ball_y else -9)))
    measure((ball_x, 35), (ball_x, ball_y - 3), "7", (ball_x - 9, (35 + ball_y) / 2))
    measure((ball_x, ball_y + 3), (ball_x, 193), "8", (ball_x - 9, (193 + ball_y) / 2))

    table.axis("off")
    table.set_xlim(0, 10)
    table.set_ylim(-0.8, 9.2)
    table.text(0, 8.8, "8 extra inputs, all worked out from the original 8", weight="bold", fontsize=13, color=INK)
    for i, name in enumerate(EXTRAS):
        height = 7.8 - i
        table.text(0, height, str(i + 1), fontsize=13, weight="bold", color=BLUE)
        table.text(0.6, height + 0.12, name.replace("_", " "), fontsize=12, weight="bold", color=INK)
        table.text(0.6, height - 0.27, MEANING[name], fontsize=10.5, color=MUTED)
        value = float(values[name])
        table.plot([7.4, 7.4], [height - 0.3, height + 0.3], color="#cccccc", lw=1)
        table.barh(height, value * 0.9, 0.34, left=7.4, color=BLUE if value >= 0 else ORANGE)
        table.text(9.95, height, f"{value:+.2f}", ha="right", va="center", fontsize=12, color=INK)
    table.text(0, -0.65, "Positive gap: the ball is below the paddle. Inputs 4, 5 and 6 have no arrow on the screen.",
               fontsize=10, color=MUTED)
    figure.tight_layout()
    figure.savefig(path, dpi=120, facecolor="white")
    print({name: round(float(v), 2) for name, v in values.items()})


if __name__ == "__main__":
    main(sys.argv[1])
