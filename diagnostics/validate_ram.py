"""Check that the RAM values and velocities match what is really on the screen.

    uv run python -m diagnostics.validate_ram

Plays the privileged agent against itself, finds the ball and paddles in the picture on
every emulator frame, and compares them with RAM. Also draws an overlay to check by eye.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import matplotlib
import numpy as np
import torch

from diagnostics.play import OUT, PRIVILEGED, Agent, Recorder

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"ball": (236, 236, 236), "right": (92, 186, 92), "left": (213, 130, 74)}
TOP, BOTTOM = 34, 194                    # rows between the two white walls
X_OFFSET, Y_OFFSET = 49, 48 - TOP        # RAM value minus screen position
DECISIONS = 1500


def find_box(screen, color):
    """Return (left, right, top, bottom) of everything in this color, or None."""
    ys, xs = np.nonzero(np.all(screen[TOP:BOTTOM] == color, axis=-1))
    if len(xs) == 0:
        return None
    return xs.min(), xs.max(), ys.min() + TOP, ys.max() + TOP


def record(seed):
    """Play one game and return per-frame RAM, screen positions and a few screens."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    game, agent = Recorder(seed), Agent(PRIVILEGED)
    boxes, screens = [], {}
    inner = game.match.game.step

    def step(actions):
        result = inner(actions)
        screen = result[0]["first_0"]
        boxes.append([find_box(screen, COLORS[name]) or (-1,) * 4 for name in COLORS])
        if seed == 0 and len(boxes) % 7 == 0 and len(boxes) < 4000:
            screens[len(boxes) - 1] = screen
        return result

    game.match.game.step = step
    for _ in range(DECISIONS):
        if game.step(*agent.choose(game.views[1])[0]):
            break
    return np.array(game.frames, dtype=int), np.array(boxes), screens


def compare_positions(ram, boxes):
    """How often RAM agrees with the screen, to within one pixel."""
    ball, right, left = boxes[:, 0], boxes[:, 1], boxes[:, 2]
    shown = (ram[:, 1] > 0) & (ball[:, 0] >= 0)
    # skip frames where the ball or a paddle is partly hidden behind a wall
    whole_ball = shown & (ball[:, 3] - ball[:, 2] == 3)
    result = {
        "frames": len(ram),
        "ball_visible_agrees": float(((ram[:, 1] > 0) == (ball[:, 0] >= 0)).mean()),
        "ball_x_agrees": float((ram[shown, 0] - ball[shown, 0] == X_OFFSET).mean()),
        "ball_y_agrees": float((abs(ram[whole_ball, 1] - ball[whole_ball, 2] - Y_OFFSET) <= 1).mean()),
        "ball_x_range": [int(ram[shown, 0].min()), int(ram[shown, 0].max())],
        "ball_y_range": [int(ram[shown, 1].min()), int(ram[shown, 1].max())],
    }
    for name, column, box in (("right", 2, right), ("left", 3, left)):
        whole = box[:, 3] - box[:, 2] == 15
        result[f"{name}_paddle_y_agrees"] = float(
            (abs(ram[whole, column] - box[whole, 2] - Y_OFFSET) <= 1).mean())
        result[f"{name}_paddle_y_range"] = [int(ram[:, column].min()), int(ram[:, column].max())]
    # flip the picture and measure again: does 256 - x give the flipped ball position?
    flipped_left_edge = 159 - ball[shown, 1]
    result["mirrored_ball_x_agrees"] = float(
        ((256 - ram[shown, 0]) - flipped_left_edge == X_OFFSET).mean())
    result["mirrored_paddle_x"] = [int(159 - left[left[:, 0] >= 0, 1].max()),
                                   int(right[right[:, 0] >= 0, 0].min())]
    return result


def compare_velocities(ram):
    """At each decision, compare velocity over the last 1, 2 and 4 frames with what comes next."""
    rows = []
    for t in range(7, len(ram) - 4, 4):
        window = ram[t - 4:t + 5]
        if (window[:, 1] == 0).any() or abs(np.diff(window[:, 0])).max() > 20:
            continue
        for axis in (0, 1):
            steps = np.diff(window[:, axis])
            signs = np.sign(steps[steps != 0])
            past, future = steps[:4], steps[4:]
            signs_past, signs_future = np.sign(past[past != 0]), np.sign(future[future != 0])
            if len(signs) == 0 or len(signs_future) == 0 or len(set(signs_future)) > 1:
                continue                    # no clear answer to compare with
            turned = len(set(signs_past)) > 1 or (
                len(signs_past) > 0 and signs_past[-1] != signs_future[0])
            rows.append([axis, turned, future.mean(), past[-1:].mean(), past[-2:].mean(), past.mean()])
    rows, result = np.array(rows, dtype=float), {}
    for axis, name in enumerate("xy"):
        for label, turned in (("steady", 0), ("just_bounced", 1)):
            part = rows[(rows[:, 0] == axis) & (rows[:, 1] == turned)]
            result[f"{name}_{label}"] = {"decisions": len(part)} | {
                f"last_{n}_frames": {
                    "wrong_or_zero_direction": round(float((np.sign(part[:, c]) != np.sign(part[:, 2])).mean()), 3),
                    "average_error_px_per_frame": round(float(abs(part[:, c] - part[:, 2]).mean()), 3)}
                for n, c in ((1, 3), (2, 4), (4, 5))}
    return result


def draw_overlay(ram, screens, path):
    """Draw RAM positions and velocity arrows on real screens, including one bounce."""
    times = [t for t in screens if t > 8 and (ram[t - 8:t + 1, 1] > 0).all()]
    bounce = [t for t in times if np.sign(ram[t, 1] - ram[t - 1, 1]) * np.sign(ram[t, 1] - ram[t - 4, 1]) < 0]
    chosen = times[10:60:25] + bounce[:2]
    figure, axes = plt.subplots(1, len(chosen), figsize=(4.2 * len(chosen), 6.2), squeeze=False)
    for ax, t in zip(axes[0], chosen):
        ax.imshow(screens[t], interpolation="nearest")
        x, y = ram[t, 0] - X_OFFSET, ram[t, 1] - Y_OFFSET
        ax.add_patch(plt.Rectangle((x - 1, y - 1), 3, 5, fill=False, ec="cyan", lw=2))
        for column, left_edge in ((2, 140), (3, 16)):
            ax.add_patch(plt.Rectangle((left_edge - 1, ram[t, column] - Y_OFFSET - 1), 5, 17,
                                       fill=False, ec="cyan", lw=2))
        for n, color in ((4, "yellow"), (1, "red")):
            velocity = (ram[t, :2] - ram[t - n, :2]) / n * 12
            ax.annotate("", (x + 1 + velocity[0], y + 2 + velocity[1]), (x + 1, y + 2),
                        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2})
        ax.set_title("just bounced" if t in bounce else "steady flight")
        ax.axis("off")
    figure.suptitle("RAM positions (cyan) on the real screen. Velocity from the last 4 frames "
                    "(yellow, what the agent sees) and last frame (red)")
    figure.tight_layout()
    figure.savefig(path, dpi=110)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        games = list(pool.map(record, range(4)))
    ram = np.concatenate([game[0] for game in games])
    boxes = np.concatenate([game[1] for game in games])
    result = {"positions": compare_positions(ram, boxes), "velocities": compare_velocities(ram)}
    (OUT / "ram_validation.json").write_text(json.dumps(result, indent=2))
    draw_overlay(games[0][0], games[0][2], OUT / "ram_overlay.png")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
