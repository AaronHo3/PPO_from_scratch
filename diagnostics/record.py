"""Record one full game between two saved agents, with their names and the score.

    uv run python -m diagnostics.record OUT.mp4 LEFT.pt "Left name" RIGHT.pt "Right name"
"""
import argparse
import subprocess

import cv2
import numpy as np
import torch

from diagnostics.play import MAX_STEPS, Agent, Recorder

LEFT_COLOR, RIGHT_COLOR = (213, 130, 74), (92, 186, 92)     # the paddles' colors
WIDTH, HEIGHT, HEADER, FPS = 640, 840, 64, 30


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "left", "left_name", "right", "right_name"):
        parser.add_argument(name)
    parser.add_argument("--seed", type=int, default=3000)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    game, agents, points = Recorder(args.seed), [Agent(args.right), Agent(args.left)], [0, 0]
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
         f"{WIDTH}x{HEIGHT + HEADER}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "26",
         "-pix_fmt", "yuv420p", args.out], stdin=subprocess.PIPE)
    assert encoder.stdin is not None
    done, picture = False, np.zeros((HEIGHT + HEADER, WIDTH, 3), np.uint8)
    for _ in range(MAX_STEPS):
        before = len(game.rewards)
        done = game.step(*[int(agent.choose([agent.look(game, side)])[0][0])
                           for side, agent in enumerate(agents)])
        for reward in game.rewards[before:]:
            points = [total + (r > 0) for total, r in zip(points, reward)]
        picture = np.zeros((HEIGHT + HEADER, WIDTH, 3), np.uint8)
        picture[HEADER:] = cv2.resize(game.match.screen, (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST)
        for x, text, color in ((16, f"{args.left_name} {points[1]}", LEFT_COLOR),
                               (330, f"{args.right_name} {points[0]}", RIGHT_COLOR)):
            cv2.putText(picture, text, (x, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
        encoder.stdin.write(picture.tobytes())
        if done:
            break
    encoder.stdin.write(picture.tobytes() * FPS)            # hold the final score for a second
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print(f"{args.out}: {args.left_name} {points[1]} - {args.right_name} {points[0]}, finished: {done}")


if __name__ == "__main__":
    main()
