"""Split a recorded Pong game into ball flights, so we can see how points are won and lost.

A flight is one trip of the ball towards one player. It ends when that player returns
the ball or misses it. All positions are raw RAM values, recorded on every emulator
frame. One RAM unit is one screen pixel.
"""
from itertools import pairwise

import numpy as np

RIGHT, LEFT = 0, 1
PADDLE_X = 187           # ball x (own view) at which the ball reaches the paddle
BALL_HEIGHT = 4
PADDLE_HEIGHT = 16
PADDLE_SPEED = 5.5       # pixels per frame at full speed, measured by holding "up"
PADDLE_START_UP = 6      # frames a paddle needs to get up to speed


def mirror_x(ball_x):
    """Ball x as the left player sees it. Exact: checked against the screen."""
    return 256 - ball_x


def miss_distance(gap):
    """Pixels between ball and paddle, given ball y - paddle y. 0 means they overlap."""
    above = -(BALL_HEIGHT - 1) - gap
    below = gap - (PADDLE_HEIGHT - 1)
    return np.maximum(np.maximum(above, below), 0)


def find_flights(ball_x, ball_y, right_y, left_y):
    """Return one dict per flight, in order. Unfinished flights are left out."""
    ball_x, ball_y = np.asarray(ball_x, dtype=int), np.asarray(ball_y, dtype=int)
    paddles = [np.asarray(right_y, dtype=int), np.asarray(left_y, dtype=int)]
    spans, start, direction, serve = [], None, 0, True

    for t in range(1, len(ball_x)):
        if ball_y[t] == 0 or ball_y[t - 1] == 0:       # hidden: the point is over
            if start is not None:
                spans.append((start, t - 1, direction, serve, False))
            start = None
            continue
        step = np.sign(ball_x[t] - ball_x[t - 1])
        if step == 0:
            continue
        if start is None:
            start, direction, serve = t - 1, step, True
        elif step != direction:                        # turned around: a return
            spans.append((start, t - 1, direction, serve, True))
            start, direction, serve = t - 1, step, False
    if start is not None:                              # the game ended mid-flight
        final_x = ball_x[-1] if direction > 0 else mirror_x(ball_x[-1])
        if final_x > PADDLE_X:
            spans.append((start, len(ball_x) - 1, direction, serve, False))

    flights = [_describe(ball_x, ball_y, paddles, *span) for span in spans]
    for flight, following in pairwise(flights):
        if flight["returned"]:                         # what did this return lead to?
            flight["vx_out"] = following["vx_start"]
            flight["vy_out"] = following["vy_start"]
            flight["won_point"] = not following["returned"]
    return flights


def _describe(ball_x, ball_y, paddles, start, end, direction, serve, returned):
    """Measure one flight from the point of view of the player receiving the ball."""
    side = RIGHT if direction > 0 else LEFT
    own = paddles[side]
    x = ball_x[start:end + 1] if side == RIGHT else mirror_x(ball_x[start:end + 1])
    y = ball_y[start:end + 1]
    reached = np.nonzero(x >= PADDLE_X)[0]
    arrive = int(reached[0]) if len(reached) else len(x) - 1

    # a wall bounce is where the vertical direction flips
    dy = np.diff(y[:arrive + 1])
    moving = np.nonzero(dy)[0]
    flips = moving[1:][np.sign(dy[moving[1:]]) != np.sign(dy[moving[:-1]])]
    last_bounce = int(flips[-1]) if len(flips) else 0
    first_bounce = int(flips[0]) if len(flips) else arrive

    def speed(values, first, last):
        return float(values[last] - values[first]) / max(last - first, 1)

    gap = int(y[arrive] - own[start + arrive])
    # how far the paddle had to move to touch the ball, and how far it could have moved
    needed = int(miss_distance(y[arrive] - own[start]))
    possible = PADDLE_SPEED * max(arrive - PADDLE_START_UP, 0)
    # was the paddle in the right place shortly before the ball arrived?
    recent = own[start + max(arrive - 12, 0):start + arrive + 1]
    lined_up = bool((miss_distance(y[arrive] - recent) == 0).any())
    return {
        "side": side, "start": start, "end": end, "arrive": start + arrive,
        "serve": bool(serve), "returned": bool(returned),
        "gap": gap, "miss_px": int(miss_distance(gap)),
        "arrive_y": int(y[arrive]), "was_lined_up": lined_up,
        "frames": arrive, "bounces": len(flips),
        "frames_since_bounce": arrive - last_bounce if len(flips) else None,
        "vx_in": speed(x, max(arrive - 8, 0), arrive),
        "vy_in": speed(y, max(arrive - 8, last_bounce), arrive),
        "vx_start": speed(x, 0, min(8, arrive)),
        "vy_start": speed(y, 0, min(8, max(first_bounce, 1), arrive)),
        "needed_px": needed, "reachable": bool(needed <= possible),
        "paddle_move": int(own[start + arrive] - own[max(start + arrive - 4, 0)]),
        "vx_out": None, "vy_out": None, "won_point": None,
    }
