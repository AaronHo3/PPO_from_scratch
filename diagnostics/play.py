"""Play the saved agents against each other and record every emulator frame.

    uv run python -m diagnostics.play                 # every match, results/diagnostics/
    uv run python -m diagnostics.play head_to_head    # only the named matches

Nothing is trained here and no checkpoint is changed.
"""
import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from diagnostics.rallies import find_flights
from match import MatchPong
from ppo import ActorCritic
from ppo_pong import AtariActorCritic
from privileged_experiment import Options, build_net, observe
from two_player_pong import LEFT, RIGHT

OUT = Path("results/diagnostics")
RAM = [49, 54, 51, 50]          # ball x, ball y, right paddle, left paddle
MAX_STEPS = 5000                # agent decisions; a normal game takes about 3,000
FIRST_SEED = 2000               # not used in training or in match.py
WORKERS = 9

PRIVILEGED, VISUAL = "checkpoints/privileged_v1.pt", "selfplay.pt"


class Agent:
    """A saved network, or a random player, that picks actions from the right input."""
    def __init__(self, path, greedy=False):
        self.greedy, self.net = greedy, None
        self.view = 1           # which view it reads: 0 is pixels, 1 is numbers
        self.options = None     # set for agents trained by privileged_experiment.py
        if path == "random":
            return
        weights = torch.load(path, map_location="cpu")
        config = Path(path).with_name("config.json")
        if config.exists():
            self.options = Options(**json.loads(config.read_text())["options"])
            self.net = build_net(self.options)
        elif "body.0.weight" in weights:
            self.net, self.view = AtariActorCritic(n_actions=6), 0
        else:
            self.net = ActorCritic(obs_dim=8, n_actions=6)
        self.net.load_state_dict(weights)

    def look(self, game, side):
        """Return what this agent sees when playing on the given side of a game."""
        if self.options:
            return observe(np.array(game.history[-5:]), self.options)[side]
        return game.views[self.view][side]

    @torch.no_grad()
    def choose(self, views):
        """Return (actions, probabilities) for a batch of views."""
        if self.net is None:
            probs = torch.full((len(views), 6), 1 / 6)
        else:
            obs = torch.as_tensor(np.stack(views))
            probs = self.net(obs)[0].probs if self.view == 0 else self.net.actor(obs).softmax(-1)
        actions = probs.argmax(-1) if self.greedy else Categorical(probs).sample()
        return actions.numpy(), probs.numpy()


class Recorder:
    """One game that remembers RAM, actions and rewards for every emulator frame."""
    def __init__(self, seed):
        self.match = MatchPong(seed)
        self.frames, self.rewards = [], []
        self.views = self.match.reset()
        self.history = [self._ram()]    # like frames, but includes the starting position
        self.original_step = self.match.game.step
        self.match.game.step = self._step

    def _ram(self):
        return self.match.game.unwrapped.ale.getRAM()[RAM]

    def _step(self, actions):
        result = self.original_step(actions)
        self.frames.append(self._ram())
        self.history.append(self.frames[-1])
        self.rewards.append((result[1][RIGHT], result[1][LEFT]))
        return result

    def step(self, right, left):
        self.views, _, done = self.match.step(right, left)
        return done


def play_games(job):
    """Play several games of A against B. A plays right in even-numbered games."""
    path_a, path_b, greedy_a, greedy_b, numbers = job
    torch.set_num_threads(1)
    torch.manual_seed(numbers[0])
    agents = Agent(path_a, greedy_a), Agent(path_b, greedy_b)
    # games 0 and 1 share a seed with the sides swapped, and so on
    games = {n: Recorder(FIRST_SEED + n // 2) for n in numbers}
    actions = {n: [] for n in numbers}
    probs = {n: [] for n in numbers}
    finished, active = set(), list(numbers)

    for _ in range(MAX_STEPS):
        chosen = {n: [None, None] for n in active}
        chances = {n: [None, None] for n in active}
        for which, agent in enumerate(agents):
            sides = [(n + which) % 2 for n in active]
            views = [agent.look(games[n], side) for n, side in zip(active, sides)]
            for n, side, action, prob in zip(active, sides, *agent.choose(views)):
                chosen[n][side], chances[n][side] = int(action), prob
        for n in list(active):
            actions[n].append(chosen[n])
            probs[n].append(chances[n])
            if games[n].step(*chosen[n]):
                finished.add(n)
                active.remove(n)
        if not active:
            break
    return [summarize(n, games[n], actions[n], probs[n], n in finished) for n in numbers]


def summarize(number, game, actions, probs, finished):
    """Turn one recorded game into scores, flights and decision data, from A's side."""
    frames, rewards = np.array(game.frames, dtype=int), np.array(game.rewards)
    a = number % 2              # the side A plays: 0 right, 1 left
    points = [int(((rewards[:, s] > 0)).sum()) for s in (a, 1 - a)]
    penalties = [int(((rewards[:, s] < 0) & (rewards[:, 1 - s] == 0)).sum()) for s in (a, 1 - a)]

    flights = find_flights(*frames.T)
    for flight in flights:
        flight["game"] = number
        flight["player"] = "A" if flight["side"] == a else "B"
        decision = min(flight["end"] // 4, len(actions) - 1)
        flight["action"] = actions[decision][flight["side"]]

    before = frames[np.maximum(np.arange(len(actions)) * 4 - 1, 0)]   # what each choice saw
    earlier = frames[np.maximum(np.arange(len(actions)) * 4 - 5, 0)]
    return {
        "game": {"number": number, "seed": FIRST_SEED + number // 2,
                 "a_side": "left" if a else "right", "finished": finished,
                 "a_points": points[0], "b_points": points[1],
                 "a_penalties": penalties[0], "b_penalties": penalties[1],
                 "decisions": len(actions), "emulator_frames": len(frames)},
        "flights": flights,
        "decisions": {"a_side": a, "actions": np.array(actions, dtype=np.uint8),
                      "probs": np.array(probs, dtype=np.float32),
                      "state": before.astype(np.int16), "previous": earlier.astype(np.int16)},
    }


def average_entropy(probs):
    """How random the choices are, averaged over decisions. 0 means fully certain."""
    return float(-(probs * np.log(probs + 1e-9)).sum(1).mean())


def average_where(values, mask):
    """Average of the values where mask is true, or None if there are none."""
    return round(float(values[mask].mean()), 3) if mask.any() else None


def describe_choices(games):
    """How random each player is and when it presses fire, over all its decisions."""
    result = {}
    for which, name in enumerate("AB"):
        rows = []
        for game in games:
            d = game["decisions"]
            side = (d["a_side"] + which) % 2
            now, old = d["state"].astype(float), d["previous"].astype(float)
            visible = (now[:, 1] > 0) & (old[:, 1] > 0)
            toward = (now[:, 0] - old[:, 0]) * (1 if side == 0 else -1)
            rows.append(np.column_stack([
                d["probs"][:, side], visible, toward, now[:, 1] - old[:, 1],
                now[:, 2 + side] - old[:, 2 + side], d["actions"][:, side]]))
        data = np.concatenate(rows)
        p, visible, toward, vy, paddle = data[:, :6], data[:, 6] > 0, data[:, 7], data[:, 8], data[:, 9]
        fire = p[:, [1, 4, 5]].sum(1)
        moves = p[:, [0, 2, 3]] + p[:, [1, 4, 5]]      # stay, up, down, ignoring fire
        coming = visible & (toward > 0)
        result[name] = {
            "entropy": round(average_entropy(p), 3), "movement_entropy": round(average_entropy(moves), 3),
            "action_share": np.bincount(data[:, 10].astype(int), minlength=6).tolist(),
            "fire_probability": {
                "all": average_where(fire, np.ones(len(p), bool)), "ball_hidden": average_where(fire, ~visible),
                "ball_coming": average_where(fire, coming),
                "ball_coming_and_rising": average_where(fire, coming & (vy < 0)),
                "ball_coming_and_falling": average_where(fire, coming & (vy > 0)),
                "paddle_moving_up": average_where(fire, coming & (paddle < 0)),
                "paddle_still": average_where(fire, coming & (paddle == 0)),
                "paddle_moving_down": average_where(fire, coming & (paddle > 0))}}
    return result


def matches():
    """Every match in Phase 1: name -> (A, B, A greedy, B greedy, number of games)."""
    plan = {
        "head_to_head": (PRIVILEGED, VISUAL, False, False, 100),
        "privileged_greedy": (PRIVILEGED, VISUAL, True, False, 100),
        "visual_greedy": (PRIVILEGED, VISUAL, False, True, 100),
        "both_greedy": (PRIVILEGED, VISUAL, True, True, 40),
        "privileged_vs_itself": (PRIVILEGED, PRIVILEGED, False, False, 40),
        "visual_vs_itself": (VISUAL, VISUAL, False, False, 40),
    }
    for path in sorted(Path("snapshots_privileged").glob("*.pt")):
        plan[f"privileged_{path.stem[-5:]}_vs_visual"] = (str(path), VISUAL, False, False, 20)
    for path in sorted(Path("snapshots").glob("*.pt")):
        plan[f"privileged_vs_visual_{path.stem[-5:]}"] = (PRIVILEGED, str(path), False, False, 20)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="matches to play (default: all)")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    plan = matches()
    unknown = set(args.names) - set(plan)
    if unknown:
        parser.error(f"unknown match {sorted(unknown)}; choose from {list(plan)}")
    args.out.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(WORKERS) as pool:
        waiting = {}
        for name in args.names or plan:
            *setup, n_games = plan[name]
            # keep each pair of games (same seed, sides swapped) together
            chunks = [list(range(i, min(i + 10, n_games))) for i in range(0, n_games, 10)]
            waiting[name] = [pool.submit(play_games, (*setup, chunk)) for chunk in chunks]
        for name, futures in waiting.items():
            games = [game for future in futures for game in future.result()]
            a, b, greedy_a, greedy_b, _ = plan[name]
            done = [g["game"] for g in games if g["game"]["finished"]]
            margin = np.array([g["a_points"] - g["b_points"] for g in done])
            record = {"A": a, "B": b, "a_greedy": greedy_a, "b_greedy": greedy_b,
                      "choices": describe_choices(games),
                      "games": [g["game"] for g in games]}
            (args.out / f"{name}.json").write_text(json.dumps(record, indent=1))
            with gzip.open(args.out / f"{name}_flights.json.gz", "wt") as file:
                json.dump([f for g in games for f in g["flights"]], file)
            print(f"{name:<28} finished {len(done):>3}/{len(games)}  A wins {(margin > 0).sum():>3}"
                  f"  margin {margin.mean() if len(done) else float('nan'):+.1f}", flush=True)


if __name__ == "__main__":
    main()
