"""Experiment: can the agent trained on one-player Pong play two-player Pong?

    uv run two_player_experiment.py        # 40 games per matchup

The control matters most: the agent plays its usual opponent, but through the
frame processing in two_player_pong.py. If it still wins, that code is not to blame
for a poor two-player result.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import ale_py
import gymnasium as gym
import imageio
import numpy as np
import torch

from ppo_pong import AtariActorCritic
from two_player_pong import FRAME_SKIP, MAX_START_DELAY, FrameStack, TwoPlayerPong

N_ACTIONS = 6
RESULTS_FILE = Path("results/two_player_baseline.json")
VIDEO_FILE = Path("videos/two-player-baseline.mp4")
MATCHUPS = {
    # name: (right player, left player), scored from the first-named player's side
    "Control: trained vs built-in opponent": ("trained", "built-in"),
    "Trained (right) vs random": ("trained", "random"),
    "Trained (left) vs random": ("random", "trained"),
    "Random vs random": ("random", "random"),
}


class OnePlayerPong:
    """Normal Pong against the built-in opponent, using the two-player frame processing."""
    def __init__(self, seed):
        self.game = gym.make("PongNoFrameskip-v4")
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.game.reset(seed=self.seed)
        for _ in range(self.rng.integers(1, MAX_START_DELAY + 1)):
            screen, *_ = self.game.step(0)
        self.stack = FrameStack(screen)
        return self.stack.frames, None

    def step(self, right_action, _left_action):
        screens, reward, done = [], 0.0, False
        for _ in range(FRAME_SKIP):
            screen, r, terminated, truncated, _ = self.game.step(int(right_action))
            screens.append(screen)
            reward += float(r)
            done = terminated or truncated
            if done:
                break
        self.stack.add(screens)
        return (self.stack.frames, None), reward, done


def choose_actions(player, views, net, rng):
    """Pick one action per game: from the trained network, or at random."""
    if player != "trained":
        return rng.integers(0, N_ACTIONS, len(views))
    with torch.no_grad():
        actions, _, _ = net.act(torch.as_tensor(np.stack(views)))
    return actions.numpy()


def play_matchup(name, n_games, video=None):
    """Play n_games full games and return each final score for the first-named player."""
    gym.register_envs(ale_py)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = AtariActorCritic(N_ACTIONS)
    net.load_state_dict(torch.load("pong.pt", map_location="cpu"))

    right, left = MATCHUPS[name]
    game_type = OnePlayerPong if left == "built-in" else TwoPlayerPong
    games = [game_type(seed=1000 + i) for i in range(n_games)]
    views = [game.reset() for game in games]
    scores = np.zeros(n_games)
    playing = list(range(n_games))
    screens = []

    while playing:
        right_actions = choose_actions(right, [views[i][0] for i in playing], net, rng)
        left_actions = choose_actions(left, [views[i][1] for i in playing], net, rng)
        still_playing = []
        for i, right_action, left_action in zip(playing, right_actions, left_actions):
            views[i], reward, done = games[i].step(right_action, left_action)
            scores[i] += reward
            if not done:
                still_playing.append(i)
        if video:
            screens.append(games[0].screen)
        playing = still_playing

    if video:
        VIDEO_FILE.parent.mkdir(exist_ok=True)
        imageio.mimsave(video, screens, fps=30, macro_block_size=1)
    return (scores if left != "trained" else -scores).tolist()


def main():
    """Run every matchup in parallel, print a table, and save all scores."""
    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    with ProcessPoolExecutor(len(MATCHUPS) + 1) as pool:
        jobs = {name: pool.submit(play_matchup, name, n_games) for name in MATCHUPS}
        clip = pool.submit(play_matchup, "Trained (right) vs random", 1, VIDEO_FILE)
        results = {name: job.result() for name, job in jobs.items()}
        clip.result()

    print(f"{'Matchup':<40} {'wins':>7} {'average score':>16}")
    for name, scores in results.items():
        wins = sum(score > 0 for score in scores)
        margin = 1.96 * np.std(scores, ddof=1) / len(scores) ** 0.5
        print(f"{name:<40} {wins:>3}/{len(scores):<3} {np.mean(scores):>+8.1f} ± {margin:.1f}")
    RESULTS_FILE.parent.mkdir(exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
