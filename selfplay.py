"""Train a Pong agent by playing against itself.

    uv run selfplay.py          # full run, 10M steps; overwrites selfplay.pt
    uv run selfplay.py 60000    # quick check; also overwrites selfplay.pt
"""
import os
import sys

import gymnasium as gym
import numpy as np
import torch

from ppo_pong import train
from two_player_pong import TwoPlayerPong


class SelfPlayEnvs:
    """Several two-player games, presented as one list of players."""
    def __init__(self, n_games=8, seed=0, game_class=TwoPlayerPong):
        self.games = [game_class(seed + i) for i in range(n_games)]
        self.num_envs = 2 * n_games  # each game has two players
        self.action_space = gym.spaces.Discrete(6)
        self.scores = np.zeros(n_games)              # right player's score in each game

    def reset(self):
        views = []
        for game in self.games:
            views.extend(game.reset())               # adds the right view, then the left
        return np.stack(views)

    def step(self, actions):
        views, rewards, dones, infos = [], [], [], []
        for i, game in enumerate(self.games):
            game_views, reward, done = game.step(actions[2*i], actions[2*i + 1])
            self.scores[i] += reward
            right_info, left_info = {}, {}
            if done:
                right_info = {"episode": {"r": self.scores[i]}}
                left_info = {"episode": {"r": -self.scores[i]}}
                self.scores[i] = 0
                game_views = game.reset()
            views.extend(game_views)
            rewards.extend([reward, -reward])
            dones.extend([done, done])
            infos.extend([right_info, left_info])
        return np.stack(views), np.array(rewards), np.array(dones), infos

    def close(self):
        pass


def check_envs():
    """Play random moves and check that the games behave as expected."""
    envs = SelfPlayEnvs()
    obs = envs.reset()
    print(obs.shape)
    print("players:", envs.num_envs)
    print("left view is mirrored:", np.array_equal(obs[0], obs[1][:, :, ::-1]))

    rng = np.random.default_rng(0)
    points, total, final_scores = 0, 0.0, []
    for _ in range(2000):
        obs, rewards, dones, infos = envs.step(rng.integers(0, 6, 16))
        points += int((rewards > 0).sum())
        total += rewards.sum()
        final_scores += [float(info["episode"]["r"]) for info in infos if "episode" in info]
    print(rewards.shape, dones.shape, len(infos))
    print("points:", points, " sum of rewards:", total)
    print("final scores:", final_scores)


if __name__ == "__main__":
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    total_steps = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000_000
    os.makedirs("snapshots", exist_ok=True)
    train(total_steps, device, envs=SelfPlayEnvs(), save_path="selfplay.pt",
          snapshot_dir="snapshots")
