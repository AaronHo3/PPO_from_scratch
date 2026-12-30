"""Measure self-play progress: the newest snapshot plays random moves and every snapshot.

    uv run measure_selfplay.py
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ppo_pong import AtariActorCritic
from selfplay import SelfPlayEnvs

N_GAMES = 20
MAX_STEPS = 5000  # stop waiting if a game goes on too long


def load_agent(path):
    """Load a saved agent, or return None for a player that moves at random."""
    if path is None:
        return None
    net = AtariActorCritic(n_actions=6)
    net.load_state_dict(torch.load(path, map_location="cpu"))
    return net


def choose_actions(agent, obs):
    """Pick one action for each view in obs."""
    if agent is None:
        return np.random.randint(0, 6, len(obs))
    with torch.no_grad():
        obs_tensor = torch.as_tensor(obs)
        actions, _, _ = agent.act(obs_tensor)
        return actions.cpu().numpy()


def play_match(path_a, path_b):
    """Play agent A against agent B. Returns A's win rate and average score."""
    torch.set_num_threads(2)
    torch.manual_seed(0)
    np.random.seed(0)
    agent_a, agent_b = load_agent(path_a), load_agent(path_b)
    envs = SelfPlayEnvs(n_games=N_GAMES, seed=1000)
    obs = envs.reset()

    # A plays on the right in even games and on the left in odd games, to be fair
    games = np.arange(N_GAMES)
    side = games % 2
    a_players = 2 * games + side
    b_players = 2 * games + (1 - side)

    results = {}  # game number -> A's final score
    actions = np.zeros(envs.num_envs, dtype=int)
    for _ in range(MAX_STEPS):
        actions[a_players] = choose_actions(agent_a, obs[a_players])
        actions[b_players] = choose_actions(agent_b, obs[b_players])
        obs, _, _, infos = envs.step(actions)
        for game in games:
            info = infos[a_players[game]]
            if "episode" in info and game not in results:
                results[game] = info["episode"]["r"]
        if len(results) == N_GAMES:
            break

    scores = list(results.values())
    win_rate = sum(1 for score in scores if score > 0) / len(scores)
    return win_rate, np.mean(scores), len(scores)


if __name__ == "__main__":
    snapshots = sorted(Path("snapshots").glob("*.pt"))
    if not snapshots:
        raise SystemExit("No snapshots found. Run `uv run selfplay.py` first.")
    newest = snapshots[-1]
    opponents = [None] + snapshots

    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(play_match, [newest] * len(opponents), opponents))

    print("Newest:", newest.name)
    for opponent, (win_rate, score, n_games) in zip(opponents, results):
        name = opponent.name if opponent else "random moves"
        print(f"{name:<22} wins {win_rate:>4.0%}  average score {score:+.1f}  games {n_games}")
