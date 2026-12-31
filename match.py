"""Play the privileged agent (exact positions) against the visual agent (pixels)."""
import json

import numpy as np
import torch

from measure_selfplay import choose_actions, load_agent
from ppo import ActorCritic
from privileged_pong import PrivilegedPong
from two_player_pong import TwoPlayerPong

N_GAMES = 20
MAX_STEPS = 5000


class MatchPong(PrivilegedPong):
    """One game that gives both kinds of view: pixels and numbers."""
    def _views(self):
        return TwoPlayerPong._views(self), PrivilegedPong._views(self)


def play_game(privileged, visual, seed):
    """Play one game. Returns the privileged agent's score and whether it finished."""
    game = MatchPong(seed)
    pixels, numbers = game.reset()    # each holds (right view, left view)
    side = seed % 2                   # 0: privileged plays right, 1: plays left
    score, done = 0, False
    for _ in range(MAX_STEPS):
        actions = [0, 0]              # right action, left action
        actions[side] = choose_actions(privileged, np.stack([numbers[side]]))[0]
        actions[1 - side] = choose_actions(visual, np.stack([pixels[1 - side]]))[0]       
        (pixels, numbers), reward, done = game.step(*actions)
        score += reward if side == 0 else -reward           
        if done:
            break
    return score, done


if __name__ == "__main__":
    torch.manual_seed(0)
    privileged = ActorCritic(obs_dim=8, n_actions=6)
    privileged.load_state_dict(torch.load("privileged.pt"))
    visual = load_agent("selfplay.pt")

    results = [play_game(privileged, visual, seed) for seed in range(N_GAMES)]
    scores = [score for score, done in results if done]
    print("scores:", scores)
    print(f"privileged wins {np.mean(np.array(scores) > 0):.0%}  "
          f"average score {np.mean(scores):+.1f}  games {len(scores)}")

    with open("results/privileged_vs_visual.json", "w") as file:
        json.dump({"games": [{"privileged_side": "right" if seed % 2 == 0 else "left",
                              "privileged_score": score, "finished": done}
                             for seed, (score, done) in enumerate(results)]}, file, indent=2)
