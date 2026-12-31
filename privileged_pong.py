"""Two-player Pong where each player sees exact positions instead of pixels."""
import numpy as np
import os
import sys

from ppo import ActorCritic
from ppo_pong import train
from selfplay import SelfPlayEnvs

from two_player_pong import TwoPlayerPong


class PrivilegedPong(TwoPlayerPong):
    """The same game, but each view is 8 numbers read from the game's memory."""
    def reset(self):
        self.previous = None    # no last position yet
        return super().reset()

    def _views(self):
        ram = self.game.unwrapped.ale.getRAM().astype(np.float32)
        now = ram[[49, 54, 51, 50]]    # ball x, ball y, right paddle, left paddle

        if self.previous is None:
            velocity = np.zeros(4)
        else:
            velocity = now - self.previous 
        ball_hidden = now[1] == 0
        ball_was_hidden = self.previous is not None and self.previous[1] == 0
        if ball_hidden or ball_was_hidden:
            velocity[:2] = 0 
        if ball_hidden:
            now[0] = 128            
        self.previous = now

        # scale everything to small numbers, which are easier to learn from
        ball_x, ball_y, right_y, left_y = now / 256
        ball_vx, ball_vy, right_vy, left_vy = velocity / 16

        right_view = np.array([ball_x, ball_y, ball_vx, ball_vy,
                               right_y, right_vy, left_y, left_vy], dtype=np.float32)
        left_view = np.array([1 - ball_x, ball_y, -ball_vx, ball_vy,
                              left_y, left_vy, right_y, right_vy], dtype=np.float32)
        return right_view, left_view


if __name__ == "__main__":
    total_steps = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000_000
    os.makedirs("snapshots_privileged", exist_ok=True)
    net = ActorCritic(obs_dim=8, n_actions=6)      
    envs = SelfPlayEnvs(game_class=PrivilegedPong)             
    train(total_steps, "cpu", envs=envs, net=net, save_path="privileged.pt",
          snapshot_dir="snapshots_privileged")