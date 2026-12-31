"""Check the 8 numbers the privileged agent sees, and how points are shared out."""
import numpy as np
import pytest
import torch

from ppo import ActorCritic
from ppo_pong import collect_rollout
from privileged_pong import PrivilegedPong
from selfplay import SelfPlayEnvs


class FakeGame:
    """Stands in for the emulator, so a test can choose the RAM values."""
    def __init__(self):
        self.ram = np.zeros(128, dtype=np.uint8)
        self.unwrapped = self.ale = self

    def getRAM(self):
        return self.ram

    def place(self, ball_x, ball_y, right_y, left_y):
        self.ram[[49, 54, 51, 50]] = ball_x, ball_y, right_y, left_y


@pytest.fixture
def pong():
    game = PrivilegedPong.__new__(PrivilegedPong)     # skip starting the emulator
    game.game, game.previous = FakeGame(), None
    return game


def test_positions_are_scaled_and_mirrored(pong):
    pong.game.place(192, 64, 128, 96)
    right, left = pong._views()
    assert right == pytest.approx([0.75, 0.25, 0, 0, 0.5, 0, 0.375, 0])
    assert left == pytest.approx([0.25, 0.25, 0, 0, 0.375, 0, 0.5, 0])


def test_velocity_is_mirrored_sideways_only(pong):
    pong.game.place(100, 100, 100, 100)
    pong._views()
    pong.game.place(108, 96, 104, 100)
    right, left = pong._views()
    assert right[2:4] == pytest.approx([0.5, -0.25])
    assert left[2:4] == pytest.approx([-0.5, -0.25])
    assert right[5] == pytest.approx(0.25) and left[7] == pytest.approx(0.25)


def test_hidden_ball_looks_the_same_to_both_players(pong):
    pong.game.place(200, 100, 100, 100)
    pong._views()
    pong.game.place(0, 0, 100, 100)
    right, left = pong._views()
    assert right[:4] == pytest.approx([0.5, 0, 0, 0])
    assert left[:4] == pytest.approx([0.5, 0, 0, 0])
    pong.game.place(120, 90, 100, 100)                # no fake jump when it reappears
    assert pong._views()[0][2:4] == pytest.approx([0, 0])


@pytest.mark.xfail(reason="known v1 bug: velocity over 4 frames is wrong after a bounce", strict=True)
def test_velocity_points_the_right_way_just_after_a_bounce(pong):
    pong.game.place(100, 50, 100, 100)
    pong._views()
    # rises for 3 frames, bounces, then falls for 1: it is now moving down
    pong.game.place(108, 48, 100, 100)
    assert pong._views()[0][3] > 0


class OnePointGame:
    """A game that gives fixed views and one fixed reward."""
    def __init__(self, seed):
        self.reward = 1.0 if seed % 2 == 0 else -1.0

    def reset(self):
        return np.zeros(8, np.float32), np.ones(8, np.float32)

    def step(self, right, left):
        return self.reset(), self.reward, False


def test_rewards_and_rollout_shapes():
    envs = SelfPlayEnvs(n_games=2, game_class=OnePointGame)
    obs = torch.as_tensor(envs.reset())
    batch = collect_rollout(envs, ActorCritic(8, 6), obs, 5, "cpu")
    all_obs, actions, log_probs, values, rewards, dones, _, _ = batch
    assert all_obs.shape == (5, 4, 8) and all_obs.dtype == torch.float32
    for part in (actions, log_probs, values, rewards, dones):
        assert part.shape == (5, 4)
    assert rewards[0].tolist() == [1, -1, -1, 1]
