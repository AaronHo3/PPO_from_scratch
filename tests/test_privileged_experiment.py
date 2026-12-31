"""Check the experiment code: version 1 is reproduced exactly, and each fix works."""
import numpy as np
import pytest
import torch

from ppo import ActorCritic
from privileged_experiment import (
    EXPERIMENTS,
    FIXED,
    Options,
    PrivilegedEnvs,
    RamPong,
    build_net,
    observe,
)
from privileged_pong import PrivilegedPong

RELATIVE = EXPERIMENTS["relative"]


def test_version1_sees_and_scores_exactly_what_the_original_did():
    old, new = PrivilegedPong(3), RamPong(3, Options())
    rng = np.random.default_rng(0)
    np.testing.assert_array_equal(np.stack(old.reset()), np.stack(new.reset()))
    for _ in range(1500):
        actions = rng.integers(0, 6, 2)
        views, reward, done = old.step(*actions)
        new_views, rewards, new_done = new.step(*actions)
        np.testing.assert_allclose(np.stack(views), np.stack(new_views), atol=1e-6)
        assert (reward, -reward, done) == (*rewards, new_done)
        if done:
            np.testing.assert_array_equal(np.stack(old.reset()), np.stack(new.reset()))


def test_version1_network_matches_the_original():
    torch.manual_seed(0)
    old = ActorCritic(8, 6)
    torch.manual_seed(0)
    new = build_net(Options())
    assert all(torch.equal(a, b) for a, b in zip(old.state_dict().values(), new.state_dict().values()))


def bouncing_frames():
    # moving right 2 per frame; rises 3 frames at 2 per frame, then falls for 1
    return [[100, 54, 100, 100], [102, 52, 100, 100], [104, 50, 100, 100],
            [106, 48, 100, 100], [108, 50, 100, 100]]


def test_fixed_velocity_points_the_right_way_after_a_bounce():
    assert observe(bouncing_frames(), Options())[0][3] < 0       # the version 1 bug
    right, left = observe(bouncing_frames(), FIXED)
    assert right[3] == pytest.approx(2 * 4 / 16) == left[3]
    assert right[2] == pytest.approx(2 * 4 / 16) == -left[2]


def test_fix_changes_nothing_in_steady_flight():
    frames = [[100 + 2 * i, 60 + i, 100, 100] for i in range(5)]
    np.testing.assert_array_equal(observe(frames, Options()), observe(frames, FIXED))


def test_relative_inputs():
    frames = [[180 - 8 + 2 * i, 106, 100, 60] for i in range(5)]
    right, left = observe(frames, RELATIVE)
    assert len(right) == 16
    assert right[8] == pytest.approx(0)                          # lined up with its paddle
    assert left[8] == pytest.approx(40 / 32)                     # ball is below its paddle
    assert (right[12], left[12]) == (1, 0)                       # approaching only the right
    hidden = [[0, 0, 100, 60]] * 5
    assert observe(hidden, RELATIVE)[0][8:].tolist() == [0] * 8


def test_mirrored_game_gives_swapped_views():
    frames = np.array(bouncing_frames())
    frames[:, 2:] = [90, 130]
    mirrored = frames.copy()
    mirrored[:, 0] = 256 - frames[:, 0]
    mirrored[:, 2:] = [130, 90]
    right, left = observe(frames, RELATIVE)
    mirrored_right, mirrored_left = observe(mirrored, RELATIVE)
    np.testing.assert_allclose(right, mirrored_left)
    np.testing.assert_allclose(left, mirrored_right)


@pytest.mark.parametrize("server, penalized", [("right", 0), ("left", 1)])
def test_serve_penalty_goes_to_the_player_who_stalls(server, penalized):
    game = RamPong(1, FIXED)
    game.reset()
    wait, seen = {"right": (0, 1), "left": (1, 0)}[server], []
    for _ in range(3000):
        _, rewards, done = game.step(*wait)      # one player never presses fire
        if rewards.sum() != 0:
            seen.append(rewards.tolist())
        if done or len(seen) > 2:
            break
    for rewards in seen:
        assert rewards[1 - penalized] == 0 and rewards[penalized] < 0
    if server == "right":
        assert seen, "expected the right player to be penalized"


def test_env_shapes():
    envs = PrivilegedEnvs(RELATIVE, n_games=2)
    assert envs.reset().shape == (4, 16)
    obs, rewards, dones, infos = envs.step([0, 1, 2, 3])
    assert obs.shape == (4, 16) and rewards.shape == dones.shape == (4,) and len(infos) == 4


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_network_fits_what_each_experiment_sees(name):
    options = EXPERIMENTS[name]
    views = observe(bouncing_frames(), options)
    assert build_net(options).act(torch.as_tensor(np.stack(views)))[0].shape == (2,)


def test_single_extra_inputs_match_the_full_set():
    full = observe(bouncing_frames(), RELATIVE)[0]
    assert observe(bouncing_frames(), EXPERIMENTS["only_own_gap"])[0][8] == full[8]
    np.testing.assert_array_equal(observe(bouncing_frames(), EXPERIMENTS["all_but_own_gap"])[0][8:], full[9:])


def test_gap_tiny_is_the_same_gap_at_the_original_scale():
    frames = [[150 + 2 * i, 126, 100, 100] for i in range(5)]
    big = observe(frames, EXPERIMENTS["only_own_gap"])[0][8]
    assert observe(frames, EXPERIMENTS["gap_tiny"])[0][8] == pytest.approx(big / 8)
    assert observe(frames, EXPERIMENTS["zoomed"])[0][[1, 4]] == pytest.approx([0, -26 / 32])
