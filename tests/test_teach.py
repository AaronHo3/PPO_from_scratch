"""Check that the teacher and student see the same moment, and that copying works."""
import numpy as np
import pytest
import torch

from ppo_pong import AtariActorCritic, collect_rollout
from privileged_experiment import FIXED, RamPong
from teach import (
    TEACHER,
    TeacherEnvs,
    TeacherPong,
    copy_loss,
    copy_teacher,
    load_teacher,
)
from two_player_pong import TwoPlayerPong


def test_student_and_teacher_views_match_the_original_games():
    game, pixels, numbers = TeacherPong(3, FIXED), TwoPlayerPong(3), RamPong(3, FIXED)
    rng = np.random.default_rng(0)

    def check(views, pixel_views, number_views):
        np.testing.assert_array_equal(np.stack(views), np.stack(pixel_views))
        np.testing.assert_allclose(np.stack(game.teacher_views()), np.stack(number_views), atol=1e-6)

    check(game.reset(), pixels.reset(), numbers.reset())
    finished = 0
    for _ in range(1500):
        actions = rng.integers(0, 6, 2)
        (views, _, done), (pixel_views, _, _), (number_views, _, _) = (
            g.step(*actions) for g in (game, pixels, numbers))
        if done:
            finished += 1
            views, pixel_views, number_views = game.reset(), pixels.reset(), numbers.reset()
        check(views, pixel_views, number_views)
    assert finished                      # the reset was covered too


def test_hints_line_up_with_the_rollout():
    envs = TeacherEnvs(FIXED, n_games=1)
    obs = torch.as_tensor(envs.reset())
    first = envs.games[0].teacher_views()
    torch.manual_seed(0)
    net = AtariActorCritic(6)
    *_, obs, _ = collect_rollout(envs, net, obs, 5, "cpu")
    hints = envs.take_hints()
    assert hints.shape[:2] == (5, 2)
    np.testing.assert_array_equal(hints[0], np.stack(first))
    upcoming = np.stack(envs.games[0].teacher_views())
    collect_rollout(envs, net, obs, 5, "cpu")
    np.testing.assert_array_equal(envs.take_hints()[0], upcoming)


def test_copy_loss_is_zero_only_when_they_agree():
    logits = torch.tensor([[2.0, 0.0, -1.0]])
    assert copy_loss(logits, logits + 5).item() == pytest.approx(0, abs=1e-6)
    assert copy_loss(logits, -logits).item() > 0.1


def test_copying_improves_the_student_and_leaves_the_teacher_alone():
    teacher, options = load_teacher(TEACHER)
    before = [p.clone() for p in teacher.parameters()]
    torch.manual_seed(0)
    history = []
    copy_teacher(AtariActorCritic(6), teacher, TeacherEnvs(options, n_games=1), 256 * 6, "cpu",
                 log=history.append)
    assert history[-1]["copy_loss"] < history[0]["copy_loss"]
    assert all(torch.equal(a, b) for a, b in zip(before, teacher.parameters()))
