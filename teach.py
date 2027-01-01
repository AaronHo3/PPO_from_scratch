"""Use the privileged agent (exact positions) to teach a visual agent (pixels).

    uv run teach.py copy                        # 1. learn to copy the teacher
    uv run teach.py improve --start <agent.pt>  # 2. keep learning with PPO self-play
    uv run teach.py scratch --steps 10000000    # for comparison: PPO with no teacher

The student plays both sides of every game. At each step the teacher looks at the same
moment through the emulator's memory and says how likely it would be to take each action.
Because the student plays, it gets corrected in the positions its own mistakes lead to.
This is known as DAgger, or teacher-student learning.

Every run gets its own folder, experiments/teacher_student/<stage>/seed_<seed>/.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ppo import compute_gae
from ppo_pong import AtariActorCritic, collect_rollout, train
from privileged_experiment import RAM, Options, build_net, observe
from selfplay import SelfPlayEnvs
from two_player_pong import FRAME_SKIP, TwoPlayerPong

TEACHER = "experiments/full_10M/own_gap_no_anneal/seed_2/agent.pt"
LEARNING_RATE = 2.5e-4


class TeacherPong(TwoPlayerPong):
    """Two-player Pong that also remembers what the teacher needs: positions from memory."""
    def __init__(self, seed, options):
        super().__init__(seed)
        self.options, self.frames = options, []
        self.play_frame = self.game.step
        self.game.step = self._step_and_remember

    def _step_and_remember(self, actions):
        result = self.play_frame(actions)
        self.frames.append(self.game.unwrapped.ale.getRAM()[RAM])
        return result

    def reset(self):
        views = super().reset()
        self.frames = self.frames[-1:]   # forget the previous game and the start delay
        return views

    def teacher_views(self):
        """What the teacher sees right now: (right view, left view)."""
        self.frames = self.frames[-(FRAME_SKIP + 1):]
        return observe(self.frames, self.options)


class TeacherEnvs(SelfPlayEnvs):
    """The self-play games, keeping a teacher view for every screen the student sees."""
    def __init__(self, options, n_games=8, seed=0):
        self.games: list[TeacherPong]
        super().__init__(n_games, seed, game_class=lambda s: TeacherPong(s, options))
        self.hints = []

    def _remember(self):
        self.hints.append(np.stack([view for game in self.games for view in game.teacher_views()]))

    def reset(self):
        obs = super().reset()
        self.hints = []
        self._remember()
        return obs

    def step(self, actions):
        result = super().step(actions)
        self._remember()
        return result

    def take_hints(self):
        """Teacher views for the last rollout. The newest belongs to the next one."""
        *used, newest = self.hints
        self.hints = [newest]
        return np.stack(used)


def load_teacher(path):
    """Return a trained privileged agent and the options that define its inputs."""
    config = json.loads(Path(path).with_name("config.json").read_text())
    options = Options(**config["options"])
    teacher = build_net(options)
    teacher.load_state_dict(torch.load(path, map_location="cpu"))
    return teacher, options


def copy_loss(teacher_logits, student_logits):
    """How far the student's action probabilities are from the teacher's (KL divergence)."""
    return nn.functional.kl_div(student_logits.log_softmax(-1), teacher_logits.log_softmax(-1),
                                log_target=True, reduction="batchmean")


def copy_teacher(student, teacher, envs, total_steps, device, n_steps=128, n_epochs=4,
                 batch_size=256, save=None, log=None):
    """Train the student to act like the teacher in the games the student plays.

    The same cycle as train() in ppo_pong.py, but the actor learns from the teacher's
    probabilities instead of from rewards. The critic still learns from rewards, so it
    is ready when PPO takes over.
    """
    student = student.to(device)
    optimizer = torch.optim.Adam(student.parameters(), lr=LEARNING_RATE, eps=1e-5)
    obs = torch.as_tensor(envs.reset(), device=device)
    steps_per_iteration = n_steps * envs.num_envs
    n_iterations = total_steps // steps_per_iteration
    start = time.time()

    for iteration in range(n_iterations):
        all_obs, _, _, values, rewards, dones, obs, _ = collect_rollout(
            envs, student, obs, n_steps, device)
        with torch.no_grad():
            advice = teacher.actor(torch.as_tensor(envs.take_hints())).flatten(0, 1).to(device)
            _, last_value = student(obs)
        _, returns = compute_gae(rewards, values, dones, last_value)
        all_obs, returns = all_obs.flatten(0, 1), returns.flatten()

        stats = []
        for _ in range(n_epochs):
            for idx in torch.randperm(len(returns), device=device).split(batch_size):
                dist, new_values = student(all_obs[idx])
                difference = copy_loss(advice[idx], dist.logits)
                critic_loss = (returns[idx] - new_values).pow(2).mean()
                optimizer.zero_grad()
                (difference + 0.5 * critic_loss).backward()
                nn.utils.clip_grad_norm_(student.parameters(), 0.5)
                optimizer.step()
                same = (dist.logits.argmax(-1) == advice[idx].argmax(-1)).float().mean()
                stats.append(torch.stack([difference, critic_loss, same]).detach())

        if log:
            difference, critic_loss, same = torch.stack(stats).mean(0).tolist()
            steps = (iteration + 1) * steps_per_iteration
            log({"steps": steps, "seconds": time.time() - start, "copy_loss": difference,
                 "critic_loss": critic_loss, "same_top_action": same})
        if save and (iteration % 100 == 0 or iteration == n_iterations - 1):
            save(student, iteration)
    return student


def run(stage, seed, steps, start=None, teacher_path=TEACHER, root="experiments/teacher_student"):
    """Run one stage with one seed and save its settings, log, weights and snapshots."""
    student = AtariActorCritic(n_actions=6)
    if start:
        student.load_state_dict(torch.load(start, map_location="cpu"))
    folder = Path(root) / stage / f"seed_{seed}"
    folder.mkdir(parents=True)           # fails if it exists, so nothing is overwritten
    snapshots = folder / "snapshots"
    snapshots.mkdir()
    (folder / "settings.json").write_text(json.dumps(
        {"stage": stage, "seed": seed, "steps": steps, "start": start,
         "teacher": teacher_path if stage == "copy" else None}, indent=2))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    # the teacher is tiny, so one CPU thread is fastest
    torch.set_num_threads(1)

    with open(folder / "log.jsonl", "w") as file:
        def log(stats):
            if stats["steps"] // 2048 % 10 == 0:
                print(json.dumps(stats), file=file, flush=True)
                if stage == "copy":
                    print(f"steps {stats['steps']:,}  copy loss {stats['copy_loss']:.3f}  same top "
                          f"action {stats['same_top_action']:.0%}", flush=True)

        if stage == "copy":
            def save(net, iteration):
                torch.save(net.state_dict(), folder / "agent.pt")
                torch.save(net.state_dict(), snapshots / f"snapshot_{iteration:05d}.pt")
            teacher, options = load_teacher(teacher_path)
            copy_teacher(student, teacher, TeacherEnvs(options, seed=100 * seed), steps, device,
                         save=save, log=log)
        else:
            train(steps, device, envs=SelfPlayEnvs(seed=100 * seed), net=student,
                  save_path=str(folder / "agent.pt"), snapshot_dir=str(snapshots),
                  min_lr=LEARNING_RATE, anneal_clip=False, log=log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["copy", "improve", "scratch"])
    parser.add_argument("--start", help="weights to start from (needed for improve)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2_000_000)
    parser.add_argument("--root", default="experiments/teacher_student")
    args = parser.parse_args()
    if (args.stage == "improve") != bool(args.start):
        parser.error("--start is needed for improve, and only for improve")
    torch.manual_seed(args.seed)
    run(args.stage, args.seed, args.steps, args.start, root=args.root)
