"""Train variations of the privileged agent, changing one thing at a time.

    uv run privileged_experiment.py fixed --seed 0 --steps 2000000

Every run gets its own folder, experiments/<name>/seed_<seed>/, with its settings,
weights, snapshots and training log. Existing checkpoints are never overwritten.
"""
import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from pettingzoo.atari import pong_v3
from torch import nn
from torch.distributions import Categorical

from ppo_pong import layer_init, train
from two_player_pong import FRAME_SKIP, LEFT, MAX_START_DELAY, RIGHT, ROM_DIR

RAM = [49, 54, 51, 50]                   # ball x, ball y, right paddle, left paddle
CENTER_X = 128                           # where the ball is said to be while hidden
PADDLE_X = 187                           # ball x when it reaches the paddle
BALL_TOP, BALL_BOTTOM = 45, 207
CENTERED_GAP = 6                         # ball y - paddle y when they are lined up
CENTER_Y = 126                           # middle of the court
EXTRAS = ("own_gap", "opponent_gap", "distance", "relative_velocity",
          "approaching", "visible", "to_top", "to_bottom")


@dataclass(frozen=True)
class Options:
    """What can differ between experiments. The defaults are the version 1 agent."""
    fix_velocity: bool = False           # ignore movement from before a bounce
    fair_penalties: bool = False         # give serve penalties to the right player
    relative: bool = False               # add all 8 inputs in EXTRAS
    extras: tuple[str, ...] = ()         # or add only these
    gap_scale: float = 32                # pixels per 1.0 in the two gap inputs
    zoom: bool = False                   # scale up the original heights by the same amount
    hidden: tuple[int, ...] = (64, 64)
    activation: str = "tanh"
    orthogonal: bool = False             # starting weights like the visual agent's
    anneal: bool = True                  # shrink the learning rate and clip range to 0


FIXED = Options(fix_velocity=True, fair_penalties=True)
EXPERIMENTS = {
    "version1": Options(),
    "fixed": FIXED,
    # each of these is `fixed` plus one change
    "relative": replace(FIXED, relative=True),
    "bigger": replace(FIXED, hidden=(256, 256)),
    "orthogonal": replace(FIXED, orthogonal=True),
    "no_anneal": replace(FIXED, anneal=False),
    # which of the 8 extra inputs matter? each alone, then all except the own-paddle gap
    "only_own_gap": replace(FIXED, extras=("own_gap",)),
    "only_opponent_gap": replace(FIXED, extras=("opponent_gap",)),
    "only_distance": replace(FIXED, extras=("distance",)),
    "only_rel_velocity": replace(FIXED, extras=("relative_velocity",)),
    "only_flags": replace(FIXED, extras=("approaching", "visible")),
    "only_walls": replace(FIXED, extras=("to_top", "to_bottom")),
    "all_but_own_gap": replace(FIXED, extras=EXTRAS[1:]),
    # why does the gap help: the subtraction, the larger scale, or both?
    "gap_tiny": replace(FIXED, extras=("own_gap",), gap_scale=256),
    "zoomed": replace(FIXED, zoom=True),
    # the two best changes from the first screening, together
    "relative_no_anneal": replace(FIXED, relative=True, anneal=False),
    # the simplest version of that: only the input that mattered
    "own_gap_no_anneal": replace(FIXED, extras=("own_gap",), anneal=False),
}


def velocities(frames, fix):
    """Movement over the last 4 frames. With fix, only since the ball last turned."""
    now, old = frames[-1], frames[0]
    velocity = now - old
    if now[1] == 0 or old[1] == 0:       # the ball is hidden now, or was
        velocity[:2] = 0
    elif fix and len(frames) > 1:
        for axis in (0, 1):
            steps = np.diff(frames[:, axis])
            moving = steps[steps != 0]
            if len(moving) and (np.sign(moving) != np.sign(moving[-1])).any():
                last_turn = np.nonzero(np.sign(steps) == -np.sign(moving[-1]))[0][-1]
                velocity[axis] = steps[last_turn + 1:].mean() * FRAME_SKIP
    return velocity


def extra_names(options):
    return EXTRAS if options.relative else tuple(options.extras)


def observe(frames, options):
    """Turn the last 5 RAM readings into what each player sees: (right view, left view)."""
    frames = np.asarray(frames, dtype=np.float32)
    x, y, right_y, left_y = frames[-1]
    vx, vy, right_vy, left_vy = velocities(frames, options.fix_velocity)
    visible = y > 0
    if not visible:
        x = CENTER_X

    views = []
    for own_x, own_vx, own_y, own_vy, other_y, other_vy in (
            (x, vx, right_y, right_vy, left_y, left_vy),
            (256 - x, -vx, left_y, left_vy, right_y, right_vy)):
        view = [own_x / 256, y / 256, own_vx / 16, vy / 16,
                own_y / 256, own_vy / 16, other_y / 256, other_vy / 16]
        if options.zoom:
            for i in (1, 4, 6):          # ball, own paddle and other paddle height
                view[i] = (view[i] * 256 - CENTER_Y) / 32 if visible or i != 1 else 0.0
        extras = extra_names(options)
        if extras:
            limit = 64 / options.gap_scale
            values = {
                "own_gap": np.clip((y - own_y - CENTERED_GAP) / options.gap_scale, -limit, limit),
                "opponent_gap": np.clip((y - other_y - CENTERED_GAP) / options.gap_scale, -limit, limit),
                "distance": (PADDLE_X - own_x) / 128,
                "relative_velocity": (vy - own_vy) / 16,
                "approaching": float(own_vx > 0),
                "visible": 1.0,
                "to_top": (y - BALL_TOP) / (BALL_BOTTOM - BALL_TOP),
                "to_bottom": (BALL_BOTTOM - y) / (BALL_BOTTOM - BALL_TOP),
            }
            view += [values[name] if visible else 0.0 for name in extras]
        views.append(np.array(view, dtype=np.float32))
    return views


class PrivilegedActorCritic(nn.Module):
    """Separate actor and critic networks of any size. Works with train() in ppo_pong.py."""
    def __init__(self, obs_dim, n_actions, hidden=(64, 64), activation="tanh", orthogonal=False):
        super().__init__()
        self.actor = self._build(obs_dim, n_actions, hidden, activation, orthogonal, 0.01)
        self.critic = self._build(obs_dim, 1, hidden, activation, orthogonal, 1.0)

    @staticmethod
    def _build(n_in, n_out, hidden, activation, orthogonal, final_std):
        layers = []
        for size in hidden:
            layer = nn.Linear(n_in, size)
            layers += [layer_init(layer) if orthogonal else layer,
                       nn.Tanh() if activation == "tanh" else nn.ReLU()]
            n_in = size
        final = nn.Linear(n_in, n_out)
        return nn.Sequential(*layers, layer_init(final, final_std) if orthogonal else final)

    def act(self, obs):
        """Sample actions for playing. Returns actions, log-probabilities and values."""
        dist = Categorical(logits=self.actor(obs))
        action = dist.sample()
        return action, dist.log_prob(action), self.critic(obs).squeeze(-1)

    def evaluate(self, obs, actions):
        """Re-score past actions. Returns log-probabilities, entropy and values."""
        dist = Categorical(logits=self.actor(obs))
        return dist.log_prob(actions), dist.entropy(), self.critic(obs).squeeze(-1)


def build_net(options):
    return PrivilegedActorCritic(8 + len(extra_names(options)), 6, tuple(options.hidden),
                                 options.activation, options.orthogonal)


class RamPong:
    """Two-player Pong that reads only memory, skipping all image work."""
    def __init__(self, seed, options):
        self.game = pong_v3.parallel_env(auto_rom_install_path=ROM_DIR, obs_type="ram")
        self.seed, self.options = seed, options
        self.rng = np.random.default_rng(seed)

    def reset(self):
        """Start a new game after a short random delay, as TwoPlayerPong does."""
        self.game.reset(seed=self.seed)
        for _ in range(self.rng.integers(1, MAX_START_DELAY + 1)):
            obs, *_ = self.game.step({RIGHT: 0, LEFT: 0})
        self.frames = [obs[RIGHT][RAM]]
        return observe(self.frames, self.options)

    def step(self, right_action, left_action):
        """Hold both actions for 4 frames. Returns views, (right, left) rewards and done."""
        self.frames = self.frames[-1:]
        rewards = np.zeros(2)
        for _ in range(FRAME_SKIP):
            obs, reward, *_ = self.game.step({RIGHT: int(right_action), LEFT: int(left_action)})
            self.frames.append(obs[RIGHT][RAM])
            rewards += reward[RIGHT], reward[LEFT]
            if not self.game.agents:
                break
        if not self.options.fair_penalties:
            rewards[1] = -rewards[0]     # version 1 assumed every point is zero-sum
        return observe(self.frames, self.options), rewards, not self.game.agents


class PrivilegedEnvs:
    """Several RamPong games, presented to train() as one list of players."""
    def __init__(self, options, n_games=8, seed=0):
        self.games = [RamPong(seed + i, options) for i in range(n_games)]
        self.num_envs = 2 * n_games
        self.action_space = gym.spaces.Discrete(6)
        self.scores = np.zeros((n_games, 2))

    def reset(self):
        return np.stack([view for game in self.games for view in game.reset()])

    def step(self, actions):
        all_views, all_rewards, dones, infos = [], [], [], []
        for i, game in enumerate(self.games):
            views, rewards, done = game.step(actions[2 * i], actions[2 * i + 1])
            self.scores[i] += rewards
            for side in (0, 1):
                infos.append({"episode": {"r": self.scores[i, side]}} if done else {})
            if done:
                self.scores[i] = 0
                views = game.reset()
            all_views += views
            all_rewards += list(rewards)
            dones += [done, done]
        return np.stack(all_views), np.array(all_rewards), np.array(dones), infos

    def close(self):
        pass


def run(name, seed, steps, root="experiments"):
    """Train one experiment with one seed and save everything about it."""
    options = EXPERIMENTS[name]
    folder = Path(root) / name / f"seed_{seed}"
    folder.mkdir(parents=True)           # fails if it exists, so nothing is overwritten
    (folder / "config.json").write_text(json.dumps(
        {"experiment": name, "seed": seed, "steps": steps, "options": asdict(options)}, indent=2))

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    # game seeds must not overlap between training seeds
    envs = PrivilegedEnvs(options, seed=100 * seed)
    with open(folder / "log.jsonl", "w") as file:
        def log(stats):
            if stats["steps"] // envs.num_envs // 128 % 10 == 0:
                print(json.dumps(stats), file=file, flush=True)
        train(steps, "cpu", envs=envs, net=build_net(options), save_path=str(folder / "agent.pt"),
              snapshot_dir=str(folder), anneal_clip=options.anneal,
              min_lr=0.0 if options.anneal else 2.5e-4, log=log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=EXPERIMENTS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=2_000_000)
    parser.add_argument("--root", default="experiments")
    args = parser.parse_args()
    run(args.name, args.seed, args.steps, args.root)
