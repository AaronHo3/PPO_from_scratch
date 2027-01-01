"""PPO from scratch, trained on Atari Pong.

Each training iteration: play 8 games at once (collect_rollout), work out which
actions went better than expected (compute_gae), then improve the network
(ppo_loss) and repeat.

    uv run ppo_pong.py          # full run, 10M steps; overwrites pong.pt
    uv run ppo_pong.py 60000    # quick check; also overwrites pong.pt
"""
import sys
import time
from collections import deque
from ppo import compute_gae, ppo_loss
import torch
import torch.nn as nn
from torch.distributions import Categorical
import ale_py
import gymnasium as gym
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecTransposeImage

gym.register_envs(ale_py)

def layer_init(layer, std=2**0.5):
    """Set a layer's starting weights (orthogonal) and zero its biases.

    std controls the size of the weights. A tiny value on the actor makes all six
    Pong actions about equally likely at first, so the agent starts by exploring.
    """
    nn.init.orthogonal_(layer.weight, std)
    nn.init.zeros_(layer.bias)
    return layer

class AtariActorCritic(nn.Module):
    """The Pong agent: one network that sees the screen, then splits in two.

    The shared body turns 4 stacked frames into 512 features. From those, the actor
    scores each of the 6 actions and the critic predicts the reward to come. Stacking
    frames lets the network see which way the ball is moving.
    """
    def __init__(self, n_actions):
        """Build the shared convolutional body, the actor and the critic."""
        super().__init__()
        self.body = nn.Sequential(
            layer_init(nn.Conv2d(4, 32, kernel_size=8, stride=4)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, kernel_size=4, stride=2)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, kernel_size=3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
            # 3136 = 64 channels x 7 x 7, the size left after the conv layers
            layer_init(nn.Linear(3136, 512)),
            nn.ReLU()
        )
        self.actor = layer_init(nn.Linear(512, n_actions), std=0.01)
        self.critic = layer_init(nn.Linear(512, 1), std=1.0)

    def forward(self, obs):
        """Turn screens into an action distribution and a value for each one.

        Both act and evaluate go through here, so playing and learning always use the
        same calculation.
        """
        # pixels are 0-255; networks learn better from small numbers
        obs = obs.float() / 255.0
        x = self.body(obs)
        logits = self.actor(x)
        value = self.critic(x).squeeze(-1)
        return Categorical(logits=logits), value

    def act(self, obs):
        """Choose actions while playing Pong.

        Samples from the policy so the agent explores. The log-probability and value are
        saved in the rollout for the learning step.
        """
        dist, value = self(obs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value

    def evaluate(self, obs, actions):
        """Re-score actions from the rollout with the current network.

        ppo_loss compares these log-probabilities with the ones saved during play, to
        limit how far each update can move the policy.
        """
        dist, value = self(obs)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_prob, entropy, value

def make_envs(n_envs=8, seed=0):
    """Start several Pong games in parallel, with the standard Atari preprocessing.

    Each game is shrunk to 84x84 grayscale, holds every action for 4 frames, and runs
    in its own process. Playing several games gives PPO faster and more varied data.
    The opponent is the game's built-in player.
    """
    envs = make_atari_env("PongNoFrameskip-v4", n_envs=n_envs, seed=seed,
                          vec_env_cls=SubprocVecEnv)
    return VecTransposeImage(VecFrameStack(envs, n_stack=4))

def collect_rollout(envs, net, obs, n_steps, device):
    """Play n_steps in every Pong game and record what happened.

    This is the data for one training iteration. It is the Pong version of
    collect_rollout in ppo.py: observations are images, tensors live on the GPU, and
    the final scores of finished games are returned to track progress.
    """
    n_envs = envs.num_envs
    all_obs = torch.zeros(n_steps, *obs.shape, dtype=obs.dtype, device=device)
    actions = torch.zeros(n_steps, n_envs, dtype=torch.long, device=device)
    log_probs = torch.zeros(n_steps, n_envs, device=device)
    values = torch.zeros(n_steps, n_envs, device=device)
    rewards = torch.zeros(n_steps, n_envs, device=device)
    dones = torch.zeros(n_steps, n_envs, device=device)
    scores = []  # final scores of games that finish

    for t in range(n_steps):
        with torch.no_grad():
            action, log_prob, value = net.act(obs)
        next_obs, reward, done, infos = envs.step(action.cpu().numpy())
        all_obs[t] = obs
        actions[t] = action
        log_probs[t] = log_prob
        values[t] = value
        dones[t] = torch.as_tensor(done, device=device)
        rewards[t] = torch.as_tensor(reward, dtype=torch.float32, device=device)
        obs = torch.as_tensor(next_obs, device=device)
        scores += [info["episode"]["r"] for info in infos if "episode" in info]

    return all_obs, actions, log_probs, values, rewards, dones, obs, scores

STAT_NAMES = ["approx_kl", "clip_fraction", "entropy", "actor_loss", "critic_loss", "grad_norm"]


@torch.no_grad()
def update_stats(new_log_probs, old_log_probs, advantages, values, returns, entropy, clip, grad_norm):
    """Measure one PPO update, in the order of STAT_NAMES.

    approx_kl is how far the policy has moved from the one that played. clip_fraction is
    how often that move was large enough for PPO to clip it.
    """
    log_ratio = new_log_probs - old_log_probs
    ratio = log_ratio.exp()
    actor_loss = -torch.min(ratio * advantages, ratio.clamp(1 - clip, 1 + clip) * advantages)
    return torch.stack([
        (ratio - 1 - log_ratio).mean(), ((ratio - 1).abs() > clip).float().mean(), entropy.mean(),
        actor_loss.mean(), (returns - values).pow(2).mean(), grad_norm])


def train(total_steps, device, n_steps=128, n_epochs=4, batch_size=256, lr=2.5e-4, clip=0.1,
          envs=None, save_path="pong.pt", snapshot_dir=None, net=None, min_lr=0.0,
          anneal_clip=True, log=None):
    """Train the Pong agent, saving it to save_path along the way.

    envs is the set of games to play. By default that is Pong against the built-in
    opponent; selfplay.py passes in two-player games instead. If snapshot_dir is given,
    a separate copy is kept at every save, so older versions can be compared later.
    net is the network to train, by default an AtariActorCritic that sees pixels.
    The learning rate never drops below min_lr, and anneal_clip=False keeps the clip
    range fixed. If log is given, it is called after every iteration with a dict of
    training health numbers (see update_stats).

    This connects all the pieces: collect a rollout, compute advantages, then update
    the network with ppo_loss. The learning rate and clip range shrink towards 0, so
    updates get smaller and steadier. The printed score is the average of the last 20
    games, from -21 (lost every point) to +21 (won every point).
    """
    envs = envs or make_envs()
    net = (net or AtariActorCritic(n_actions=envs.action_space.n)).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, eps=1e-5)
    obs = torch.as_tensor(envs.reset(), device=device)

    steps_per_iteration = n_steps * envs.num_envs
    n_iterations = total_steps // steps_per_iteration
    recent_scores = deque(maxlen=20)  # keeps only the last 20 games
    start = time.time()

    for iteration in range(n_iterations):
        remaining = 1 - iteration / n_iterations  # goes from 1 down to 0
        optimizer.param_groups[0]["lr"] = max(lr * remaining, min_lr)
        clip_now = clip * remaining if anneal_clip else clip
        stats = []

        # play
        all_obs, actions, log_probs, values, rewards, dones, obs, scores = collect_rollout(
            envs, net, obs, n_steps, device)
        recent_scores.extend(scores)
        # judge the actions; last_value covers games still in progress
        with torch.no_grad():
            _, _, last_value = net.act(obs)
        advantages, returns = compute_gae(rewards, values, dones, last_value)
        # merge all games into one long batch
        all_obs = all_obs.reshape(-1, *all_obs.shape[2:])
        actions = actions.reshape(-1)
        log_probs = log_probs.reshape(-1)
        values = values.reshape(-1)
        advantages = advantages.reshape(-1)
        returns = returns.reshape(-1)

        for epoch in range(n_epochs):
            for idx in torch.randperm(len(actions), device=device).split(batch_size):
                # keep the size of the updates steady
                adv = advantages[idx]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                new_log_probs, entropy, new_values = net.evaluate(all_obs[idx], actions[idx])
                loss = ppo_loss(
                    new_log_probs=new_log_probs,
                    old_log_probs=log_probs[idx],
                    advantages=adv,
                    values=new_values,
                    returns=returns[idx],
                    entropy=entropy,
                    clip=clip_now,
                )
                optimizer.zero_grad()
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                optimizer.step()
                if log:
                    stats.append(update_stats(new_log_probs, log_probs[idx], adv, new_values,
                                              returns[idx], entropy, clip_now, grad_norm))

        if log:
            averages = torch.stack(stats).mean(0).tolist()
            explained = 1 - (returns - values).var() / (returns.var() + 1e-8)
            log(dict(zip(STAT_NAMES, averages)) | {
                "steps": (iteration + 1) * steps_per_iteration, "seconds": time.time() - start,
                "explained_variance": explained.item(), "clip_range": clip_now,
                "learning_rate": optimizer.param_groups[0]["lr"]})

        if iteration % 10 == 0 and recent_scores:
            steps = (iteration + 1) * steps_per_iteration
            score = sum(recent_scores) / len(recent_scores)
            print(f"steps {steps:,}  score {score:.1f}  speed {steps / (time.time() - start):.0f}/s")
        if iteration % 500 == 0 or iteration == n_iterations - 1:
            torch.save(net.state_dict(), save_path)
            if snapshot_dir:
                torch.save(net.state_dict(), f"{snapshot_dir}/snapshot_{iteration:05d}.pt")

    envs.close()
    return net


if __name__ == "__main__":
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    total_steps = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000_000
    train(total_steps, device)
