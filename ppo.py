"""PPO from scratch, trained on CartPole.

compute_gae and ppo_loss are the core of PPO. They know nothing about the game
being played, so ppo_pong.py imports and reuses them unchanged.

    uv run ppo.py    # watch an untrained agent, train, then watch the trained one
"""
import torch
import torch.nn as nn
from torch.distributions import Categorical
import gymnasium as gym

class ActorCritic(nn.Module):
    """The CartPole agent: two small networks that both read the game state.

    The actor decides what to do. The critic predicts how much reward will follow,
    which PPO uses to judge whether the actor's choices were good. AtariActorCritic
    in ppo_pong.py is the image-based version of this class.
    """
    def __init__(self, obs_dim, n_actions):
        """Build the actor (one score per action) and the critic (one value per state)."""
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, n_actions)
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def act(self, obs):
        """Choose actions while playing.

        Samples from the policy so the agent explores. Also returns the log-probability
        of each action and the critic's value, which PPO needs later for learning.
        """
        logits = self.actor(obs)
        value = self.critic(obs).squeeze(-1)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), value

    def evaluate(self, obs, actions):
        """Re-score past actions with the current network while learning.

        Nothing is sampled. The new log-probabilities are compared with the ones saved
        during play, to measure how far the policy has moved. Entropy measures how
        random the policy still is.
        """
        logits = self.actor(obs)
        value = self.critic(obs).squeeze(-1)
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, entropy, value

def collect_rollout(envs, net, obs, n_steps):
    """Play n_steps in every CartPole game and record what happened.

    This is the data PPO learns from. It also returns the latest observation, so the
    next rollout carries on from where this one stopped.
    """
    n_envs = envs.num_envs
    all_obs = torch.zeros(n_steps, n_envs, 4)
    actions = torch.zeros(n_steps, n_envs, dtype=torch.long)
    log_probs = torch.zeros(n_steps, n_envs)
    values = torch.zeros(n_steps, n_envs)
    rewards = torch.zeros(n_steps, n_envs)
    dones = torch.zeros(n_steps, n_envs)

    for t in range(n_steps):
        with torch.no_grad():
            action, log_prob, value = net.act(obs)

            next_obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
            all_obs[t] = torch.as_tensor(obs)
            actions[t] = torch.as_tensor(action)
            log_probs[t] = torch.as_tensor(log_prob)
            values[t] = torch.as_tensor(value)
            rewards[t] = torch.as_tensor(reward)
            dones[t] = torch.as_tensor(terminated | truncated)
            obs = torch.as_tensor(next_obs)

    return all_obs, actions, log_probs, values, rewards, dones, obs

def compute_gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    """Score every action: did it go better or worse than the critic expected?

    Uses Generalized Advantage Estimation. It works backwards through the rollout,
    so a reward also credits the actions that led up to it. In Pong, this is how a
    point reaches the paddle hit that won it. `dones` stops rewards leaking from one
    game into the previous one.

    gamma sets how much future reward counts. lam sets how far ahead to rely on real
    rewards instead of the critic's guesses.

    Returns the advantages (used to train the actor) and the returns (the critic's
    training target). Used by both CartPole and Pong.
    """
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(last_value)
    next_value = last_value

    for t in reversed(range(len(rewards))):
        # 0 if the game ended at step t, which cuts off all future reward
        not_done = 1.0 - dones[t]
        # how much better this one step went than the critic predicted
        delta = rewards[t] + gamma * next_value * not_done - values[t]
        # add the later steps, with shrinking weight
        gae = delta + gamma * lam * not_done * gae
        advantages[t] = gae
        next_value = values[t]

    returns = advantages + values
    return advantages, returns

def ppo_loss(new_log_probs, old_log_probs, advantages, values, returns, entropy, clip=0.2, vf_coef=0.5, ent_coef=0.01):
    """Compute the PPO loss, the single number that training tries to reduce.

    It has three parts:
      - policy: make good actions more likely and bad ones less likely. Clipping
        removes the incentive to move far from the policy that collected the data.
      - value: make the critic's predictions more accurate.
      - entropy: a small bonus for staying random, so the agent keeps exploring.

    Used by both CartPole and Pong.
    """
    # new probability / old probability; 1 means unchanged
    ratio = torch.exp(new_log_probs - old_log_probs)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantages
    # negative because optimizers minimize, and we want this to go up
    policy_loss = -torch.min(unclipped, clipped).mean()
    value_loss = vf_coef * (returns - values).pow(2).mean()
    loss = policy_loss + value_loss - ent_coef * entropy.mean()
    return loss

def train(n_iterations=150, n_steps=128, n_epochs=4, batch_size=256, lr=1e-3):
    """Train an agent on CartPole and return it.

    Repeats the PPO cycle: collect a rollout, compute advantages, update the network
    for a few passes, then discard the data. The Pong version follows the same steps.
    """
    envs = gym.make_vec(
        "CartPole-v1", num_envs=8, vectorization_mode="sync",
        vector_kwargs={"autoreset_mode": gym.vector.AutoresetMode.SAME_STEP},
    )
    net = ActorCritic(obs_dim=4, n_actions=2)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    obs, _ = envs.reset(seed=0)
    obs = torch.as_tensor(obs)

    for iteration in range(n_iterations):
        # play
        all_obs, actions, log_probs, values, rewards, dones, obs = collect_rollout(envs, net, obs, n_steps)
        # judge the actions; last_value covers games still in progress
        with torch.no_grad():
            _, _, last_value = net.act(obs)
        advantages, returns = compute_gae(rewards, values, dones, last_value)
        # merge all games into one long batch
        all_obs = all_obs.reshape(-1, 4)
        actions = actions.reshape(-1)
        log_probs = log_probs.reshape(-1)
        values = values.reshape(-1)
        advantages = advantages.reshape(-1)
        returns = returns.reshape(-1)

        for epoch in range(n_epochs):
            for idx in torch.randperm(len(actions)).split(batch_size):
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
                )
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                optimizer.step()

            if iteration % 10 == 0:
                print(f"Iteration {iteration}, games finished: {int(dones.sum())}")

    return net

def test_agent(net, n_games=10, render_mode=None):
    """Play full games with a trained agent and print how long each one lasted.

    Always takes the most likely action instead of sampling. No learning happens.
    Use render_mode="human" to watch in a window.
    """
    env = gym.make("CartPole-v1", render_mode=render_mode)
    for game in range(n_games):
        obs, _ = env.reset(seed=1000 + game)
        steps, done = 0, False
        while not done:
            with torch.no_grad():
                action = net.actor(torch.as_tensor(obs)).argmax().item()
            obs, _, terminated, truncated, _ = env.step(action)
            steps += 1
            done = terminated or truncated
        print(f"game {game}: {steps} steps")
    env.close()


if __name__ == "__main__":
    print("Untrained:")
    test_agent(ActorCritic(obs_dim=4, n_actions=2), n_games=3, render_mode="human")

    net = train()
    torch.save(net.state_dict(), "cartpole.pt")

    print("Trained:")
    test_agent(net, n_games=3, render_mode="human")
