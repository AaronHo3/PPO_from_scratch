"""Watch the CartPole agent saved by ppo.py, without retraining it."""
import torch
from ppo import ActorCritic, test_agent

net = ActorCritic(obs_dim=4, n_actions=2)
net.load_state_dict(torch.load("cartpole.pt"))
test_agent(net, n_games=3, render_mode="human")
