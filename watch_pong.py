"""Record the Pong agent saved by ppo_pong.py. Saves an MP4 in videos/."""
import torch
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack, VecTransposeImage, VecVideoRecorder

from ppo_pong import AtariActorCritic

# same preprocessing as training, or the agent would play badly
env = make_atari_env("PongNoFrameskip-v4", n_envs=1, env_kwargs={"render_mode": "rgb_array"})
env = VecTransposeImage(VecFrameStack(env, n_stack=4))
env = VecVideoRecorder(env, "videos", record_video_trigger=lambda step: step == 0,
                       video_length=2000, name_prefix="my-pong")

# rebuild the network, then load the trained weights into it
net = AtariActorCritic(n_actions=env.action_space.n)
net.load_state_dict(torch.load("pong.pt", map_location="cpu"))

obs = torch.as_tensor(env.reset())

for _ in range(2000):
    with torch.no_grad():
        action, _, _ = net.act(obs)
    next_obs, reward, done, infos = env.step(action.cpu().numpy())
    obs = torch.as_tensor(next_obs)
    if "episode" in infos[0]:
        print("final score:", infos[0]["episode"]["r"])

env.close()
