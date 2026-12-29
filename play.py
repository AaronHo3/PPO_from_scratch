"""Record a Stable-Baselines3 PPO agent playing Pong. Saves an MP4 in videos/.

    uv run play.py                 # downloaded, pretrained agent
    uv run play.py ppo_pong.zip    # an agent trained with train.py

Only load .zip files you trust: opening one can run code stored inside it.
"""
import sys
import ale_py
import gymnasium as gym
from huggingface_hub import hf_hub_download
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import VecFrameStack, VecTransposeImage, VecVideoRecorder

gym.register_envs(ale_py)


path = sys.argv[1] if len(sys.argv) > 1 else hf_hub_download(
    "sb3/ppo-PongNoFrameskip-v4", "ppo-PongNoFrameskip-v4.zip",
    revision="55ac4cb4184f0d529eeef49fcee3926b4a7aa4af")  # pinned, so the file can't change

env = make_atari_env("PongNoFrameskip-v4", n_envs=1, env_kwargs={"render_mode": "rgb_array"})
env = VecTransposeImage(VecFrameStack(env, n_stack=4))

# The checkpoint was saved with the old `gym` library, so replace those parts
model = PPO.load(path, device="cpu", custom_objects={
    "observation_space": env.observation_space,
    "action_space": env.action_space,
    "lr_schedule": lambda _: 0.0,
    "clip_range": lambda _: 0.0,
})

env = VecVideoRecorder(env, "videos", record_video_trigger=lambda s: s == 0, video_length=2000)
obs = env.reset()
for _ in range(2000):
    action, _ = model.predict(obs, deterministic=False)  # network picks a move
    obs, reward, done, info = env.step(action)           # game advances
env.close()
