"""Train a PPO agent to play Pong.

    uv run train.py                  # full run, 10M steps
    uv run train.py --steps 10000    # quick check that everything works
"""
import argparse

import ale_py
import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack

gym.register_envs(ale_py)


def main():
    """Train Pong with Stable-Baselines3's PPO.

    This is the library version of ppo_pong.py, using the same main settings, so it
    is useful as a baseline to compare the from-scratch agent against.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10_000_000)
    parser.add_argument("--out", default="ppo_pong.zip")
    args = parser.parse_args()

    env = make_atari_env("PongNoFrameskip-v4", n_envs=8, seed=0, vec_env_cls=SubprocVecEnv)
    env = VecFrameStack(env, n_stack=4)

    model = PPO(
        "CnnPolicy",
        env,
        n_steps=128,
        batch_size=256,
        n_epochs=4,
        learning_rate=lambda remaining: remaining * 2.5e-4,
        clip_range=lambda remaining: remaining * 0.1,
        ent_coef=0.01,
        vf_coef=0.5,
        device="mps" if torch.backends.mps.is_available() else "cpu",
        verbose=1,
    )
    model.learn(total_timesteps=args.steps)
    model.save(args.out)
    env.close()


if __name__ == "__main__":  # required: SubprocVecEnv re-imports this file on macOS
    main()
