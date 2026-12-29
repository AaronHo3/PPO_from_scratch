"""Two-player Pong, where a network can control either paddle.

ppo_pong.py trains against the game's built-in opponent, which only allows one
player.
"""
from pathlib import Path

import ale_py
import cv2
import numpy as np
from pettingzoo.atari import pong_v3

ROM_DIR = str(Path(ale_py.__file__).parent / "roms")
RIGHT, LEFT = "first_0", "second_0"  # PettingZoo's names for the two players
FRAME_SKIP = 4
MAX_START_DELAY = 30


class FrameStack:
    """Turn raw screens into what the network sees: the last 4 frames, 84x84, grayscale.

    This copies the preprocessing used in ppo_pong.py, so an agent trained there can
    also be tested here.
    """
    def __init__(self, screen):
        """Start a new stack by repeating the first screen 4 times."""
        self.frames = np.repeat(self._shrink(screen)[None], 4, axis=0)

    def add(self, screens):
        """Add one new frame, made from the last two raw screens to remove flicker."""
        newest = np.max(screens[-2:], axis=0)
        self.frames = np.concatenate([self.frames[1:], self._shrink(newest)[None]])

    @staticmethod
    def _shrink(screen):
        gray = cv2.cvtColor(screen, cv2.COLOR_RGB2GRAY)
        return cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)


class TwoPlayerPong:
    """One game of Pong with both paddles controlled by us.

    The left player sees a mirrored screen. Each player therefore sees itself on the
    right, so one network can play both sides.
    """
    def __init__(self, seed):
        """Create the game. The seed makes the random start delay repeatable."""
        self.game = pong_v3.parallel_env(auto_rom_install_path=ROM_DIR)
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def reset(self):
        """Start a new game after a short random delay, so games are not identical."""
        self.game.reset(seed=self.seed)
        for _ in range(self.rng.integers(1, MAX_START_DELAY + 1)):
            obs, *_ = self.game.step({RIGHT: 0, LEFT: 0})
        self.screen = obs[RIGHT]
        self.stack = FrameStack(self.screen)
        return self._views()

    def step(self, right_action, left_action):
        """Hold both actions for 4 frames.

        Returns both players' views, the right player's reward (the left player's is
        the opposite), and whether the game is over.
        """
        screens, reward = [], 0.0
        for _ in range(FRAME_SKIP):
            obs, rewards, *_ = self.game.step({RIGHT: int(right_action), LEFT: int(left_action)})
            screens.append(obs[RIGHT])
            reward += float(rewards[RIGHT])
            if not self.game.agents:
                break
        self.screen = screens[-1]
        self.stack.add(screens)
        return self._views(), reward, not self.game.agents

    def _views(self):
        """Return the right player's view and the mirrored left player's view."""
        return self.stack.frames, self.stack.frames[:, :, ::-1]
