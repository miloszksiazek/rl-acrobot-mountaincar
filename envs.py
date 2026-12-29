"""Environments and reward functions."""
import warnings

import gymnasium as gym
import numpy as np

# Acrobot triggers a harmless NumPy deprecation warning inside Gymnasium.
warnings.filterwarnings("ignore", category=FutureWarning, module="gymnasium")


class HeightReward(gym.Wrapper):
    """Acrobot reward that also pays for how high the tip of the second link is.

    Original reward: -1 per step, 0 on the step that reaches the goal.
    Height reward:   -1 + 0.5 * h per step, where h is the tip height scaled to [0, 1].

    Every non-final step still costs at least 0.5, so swinging high for longer
    never pays more than finishing one step earlier.
    """

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if not terminated:
            theta1, theta2 = self.unwrapped.state[:2]
            tip = -np.cos(theta1) - np.cos(theta1 + theta2)  # from -2 (hanging) to 2 (upright)
            reward += 0.5 * (tip + 2) / 4
        return obs, reward, terminated, truncated, info


# (environment id, reward name) -> wrapper. MountainCar-v0 can be added here later.
REWARD_WRAPPERS = {("Acrobot-v1", "height"): HeightReward}


def make_env(env_id="Acrobot-v1", reward="original", render_mode=None):
    env = gym.make(env_id, render_mode=render_mode)
    if reward != "original":
        env = REWARD_WRAPPERS[env_id, reward](env)
    return env
