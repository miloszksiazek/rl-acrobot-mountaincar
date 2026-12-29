"""Record one episode of a trained agent. Example: python video.py --algo dqn --reward original --seed 1"""
import argparse

import imageio
from stable_baselines3 import DQN, PPO

from envs import make_env
from train import RESULTS

parser = argparse.ArgumentParser()
parser.add_argument("--algo", choices=["dqn", "ppo"], required=True)
parser.add_argument("--reward", default="original", help="reward the agent was trained on")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--env", default="Acrobot-v1")
args = parser.parse_args()

name = f"{args.env}_{args.algo}_{args.reward}_seed{args.seed}"
model = {"dqn": DQN, "ppo": PPO}[args.algo].load(RESULTS / name, device="cpu")
env = make_env(args.env, render_mode="rgb_array")
obs, _ = env.reset(seed=0)
frames, total, done = [env.render()], 0, False
while not done:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, _ = env.step(int(action))
    total += reward
    done = terminated or truncated
    frames.append(env.render())
env.close()
imageio.mimsave(RESULTS / f"{name}.mp4", frames, fps=env.metadata["render_fps"], macro_block_size=4)
print(f"{name}.mp4: return {total:.0f}, {len(frames)} frames")
