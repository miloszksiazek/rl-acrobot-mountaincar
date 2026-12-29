"""Train one DQN or PPO agent and evaluate it on the ORIGINAL reward.

Example: python train.py --algo dqn --reward height --seed 1
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy

from envs import make_env

STEPS = 150_000        # environment steps per training run, the same for both algorithms
EVAL_EVERY = 10_000    # evaluate after this many environment steps
RESULTS = Path("results")

# Settings that are not tuned.
FIXED = {
    "dqn": dict(batch_size=128, buffer_size=50_000, learning_starts=1_000, train_freq=4,
                gradient_steps=2, target_update_interval=250, exploration_final_eps=0.05),
    "ppo": dict(n_steps=256, batch_size=256, n_epochs=10, gae_lambda=0.95, clip_range=0.2),
}
N_ENVS = {"dqn": 1, "ppo": 8}


def evaluate(model, env_id, episodes, seed):
    """Episode returns on the original reward, without exploration."""
    env = make_vec_env(make_env, seed=seed, env_kwargs=dict(env_id=env_id))
    returns, _ = evaluate_policy(model, env, episodes, deterministic=True,
                                 return_episode_rewards=True)
    env.close()
    return returns


class LearningCurve(BaseCallback):
    """Every EVAL_EVERY steps, store the mean return of 20 evaluation episodes."""

    def __init__(self, env_id):
        super().__init__()
        self.env_id, self.steps, self.returns = env_id, [], []

    def _on_step(self):
        if self.num_timesteps >= EVAL_EVERY * (len(self.steps) + 1):
            self.steps.append(self.num_timesteps)
            self.returns.append(float(np.mean(evaluate(self.model, self.env_id, 20, seed=10_000))))
        return True


def train(algo, params, reward="original", seed=1, env_id="Acrobot-v1", name=None):
    """Train one agent; save the model and a JSON file with its results."""
    name = name or f"{env_id}_{algo}_{reward}_seed{seed}"
    out = RESULTS / f"{name}.json"
    if out.exists():  # finished runs are skipped, so an interrupted script can be restarted
        return json.loads(out.read_text())

    torch.set_num_threads(1)
    params = dict(params)
    net_arch = params.pop("net_arch")
    env = make_vec_env(make_env, n_envs=N_ENVS[algo], seed=seed,
                       env_kwargs=dict(env_id=env_id, reward=reward))
    model = {"dqn": DQN, "ppo": PPO}[algo](
        "MlpPolicy", env, seed=seed, device="cpu", policy_kwargs=dict(net_arch=net_arch),
        **FIXED[algo], **params)

    curve = LearningCurve(env_id)
    start = time.time()
    model.learn(STEPS, callback=curve)
    minutes = (time.time() - start) / 60

    final = evaluate(model, env_id, 100, seed=20_000)
    result = dict(algo=algo, env_id=env_id, reward=reward, seed=seed,
                  params=dict(params, net_arch=net_arch), minutes=minutes,
                  curve_steps=curve.steps, curve_returns=curve.returns,
                  final_returns=[float(r) for r in final],
                  final_mean=float(np.mean(final)), final_std=float(np.std(final)))
    RESULTS.mkdir(exist_ok=True)
    model.save(RESULTS / name)
    out.write_text(json.dumps(result, indent=1))
    print(f"{name}: {result['final_mean']:.1f} +/- {result['final_std']:.1f} ({minutes:.1f} min)",
          flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["dqn", "ppo"], required=True)
    parser.add_argument("--reward", default="original")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--env", default="Acrobot-v1")
    args = parser.parse_args()
    best = json.loads(Path(f"best_params_{args.env}.json").read_text())
    train(args.algo, best[args.algo], args.reward, args.seed, args.env)
