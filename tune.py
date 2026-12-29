"""Random search: 10 random combinations per algorithm, original reward, one seed.

Score = mean evaluation return over the whole learning curve, so a combination
wins by learning fast AND staying good, not by one lucky final evaluation.
"""
import argparse
import csv
import json
import random
from itertools import product
from multiprocessing import Pool

import numpy as np

from train import RESULTS, train

N_COMBINATIONS = 10
TUNING_SEED = 100  # the final runs use other seeds

SEARCH_SPACE = {
    "dqn": dict(learning_rate=[1e-4, 3e-4, 1e-3, 3e-3],
                gamma=[0.98, 0.99, 0.995],
                net_arch=[[64, 64], [256, 256]],
                exploration_fraction=[0.1, 0.2, 0.4]),   # share of training with decaying epsilon
    "ppo": dict(learning_rate=[1e-4, 3e-4, 1e-3, 3e-3],
                gamma=[0.98, 0.99, 0.995],
                net_arch=[[64, 64], [256, 256]],
                ent_coef=[0.0, 0.01, 0.03]),             # entropy bonus, keeps the policy random
}


def sample(algo):
    space = SEARCH_SPACE[algo]
    grid = [dict(zip(space, values)) for values in product(*space.values())]
    return random.Random(0).sample(grid, N_COMBINATIONS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="Acrobot-v1")
    parser.add_argument("--jobs", type=int, default=4)
    env_id, jobs = (args := parser.parse_args()).env, args.jobs

    tasks = [(algo, params, "original", TUNING_SEED, env_id, f"tune_{env_id}_{algo}_{i}")
             for algo in SEARCH_SPACE for i, params in enumerate(sample(algo))]
    with Pool(jobs) as pool:
        runs = pool.starmap(train, tasks, chunksize=1)

    rows = [dict(algo=r["algo"], **{k: r["params"].get(k, "") for k in
                 ["learning_rate", "gamma", "net_arch", "exploration_fraction", "ent_coef"]},
                 score=round(float(np.mean(r["curve_returns"])), 1),
                 final_mean=round(r["final_mean"], 1), minutes=round(r["minutes"], 1)) for r in runs]
    rows.sort(key=lambda row: (row["algo"], -row["score"]))
    with open(RESULTS / f"tuning_{env_id}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)

    best = {algo: max((r for r in runs if r["algo"] == algo),
                      key=lambda r: np.mean(r["curve_returns"]))["params"] for algo in SEARCH_SPACE}
    with open(f"best_params_{env_id}.json", "w") as f:
        json.dump(best, f, indent=2)
    print(json.dumps(best, indent=2))
