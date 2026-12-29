"""Final comparison: 2 algorithms x 2 rewards x 3 seeds, using the tuned hyperparameters."""
import argparse
import json
from multiprocessing import Pool

from train import train

SEEDS = [1, 2, 3]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="Acrobot-v1")
    parser.add_argument("--rewards", nargs="+", default=["original", "height"])
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    with open(f"best_params_{args.env}.json") as f:
        best = json.load(f)
    tasks = [(algo, best[algo], reward, seed, args.env)
             for algo in best for reward in args.rewards for seed in SEEDS]
    with Pool(args.jobs) as pool:
        pool.starmap(train, tasks, chunksize=1)
