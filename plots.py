"""Make the plots and the summary table from the JSON files in results/."""
import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from train import EVAL_EVERY, RESULTS

SOLVED = {"Acrobot-v1": -100, "MountainCar-v0": -110}  # reward thresholds from Gymnasium
COLORS = {"dqn": "#257de0", "ppo": "#f47230"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "axes.axisbelow": True})


def load(env_id):
    """{(algo, reward): [one result per seed]} for the final runs."""
    runs = {}
    for path in sorted(RESULTS.glob(f"{env_id}_*_seed*.json")):
        run = json.loads(path.read_text())
        runs.setdefault((run["algo"], run["reward"]), []).append(run)
    return runs


def steps_to_solve(run, threshold):
    """First evaluation at or above the threshold (None if it never happens)."""
    return next((s for s, r in zip(run["curve_steps"], run["curve_returns"]) if r >= threshold), None)


def plot_learning_curves(runs, env_id):
    rewards = sorted({reward for _, reward in runs}, key=lambda r: r != "original")
    fig, axes = plt.subplots(1, len(rewards), figsize=(6 * len(rewards), 4.5), sharey=True, squeeze=False)
    for ax, reward in zip(axes[0], rewards):
        for algo in COLORS:
            seeds = runs[algo, reward]
            curves = np.array([r["curve_returns"] for r in seeds])
            x = EVAL_EVERY * np.arange(1, curves.shape[1] + 1) / 1000
            ax.fill_between(x, curves.min(0), curves.max(0), color=COLORS[algo], alpha=0.15, lw=0)
            ax.plot(x, curves.mean(0), color=COLORS[algo], lw=2, label=algo.upper())
        ax.axhline(SOLVED[env_id], color=MUTED, lw=1, ls="--")
        ax.text(x[-1], SOLVED[env_id] - 8, f"solved ({SOLVED[env_id]})", ha="right", va="top",
                color=MUTED, fontsize=10)
        ax.set_title(f"Trained on the {reward} reward")
        ax.set_xlabel("Environment steps (thousands)")
        ax.grid(axis="y", color=GRID)
    axes[0][0].set_ylabel("Mean return, original reward")
    axes[0][0].legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0.12))
    fig.suptitle(f"{env_id}: mean of {len(seeds)} seeds, band = lowest and highest seed",
                 x=0.01, ha="left", fontsize=11, color=MUTED)
    fig.tight_layout()
    fig.savefig(RESULTS / f"learning_curves_{env_id}.png", dpi=160)


def plot_final(runs, env_id):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    keys = sorted(runs, key=lambda k: (k[1] != "original", k[0]), reverse=True)
    for y, (algo, reward) in enumerate(keys):
        means = [r["final_mean"] for r in runs[algo, reward]]
        ax.scatter(means, [y] * len(means), s=80, color=COLORS[algo], edgecolor="white", lw=1.5, zorder=3)
        ax.plot([np.mean(means)] * 2, [y - 0.25, y + 0.25], color=INK, lw=2)
        ax.text(np.mean(means), y + 0.3, f"{np.mean(means):.1f}", ha="center", va="bottom", fontsize=11)
    ax.axvline(SOLVED[env_id], color=MUTED, lw=1, ls="--")
    ax.text(SOLVED[env_id], len(keys) - 0.35, " solved", color=MUTED, fontsize=10)
    ax.set_yticks(range(len(keys)), [f"{a.upper()}, {r} reward" for a, r in keys])
    ax.set_ylim(-0.5, len(keys) - 0.1)
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel("Mean return over 100 episodes, original reward (right is better)")
    ax.set_title("Final agents: one dot per seed, line = mean", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS / f"final_{env_id}.png", dpi=160)


def write_summary(runs, env_id):
    rows = []
    for (algo, reward), seeds in sorted(runs.items(), key=lambda kv: (kv[0][1] != "original", kv[0][0])):
        means = [r["final_mean"] for r in seeds]
        rows.append(dict(
            algo=algo, training_reward=reward,
            final_mean=round(float(np.mean(means)), 1),
            std_between_seeds=round(float(np.std(means, ddof=1)), 1),
            seed_means=" ".join(f"{m:.1f}" for m in means),
            failed_episodes=sum(ret <= -500 if env_id == "Acrobot-v1" else ret <= -200
                                for r in seeds for ret in r["final_returns"]),
            steps_to_solve=" ".join(str(steps_to_solve(r, SOLVED[env_id])) for r in seeds),
            minutes_per_run=round(float(np.mean([r["minutes"] for r in seeds])), 1)))
    with open(RESULTS / f"summary_{env_id}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="Acrobot-v1")
    env_id = parser.parse_args().env
    runs = load(env_id)
    plot_learning_curves(runs, env_id)
    plot_final(runs, env_id)
    write_summary(runs, env_id)
