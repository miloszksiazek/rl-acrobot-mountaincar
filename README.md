# DQN vs PPO on Acrobot (and MountainCar)

We compare a value-based algorithm (DQN) with an actor-critic one (PPO) from
[Stable-Baselines3](https://stable-baselines3.readthedocs.io/).
Agents may be trained on different reward functions, but they are always compared on the
**original** reward of the environment.

Status: Acrobot-v1 training is in progress; MountainCar-v0 is next.

## Setup (VS Code)

1. Install Python 3.11 or newer, Git, and the Python extension for VS Code.
2. In VS Code: `Ctrl+Shift+P` > "Git: Clone" > paste the address of this repository > open the folder.
3. Open a terminal in VS Code (Terminal > New Terminal) and run:

```
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS / Linux
pip install -r requirements.txt
```

## Files

| File | What it does |
|---|---|
| `envs.py` | Creates the environment and defines the modified reward |
| `train.py` | Trains and evaluates one agent |
| `tune.py` | Random search over hyperparameters, writes `best_params_<env>.json` |
| `final.py` | Final runs: 2 algorithms x 2 rewards x 3 seeds |
| `plots.py` | Plots and summary table from the files in `results/` |
| `video.py` | Records one episode of a trained agent |

## Run

```
python tune.py       # hyperparameter search
python final.py      # final training runs
python plots.py      # plots and summary table
python train.py --algo dqn --reward height --seed 1    # one agent (needs best_params_<env>.json)
python video.py --algo dqn --reward original --seed 1  # video of a trained agent
```

Runs that already have a file in `results/` are skipped. Delete that file to train again.

## Rewards on Acrobot-v1

| Name | Reward per step |
|---|---|
| `original` | -1, and 0 on the step that reaches the goal |
| `height` | -1 + 0.5 * h, and 0 on the step that reaches the goal; h is the height of the tip scaled to [0, 1] |

## Adding MountainCar-v0

1. Write a reward wrapper in `envs.py`, like `HeightReward`, and add it to `REWARD_WRAPPERS`
   under `("MountainCar-v0", "<name>")`.
2. Run `python tune.py --env MountainCar-v0`, then
   `python final.py --env MountainCar-v0 --rewards original <name>`, then
   `python plots.py --env MountainCar-v0`.
