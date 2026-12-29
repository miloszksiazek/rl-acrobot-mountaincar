# DQN vs PPO on Acrobot (and MountainCar)

We compare a value-based algorithm (DQN) with an actor-critic one (PPO) from
[Stable-Baselines3](https://stable-baselines3.readthedocs.io/).
Agents may be trained on different reward functions, but they are always compared on the
**original** reward of the environment.

Status: Acrobot-v1 is done; MountainCar-v0 is next.

## Results on Acrobot-v1

![Learning curves](results/learning_curves_Acrobot-v1.png)
![Final results](results/final_Acrobot-v1.png)

Mean return on the original reward, 100 evaluation episodes per seed, 3 seeds
(solved = -100 or higher):

| Algorithm | Training reward | Mean | Each seed | Steps until first solved | Time per run |
|---|---|---|---|---|---|
| DQN | original | -70.9 | -71, -68, -74 | 20k, 30k, 10k | 7.3 min |
| PPO | original | -80.3 | -81, -83, -77 | 40k, 80k, 30k | 1.4 min |
| DQN | height | -86.9 | -71, **-120**, -69 | 10k, 10k, 10k | 7.3 min |
| PPO | height | -78.9 | -82, -80, -75 | 20k, 20k, 30k | 1.4 min |

- On the original reward DQN ends better and needs fewer environment steps, but a run takes about
  5 times longer, because it makes many more network updates.
- The height reward speeds up early learning for both algorithms. It does not clearly improve the final result.
- One DQN agent trained on the height reward is not solved: it timed out in 6 of 100 episodes.
  Its last evaluation during training (20 episodes) was -82, so 20 episodes were too few to notice.

Limits: 3 seeds are few, each combination in the search was trained with one seed, and the
hyperparameters were tuned on the original reward only.

### Setup of the experiments

- 150,000 environment steps per run for both algorithms; the final model is the last one, not the best checkpoint.
- Random search: 10 of 72 combinations per algorithm. Score = mean evaluation return over the
  learning curve. All combinations: `results/tuning_Acrobot-v1.csv`.
- Selected DQN: learning rate 0.001, gamma 0.995, network [256, 256], exploration fraction 0.4.
- Selected PPO: learning rate 0.003, gamma 0.99, network [64, 64], entropy coefficient 0.03.
- We first scaled all observations to [-1, 1]. In a 60,000-step check with 2 seeds, DQN then almost never
  reached the goal (-500, -500); without scaling it solved the task (-80, -84). We removed the scaling.
- Hardware: cloud machine, 4 cores of an Intel Xeon 2.80 GHz, 15 GB RAM, no GPU, 4 runs in parallel.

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
