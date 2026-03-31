# Experimental Reference Guide

This document covers how to run, evaluate, and analyse experiments. For pilot sweep results and accuracy analysis, see `docs/experiments.md`.

---

## Experimental Design

| Dimension           | Values                               |
| ------------------- | ------------------------------------ |
| User scenarios      | 20, 50, 100 stations                 |
| Algorithms          | DQN, PPO + baselines                 |
| Baselines           | Fixed same-channel, Random selection |
| Trials per scenario | 10 (different random seeds)          |
| Simulation duration | 300 s per trial                      |
| Decision interval   | 100 ms                               |
| APs                 | 6 (default)                          |

### Performance Targets (vs fixed_same_ch baseline, per paper)
- Throughput: **+38%**
- Latency: **−48%**
- Fairness (Jain's Index): ≥ 0.85

---

## Quick Start: Single Training Run

```bash
# Train PPO with 6 APs, 16 stations/AP (96 users total), seed 1
python3 scripts/train.py ppo --num-aps 6 --num-stas 16 --total-timesteps 10000 --seed 1

# Train DQN with the same configuration
python3 scripts/train.py dqn --num-aps 6 --num-stas 16 --total-timesteps 10000 --seed 1
```

Results are saved to:
- `experiments/logs/{algo}__6ap__{seed}__{timestamp}/` — TensorBoard events
- `experiments/models/{algo}__6ap__{seed}__{timestamp}/` — `{algo}_final.pt`

---

## Running All Experiments

> ⚠️ Full sweep takes several hours. Run overnight or on a server.

```bash
# Run PPO sweep: 3 seeds, 100-user scenario, parallel workers
python3 scripts/sweep.py ppo --scenarios 100 --seeds 1 2 3 --workers 3 \
    > experiments/sweep_ppo.log 2>&1 &

# Run DQN sweep: same configuration
python3 scripts/sweep.py dqn --scenarios 100 --seeds 1 2 3 --workers 3 \
    > experiments/sweep_dqn.log 2>&1 &
```

Models are saved per-seed under `experiments/models/{algo}__6ap__{seed}__{timestamp}/`.
Progress is written to the log file in real time.

---

## Evaluating a Saved Model

```bash
# Evaluate a DQN checkpoint (5+ episodes, compared against fixed_same_ch and random)
python3 scripts/evaluate.py \
    --checkpoint experiments/models/dqn__6ap__1__<timestamp>/dqn_final.pt \
    --num-episodes 5 --seed 1

# Evaluate a PPO checkpoint
python3 scripts/evaluate.py \
    --checkpoint experiments/models/ppo__6ap__1__<timestamp>/ppo_final.pt \
    --num-episodes 5 --seed 1
```

Prints a summary table (reward, throughput, delay, fairness, interference) and saves
a JSON result to `experiments/results/eval_{algo}__6ap__16sta__{timestamp}.json`.

---

## Analysing Results

After all runs complete, generate comparison plots from the saved eval JSONs and TensorBoard logs:

```bash
python3 scripts/make_plots.py
```

Outputs written to `experiments/results/plots/`:

| File                           | Content                                                                                                                   |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------- |
| `fig1_baseline_comparison.png` | PPO & DQN vs baselines — aggregate throughput, Jain's fairness, interference (3-panel bar chart, mean ± std across seeds) |
| `fig2_learning_curves.png`     | Training return curves — PPO (left panel) and DQN (right panel), per-seed rolling mean ± std band                         |
| `fig3_paper_metrics.png`       | Throughput and fairness side-by-side, analogous to paper Fig 2 and Fig 6                                                  |

---

## Hyperparameters

Hyperparameters are passed as command-line arguments to `scripts/train.py`. The values
below are the exact values used in the constrained pilot sweep, verified from saved checkpoint `args`.

### DQN (values used in sweep)
| Parameter             | Value           | Rationale                                     |
| --------------------- | --------------- | --------------------------------------------- |
| Learning rate         | 1e-4            | Standard for DQN; avoids overshooting         |
| Replay buffer         | 10,000          | Covers ~100 episodes of 100 steps             |
| Batch size            | 64              | Balance between variance and speed            |
| ε start → end         | 0.9 → 0.01      | Linear decay over training                    |
| Exploration fraction  | 0.5             | ε decays over first 5,000 of 10,000 steps     |
| Learning starts       | 1,000 steps     | Pure exploration warm-up before any Q updates |
| Train frequency       | Every 4 steps   | ~2,250 gradient updates total                 |
| Target network update | Every 100 steps | Stabilises Q-value targets                    |
| Discount γ            | 0.99            | Long-horizon optimisation                     |

### PPO (values used in sweep)
| Parameter                   | Value   | Rationale                             |
| --------------------------- | ------- | ------------------------------------- |
| Learning rate               | 3e-4    | Standard for PPO on discrete tasks    |
| Rollout steps (`num_steps`) | 100     | One full episode per rollout          |
| Minibatch size              | 25      | 4 minibatches per update              |
| Epochs per update           | 10      | Multiple passes over rollout data     |
| Clip range                  | 0.2     | Prevents large policy updates         |
| GAE λ                       | 0.95    | Bias-variance trade-off for advantage |
| Discount γ                  | 0.99    | Long-horizon optimisation             |
| Entropy coef                | 0.01    | Mild exploration bonus                |
| Value function coef         | 0.5     | Balance actor/critic loss             |
| LR annealing                | Yes     | Linear decay to 0 over training       |
| Max grad norm               | 0.5     | Gradient clipping for stability       |

---

## Statistical Validation

Results are compared against the `fixed_same_ch` baseline using **paired t-tests**
(one per metric, across evaluation episodes). The evaluation JSON files contain
per-episode rewards enabling these tests. Significance threshold: p < 0.05.

> **Note:** Formal statistical validation (t-tests, confidence intervals across all scenarios)
> requires the full experimental design (20 / 50 / 100 user scenarios, 10 seeds each)
> and has not yet been run. Current pilot results use 3 seeds and 1 scenario only.

---

## Monitoring Training

Launch TensorBoard to monitor live or completed runs:

```bash
tensorboard --logdir experiments/logs/
```

Log directories follow the naming pattern:
```
experiments/logs/{algo}__6ap__{seed}__{unix_timestamp}/
```

Examples:
- `ppo__6ap__1__1774295434/` — PPO, seed 1
- `dqn__6ap__3__1774385545/` — DQN, seed 3

---

 Alauthman & Shraa, *"Deep Reinforcement Learning-Driven Dynamic Spectrum Access in Dense Wi-Fi Environments"*, IEEE Access, October 2025. DOI: [10.1109/ACCESS.2025.3621489](https://doi.org/10.1109/ACCESS.2025.3621489)
