# Deep RL for Dynamic Spectrum Access in Dense Wi-Fi

A research implementation of Deep Reinforcement Learning (DRL) for dynamic channel assignment
in dense 802.11ax Wi-Fi networks, replicating and extending the approach from:

> Alauthman & Shraa, *"Deep Reinforcement Learning-Driven Dynamic Spectrum Access in Dense Wi-Fi
> Environments"*, IEEE Access, October 2025.
> DOI: [10.1109/ACCESS.2025.3621489](https://doi.org/10.1109/ACCESS.2025.3621489)

The system uses **NS-3** for high-fidelity 802.11ax simulation and **CleanRL-style PyTorch agents**
(PPO and DQN) trained through a **Gymnasium** interface.

---

## Architecture

```
NS-3 (C++)                       Python RL Layer
─────────────────────────────    ──────────────────────────────────
wifi-spectrum-env.cc             wifi_spectrum_env.py  (Gymnasium)
  6 × AP                  ←──→    ns3_bridge.py (subprocess pipe)
  16 STA/AP                        ppo.py  /  dqn.py  (CleanRL)
  25 × 5 GHz channels              callbacks.py
  100 ms decision interval         replay_buffer.py
  metrics: I, Q, D, LQ
```

At each decision step NS-3 sends a 24-dimensional observation vector (interference, queue size,
delay, and link quality for each of the 6 APs) to the Python agent, which replies with a channel
assignment (one of 25 5 GHz channels per AP). NS-3 executes the assignment, simulates 100 ms,
and returns the next observation.

**State space**: `Box((24,), float32)` — `[I, Q, D, LQ]` per AP  (LQ = link quality = packet delivery ratio, 0–100)  
**Action space**: `MultiDiscrete([25] * 6)` — channel index 0–24 per AP  
**Reward** (pilot, interference-dominant):

```
r = 0.2 · (T / T_max) + 0.2 · Jain − 0.6 · (mean_I / 100)
```

where T_max = 6 APs × 54 Mbps = 324 Mbps.

> The paper uses α=0.5, β=0.3, γ=0.2. The modified weights (γ=0.6) were used in the pilot
> sweep to amplify the interference learning signal at the reduced budget of 10k timesteps.

---

## Pilot Results

Results from 3 seeds, 6 APs, 16 stations/AP (96 users), 10k timesteps (paper uses 50k):

| Method          | Throughput (Mbps) | Delay (ms) | Jain Fairness | Interference (dBm) |
| --------------- | :---------------: | :--------: | :-----------: | :----------------: |
| **PPO**         |       372.9       |    9.7     |     0.971     |        58.5        |
| **DQN**         |       374.6       |    10.0    |     0.975     |        58.9        |
| Random          |       372.8       |    9.7     |     0.971     |        60.6        |
| Fixed same-ch   |       291.3       |   443.1    |     0.831     |       100.0        |

PPO/DQN achieve **+28% throughput** and **−98% latency** vs the fixed same-channel baseline.

> **Note**: Reported throughput can exceed T_max=324 Mbps because the offered load
> (64 Mbps/AP) saturates channels and raw throughput is measured, not capped by T_max.

---

## Quick Start

### Prerequisites

| Requirement | Version                |
| ----------- | ---------------------- |
| Ubuntu      | 22.04 / 24.04          |
| Python      | ≥ 3.10 (tested 3.12.3) |
| GCC / G++   | ≥ 11                   |
| CMake       | ≥ 3.13                 |

### 1 — Install system packages

```bash
sudo apt update && sudo apt install -y \
    g++ cmake ninja-build ccache \
    python3-dev python3-pip \
    libgsl-dev libsqlite3-dev libxml2-dev
```

### 2 — Install Python dependencies

```bash
cd /path/to/project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 3 — Build NS-3

```bash
# Copy custom simulation files
mkdir -p ns-3-dev/scratch/wifi-spectrum
cp ns3-dev-backup/* ns-3-dev/scratch/wifi-spectrum/

# Configure and build (~10–20 min first time)
cd ns-3-dev
./ns3 configure --enable-examples --build-profile=optimized
./ns3 build
cd ..
```

### 4 — Train

```bash
# PPO — 6 APs, 16 STAs/AP, 10k steps, seed 1
python3 scripts/train.py ppo --num-aps 6 --num-stas 16 --total-timesteps 10000 --seed 1

# DQN — same configuration
python3 scripts/train.py dqn --num-aps 6 --num-stas 16 --total-timesteps 10000 --seed 1
```

Outputs are written to (gitignored):
- `experiments/logs/{algo}__{num_aps}ap__{seed}__{timestamp}/` — TensorBoard events
- `experiments/models/{algo}__{num_aps}ap__{seed}__{timestamp}/{algo}_final.pt` — saved checkpoint

For the pilot command above (`--num-aps 6`) the directory names will contain `6ap`, e.g. `ppo__6ap__1__1774295434/`.

### 5 — Evaluate

```bash
python3 scripts/evaluate.py \
    --checkpoint "experiments/models/ppo__6ap__1__*/ppo_final.pt" \  # adjust num_aps if not 6
    --num-episodes 10 --num-aps 6 --num-stas 16
```

Results JSON is written to `experiments/results/`.

### 6 — Generate plots

```bash
python3 scripts/make_plots.py
```

Figures are written to `experiments/results/plots/`:

| File                           | Content                                                      |
| ------------------------------ | ------------------------------------------------------------ |
| `fig1_baseline_comparison.png` | PPO & DQN vs baselines — throughput, fairness, interference  |
| `fig2_learning_curves.png`     | Training return curves — PPO and DQN, per-seed rolling mean  |
| `fig3_paper_metrics.png`       | Throughput and fairness, analogous to paper Fig 2 and Fig 6  |

### 7 — Monitor training with TensorBoard

```bash
tensorboard --logdir experiments/logs/
```

### 8 — Run tests

```bash
pytest tests/ -v
```

---

## Project Layout

```
project/
├── ns3-dev-backup/          # git-tracked NS-3 C++ source (backed up from ns-3-dev/scratch/)
│   ├── wifi-spectrum-env.cc #   simulation main loop + pipe protocol
│   ├── ap-controller.cc/h   #   per-AP channel assignment logic
│   ├── metrics-collector.cc/h #  per-AP metric aggregation
│   ├── sim-env.h            #   shared environment constants
│   └── CMakeLists.txt
│
├── python/
│   ├── agents/
│   │   ├── ppo.py           # CleanRL PPO (raw PyTorch)
│   │   └── dqn.py           # CleanRL DQN (raw PyTorch)
│   ├── environments/
│   │   ├── wifi_spectrum_env.py  # Gymnasium wrapper
│   │   └── ns3_bridge.py         # subprocess pipe to NS-3
│   └── utils/
│       ├── callbacks.py     # TensorBoard + checkpoint callbacks
│       └── replay_buffer.py # DQN experience replay
│
├── scripts/
│   ├── train.py             # unified training entry point (tyro CLI)
│   ├── evaluate.py          # policy evaluation + JSON results
│   ├── make_plots.py        # figure generation
│   ├── sweep.py             # hyperparameter sweep runner
│   └── check_env.py         # Gymnasium env sanity check
│
├── tests/
│   ├── test_gymnasium_env.py
│   ├── test_ns3_comms.py
│   ├── test_reward.py
│   └── test_wifi_spectrum_env.py
│
├── docs/                    # reference documentation
│   ├── architecture.md      # system design and data flow
│   ├── agents.md            # RL algorithms, hyperparameters, reward
│   ├── experiments.md       # experimental design and results
│   ├── setup.md             # detailed setup guide
│   ├── ns3-modifications.md # NS-3 C++ changes
│   └── test-coverage.md     # test suite overview
│
├── experiments/             # gitignored — logs, models, results
├── requirements.txt
└── .gitignore
```

---

## Key Hyperparameters (Pilot Sweep)

### PPO

| Parameter             | Value  |
| --------------------- | ------ |
| Learning rate         | 3e-4   |
| Rollout steps         | 100    |
| Minibatch size        | 25     |
| Update epochs         | 10     |
| Clip range            | 0.2    |
| GAE λ                 | 0.95   |
| Discount γ            | 0.99   |
| Entropy coef          | 0.01   |
| LR annealing          | linear |

### DQN

| Parameter             | Value           |
| --------------------- | --------------- |
| Learning rate         | 1e-4            |
| Replay buffer         | 10,000          |
| Batch size            | 64              |
| ε (start → end)       | 0.9 → 0.01      |
| Exploration fraction  | 0.50            |
| Learning starts       | 1,000 steps     |
| Target net update     | every 100 steps |
| Discount γ            | 0.99            |

---

## Simulation Topology

- **6 APs** on a 3×2 grid, inter-AP distance ~30 m
- **16 stations/AP** (96 users total) uniformly distributed within 8 m rings
- **Traffic**: UDP downlink, 4 Mbps/STA — deliberate overload to saturate channels
- **Channels**: 25 × 5 GHz 802.11ax channels, 20 MHz bandwidth
- **Decision interval**: 100 ms (10 decisions/second)
- **Simulation time per episode**: 100 steps × 100 ms = 10 s

---

## Paper Reference

M. Alauthman and A. Shraa, *"Deep Reinforcement Learning-Driven Dynamic Spectrum Access in Dense
Wi-Fi Environments,"* in *IEEE Access*, vol. 13, pp. 157714–157729, Oct. 2025.
DOI: [10.1109/ACCESS.2025.3621489](https://doi.org/10.1109/ACCESS.2025.3621489)
