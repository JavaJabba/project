# System Architecture

## Overview

The system couples an NS-3 C++ network simulation with a Python Gymnasium RL environment. Because NS-3 Python bindings are disabled (`NS3_PYTHON_BINDINGS=OFF`), the two layers communicate via **subprocess + stdin/stdout pipe**: Python launches NS-3 as a child process and exchanges fixed-format JSON messages synchronously at each RL decision step.

---

## Component Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        Python Process                           │
│                                                                 │
│  ┌──────────────────────────┐   ┌───────────────────────────┐   │
│  │   wifi_spectrum_env.py   │   │   RL Agent (CleanRL)      │   │
│  │   (Gymnasium Env)        │   │     PPO / DQN             │   │
│  │                          │◄──│                           │   │
│  │  obs  = read_obs()       │   │  action = actor(obs)      │   │
│  │  reward= calc_reward()   │──►│  critic(obs) → value      │   │
│  │  info  = parse_info()    │   └───────────────────────────┘   │
│  └────────────┬─────────────┘                                   │
│               │  via ns3_bridge.py  (subprocess.Popen)          │
└───────────────┼─────────────────────────────────────────────────┘
                │
                │   ① JSON action → stdin
                │   {"channels": [11, 13, 15, 17, 19, 21]}
                │   ─────────────────────────────────────►
                │
                │   ② JSON observation ← stdout
                │   {"interference":[…],"throughput":…,"done":…}
                │   ◄─────────────────────────────────────
                │
┌───────────────┼─────────────────────────────────────────────────┐
│               │         NS-3 Process (C++)                      │
│               │                                                 │
│  ┌────────────▼──────────────────────────────────────────────┐  │
│  │                  wifi-spectrum-env.cc                     │  │
│  │                  (scratch/wifi-spectrum/)                 │  │
│  │                                                           │  │
│  │  loop every decision_interval_ms:                         │  │
│  │    1. MetricsCollector  → collect [I, Q, D, CQI] × N_AP   │  │
│  │    2. stdout → write JSON observation                     │  │
│  │    3. stdin  ← read JSON action  [ch_0 .. ch_N]           │  │
|  │    4. ApController      → switch channels                 │  │
|  │    5. Simulator::Run() for next interval                  │  │
|  └───────────────────────────────────────────────────────────┘  │
│                                                                 │
│    ┌──────────────┐  ┌─────────────────┐  ┌────────────────┐    │
│    │  sim-env.h   │  │  ap-controller  │  │metrics-collec- │    │
│    │  (shared     │  │  .cc / .h       │  │tor .cc / .h    │    │
│    │  state)      │  │  (ch switching  │  │(metrics + JSON │    │
│    │              │  │  + PHY trace)   │  │serialisation)  │    │
│    └──────────────┘  └─────────────────┘  └────────────────┘    │
│                                                                 │
│   802.11ax Network: N_AP APs + N_STA stations per AP            │
│   Band: 5 GHz — 25 non-overlapping channels (20 MHz each)       │
└─────────────────────────────────────────────────────────────────┘
```

---

## Step-by-Step Data Flow

### Initialisation
1. Python calls `env.reset()` in `wifi_spectrum_env.py`
2. `ns3_bridge.py` launches `ns-3-dev/scratch/wifi-spectrum/wifi-spectrum-env` as a subprocess via `subprocess.Popen`
3. NS-3 builds the 802.11ax network, associates all stations, and sends the initial observation JSON to stdout
4. Python parses the observation and returns it as the initial state to the agent

### Each RL Step
```
Python env.step(action)
    │
    ├─► ns3_bridge.write_action(action)
    │       └─► writes JSON to NS-3 stdin:
    │           {"channels": [ch_0, ch_1, ..., ch_N]}
    │           (agent 0-based index + 11 offset → NS-3 channel index 11–35)
    │
    │   NS-3 reads action from stdin
    │   NS-3 applies channel switches (1–2 ms simulated overhead each)
    │   NS-3 runs simulation for decision_interval_ms
    │   NS-3 collects metrics from all APs
    │   NS-3 writes to stdout:
    │       {"interference": [...], "queue": [...],
    │        "delay": [...], "cqi": [...],
    │        "throughput": float, "packet_loss": float,
    │        "per_ap_throughput": [...], "done": bool}
    │
    ├─► ns3_bridge.read_obs() parses JSON from NS-3 stdout
    ├─► wifi_spectrum_env._calc_reward(obs) computes scalar reward
    │       r = 0.2·(T/T_max) + 0.2·Jain_fairness − 0.6·(mean_I/100)
    │       T is absolute aggregate throughput (not delta); T_max = N_AP × 54 Mbps
    └─► returns (observation, reward, terminated, truncated, info)
```

### Termination
- NS-3 sets `"done": true` when simulated time reaches `sim_duration_s` (default 300 s)
- Python env returns `terminated=True`; the agent resets the environment for the next episode

---

## Message Format

### Action (Python → NS-3, one JSON line on stdin)
```json
{"channels": [11, 13, 15, 17, 19, 21]}
```
Each value is a **NS-3 channel index** (11–35, covering all 25 5 GHz channels). The Python env adds an offset of 11 to the agent's 0-based action (`action + _ch_offset`) before sending. NS-3 maps these indices to the corresponding 802.11 5 GHz channel numbers via `GetChannelFromIdx()`.

### Observation (NS-3 → Python, one JSON line on stdout)
```json
{
  "interference":        [0.0, 100.0, 100.0, 0.0, 0.0, 100.0],
  "queue":               [21, 27, 22, 21, 21, 23],
  "delay":               [3.2, 3.2, 3.1, 3.2, 3.2, 3.3],
  "cqi":                 [100.0, 42.4, 42.4, 100.0, 100.0, 42.7],
  "throughput":          371.0,
  "per_ap_throughput":   [64.0, 58.5, 59.2, 63.8, 64.0, 61.5],
  "packet_loss":         0.4,
  "done":                false
}
```
`interference` is normalised 0–100 (PHY drop count proxy; 100 drops/interval = max).
`cqi` is packet success ratio × 100 within the interval (falls back to 50 when no data).

The flat observation vector passed to the agent is constructed by `wifi_spectrum_env.py` as:
```
[I_0, Q_0, D_0, CQI_0,  I_1, Q_1, D_1, CQI_1,  ...,  I_N, Q_N, D_N, CQI_N]
shape: (num_aps * 4,)   dtype: float32
```

---

## State & Action Spaces

|                       | Specification                                                    |
| --------------------- | ---------------------------------------------------------------- |
| **Observation space** | `Box(low, high, shape=(num_aps * 4,), dtype=float32)`            |
| **Bounds**            | I: [0, 100] · Q: [0, 1000] pkts · D: [0, 500] ms · CQI: [0, 100] |
| **Action space**      | `MultiDiscrete([25] * num_aps)`                                  |
| **Channel mapping**   | Agent index 0–24 → NS-3 index 11–35 → 25 5 GHz channels          |

---

## Reward Function

$$r(t) = \underbrace{0.2 \cdot \frac{T}{T_{max}}}_{\text{throughput}} + \underbrace{0.2 \cdot J_{fairness}}_{\text{fairness}} - \underbrace{0.6 \cdot \frac{\bar{I}}{100}}_{\text{interference penalty}}$$

$T$ is the absolute aggregate throughput across all APs in the decision interval (not a throughput delta). $\bar{I}$ is the mean per-AP interference normalised to [0, 1]. $T_{max} = N_{AP} \times 54$ Mbps (802.11a/g PHY ceiling).

Where $J_{fairness}$ is **Jain's Fairness Index** computed over per-AP throughput:

$$J = \frac{\left(\sum_{i=1}^{N} x_i\right)^2}{N \cdot \sum_{i=1}^{N} x_i^2}$$

> **Note on weights:** The weights above (α=0.2, β=0.2, γ=0.6) were used in the constrained pilot experiment to make the interference penalty dominant, providing a stronger learning signal within a limited training budget. The paper (Alauthman & Shraa, IEEE Access 2025) uses α=0.5, β=0.3, γ=0.2.

---

## Technology Stack

| Layer              | Technology                           | Version   |
| ------------------ | ------------------------------------ | --------- |
| Network simulation | NS-3                                 | 3-dev     |
| RL agents          | CleanRL (raw PyTorch, single-file)   | —         |
| Gym interface      | Gymnasium (Farama)                   | 0.29.1    |
| Deep learning      | PyTorch                              | 2.9.1     |
| Language (sim)     | C++17                                | —         |
| Language (RL)      | Python                               | 3.12.3    |
| IPC                | subprocess stdin/stdout (JSON lines) | —         |
