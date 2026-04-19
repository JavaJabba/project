"""
scripts/evaluate.py — post-training evaluation for DQN/PPO checkpoints.

Compares a trained agent against two baselines:
  · fixed_ch6 — all APs remain on channel 6 (index 5, 0-based) every step
                (CSMA/CA-style static allocation proxy)
  · random    — uniform random channel selection each step

Prints a summary table and saves JSON results to experiments/results/.

Usage:
    python3 scripts/evaluate.py --checkpoint experiments/models/dqn__6ap__1__*/dqn_final.pt
    python3 scripts/evaluate.py \\
        --checkpoint experiments/models/ppo__6ap__1__*/ppo_final.pt \\
        --num-episodes 20
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import tyro

_ROOT = Path(__file__).parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from python.agents.dqn import QNetwork
from python.agents.ppo import Agent
from python.environments.wifi_spectrum_env import WifiSpectrumEnv


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class Args:
    checkpoint: str            # Path to a saved .pt checkpoint file; glob patterns are accepted (e.g. experiments/models/ppo__6ap__1__*/ppo_final.pt)
    num_episodes: int = 10     # Number of evaluation episodes to run per policy
    seed: int         = 1      # RNG seed for environment resets and action sampling

    # Environment params — overridden from checkpoint when use_checkpoint_args=True
    num_aps:     int = 6       # Number of access points in the simulation
    num_stas:    int = 16      # Stations per AP (paper default: 16 → 100 total users across 6 APs)
    steps:       int = 100     # Decision steps per episode (100 steps × 100 ms = 10 s simulated time)
    decision_ms: int = 100     # NS-3 decision interval in milliseconds between consecutive channel assignments

    use_checkpoint_args: bool = True  # When True, num_aps / num_stas / steps / decision_ms are read from the saved checkpoint and the values above are ignored

    results_dir: str = "experiments/results"  # Directory where eval_<algo>_seed<N>.json result files are written


# ---------------------------------------------------------------------------
# Policy factories
# ---------------------------------------------------------------------------

Policy = Callable[[np.ndarray], np.ndarray]


def fixed_policy(num_aps: int, channel_idx: int = 5) -> Policy:
    """Always selects channel_idx for every AP (default 5 → channel 6)."""
    action = np.full(num_aps, channel_idx, dtype=np.int64)
    return lambda _obs: action.copy()


def fixed_spread_policy(num_aps: int) -> Policy:
    """Evenly spread APs across the 25 available 5 GHz channels.

    Models a well-configured CSMA/CA deployment where an administrator has
    manually assigned non-overlapping channels — the paper's primary baseline.
    For 6 APs this gives indices [0, 4, 8, 12, 16, 20].
    """
    step = 25 // num_aps
    action = np.array([i * step for i in range(num_aps)], dtype=np.int64)
    return lambda _obs: action.copy()


def random_policy(action_space) -> Policy:
    """Uniform random sample from the MultiDiscrete action space."""
    return lambda _obs: action_space.sample()


def ppo_policy(agent: Agent, device: torch.device) -> Policy:
    """Stochastic PPO policy (samples from the learned distribution)."""
    agent.eval()

    def policy(obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            x = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            action, _, _, _ = agent.get_action_and_value(x)
            return action.squeeze(0).cpu().numpy()

    return policy


def dqn_policy(q_network: QNetwork, device: torch.device) -> Policy:
    """Greedy DQN policy: argmax Q over the 36 channels for each AP."""
    q_network.eval()

    def policy(obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            x = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            q = q_network(x)                    # (1, num_aps, 36)
            action = q.argmax(dim=2).squeeze(0)  # (num_aps,)
            return action.cpu().numpy()

    return policy


# ---------------------------------------------------------------------------
# Episode runner
# ---------------------------------------------------------------------------

def run_episodes(env: WifiSpectrumEnv, policy: Policy, num_episodes: int, seed: int) -> dict:
    """Run `policy` for `num_episodes` episodes and aggregate metrics.

    Returns a dict with per-episode lists and aggregate means/stds.
    """
    all_rewards: list[float] = []
    all_infos:   list[list[dict]] = []

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        ep_reward = 0.0
        ep_infos: list[dict] = []
        terminated = truncated = False

        while not (terminated or truncated):
            action = policy(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            ep_infos.append(info)

        all_rewards.append(ep_reward)
        all_infos.append(ep_infos)

    # Per-episode metric averages
    throughputs   = [float(np.mean([i["throughput"]        for i in ep])) for ep in all_infos]
    delays        = [float(np.mean([i["mean_delay"]        for i in ep])) for ep in all_infos]
    fairnesses    = [float(np.mean([i["fairness"]          for i in ep])) for ep in all_infos]
    interferences = [float(np.mean([i["mean_interference"] for i in ep])) for ep in all_infos]

    return {
        "episode_rewards":       all_rewards,
        "mean_reward":           float(np.mean(all_rewards)),
        "std_reward":            float(np.std(all_rewards)),
        "mean_throughput_mbps":  float(np.mean(throughputs)),
        "std_throughput_mbps":   float(np.std(throughputs)),
        "mean_delay_ms":         float(np.mean(delays)),
        "mean_fairness":         float(np.mean(fairnesses)),
        "mean_interference_dbm": float(np.mean(interferences)),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = tyro.cli(Args)

    # Resolve checkpoint path (supports simple glob patterns)
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        matches = sorted(_ROOT.glob(args.checkpoint))
        if not matches:
            raise FileNotFoundError(f"No checkpoint found at: {args.checkpoint}")
        ckpt_path = matches[-1]  # most recent when sorted by name

    print(f"Checkpoint : {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    ckpt_args: dict = ckpt.get("args", {})

    # Detect algorithm from checkpoint keys
    if "agent_state_dict" in ckpt:
        algo = "ppo"
    elif "q_network_state_dict" in ckpt:
        algo = "dqn"
    else:
        raise ValueError(f"Unrecognised checkpoint format — keys: {list(ckpt.keys())}")

    # Resolve env config: checkpoint wins when use_checkpoint_args=True
    num_aps     = int(ckpt_args.get("num_aps",     args.num_aps))     if args.use_checkpoint_args else args.num_aps
    num_stas    = int(ckpt_args.get("num_stas",    args.num_stas))    if args.use_checkpoint_args else args.num_stas
    steps       = int(ckpt_args.get("steps",       args.steps))       if args.use_checkpoint_args else args.steps
    decision_ms = int(ckpt_args.get("decision_ms", args.decision_ms)) if args.use_checkpoint_args else args.decision_ms
    obs_dim     = num_aps * 4

    device = torch.device("cpu")
    print(f"Algorithm  : {algo.upper()}")
    print(f"Env        : num_aps={num_aps}  num_stas={num_stas}  steps={steps}  decision_ms={decision_ms}ms")
    print(f"Device     : {device}")
    print(f"Episodes   : {args.num_episodes}\n")

    # Build trained policy
    if algo == "ppo":
        # Infer num_channels from the saved actor head weight shape rather than
        # relying on the default (25), which differs when trained with _num_channels=6.
        saved_head_shape = ckpt["agent_state_dict"]["actor_heads.0.weight"].shape
        num_channels_ckpt = saved_head_shape[0]
        agent = Agent(obs_dim, num_aps, num_channels=num_channels_ckpt).to(device)
        agent.load_state_dict(ckpt["agent_state_dict"])
        trained_pol   = ppo_policy(agent, device)
        trained_label = "PPO"
    else:
        saved_head_shape = ckpt["q_network_state_dict"]["heads.0.weight"].shape
        num_channels_ckpt = saved_head_shape[0]
        q_net = QNetwork(obs_dim, num_aps, num_channels=num_channels_ckpt).to(device)
        q_net.load_state_dict(ckpt["q_network_state_dict"])
        trained_pol   = dqn_policy(q_net, device)
        trained_label = "DQN"

    # Seeding
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Evaluate each policy
    def make_env() -> WifiSpectrumEnv:
        return WifiSpectrumEnv(
            num_aps=num_aps,
            num_stas=num_stas,
            steps=steps,
            decision_ms=decision_ms,
        )

    # fixed_same_ch: all APs on the same channel (index 0 = ch 36) — maximum
    # co-channel interference, models worst-case static assignment (CSMA/CA proxy).
    # obsspd: fixed initial channels + 802.11ax OBSS/PD spatial reuse enabled in NS-3.
    #         The Python agent holds channels constant; NS-3 suppresses OBSS frames
    #         below the -72 dBm threshold to recover spatial reuse gain.
    def make_env_obsspd() -> WifiSpectrumEnv:
        return WifiSpectrumEnv(
            num_aps=num_aps,
            num_stas=num_stas,
            steps=steps,
            decision_ms=decision_ms,
            enable_obsspd=True,
            obsspd_threshold=-72.0,
        )

    EnvFactory = Callable[[], WifiSpectrumEnv]
    policies: list[tuple[str, Policy | None, EnvFactory]] = [
        (trained_label,   trained_pol,                          make_env),
        ("fixed_spread",  fixed_spread_policy(num_aps),         make_env),
        ("fixed_same_ch", fixed_policy(num_aps, channel_idx=0), make_env),
        ("obsspd",        fixed_policy(num_aps, channel_idx=0), make_env_obsspd),
        ("random",        None,                                  make_env),  # resolved below with env.action_space
    ]

    results: dict[str, dict] = {}

    for name, pol, env_factory in policies:
        env = env_factory()
        if pol is None:
            pol = random_policy(env.action_space)

        print(f"  [{name}] evaluating...")
        results[name] = run_episodes(env, pol, args.num_episodes, args.seed)
        env.close()

        r = results[name]
        print(f"    reward={r['mean_reward']:.3f} ± {r['std_reward']:.3f}  "
              f"throughput={r['mean_throughput_mbps']:.2f} Mbps  "
              f"fairness={r['mean_fairness']:.4f}")

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------
    headers = ["Policy", "Mean Reward", "Throughput (Mbps)", "Delay (ms)", "Fairness", "Interf (dBm)"]
    widths  = [14, 22, 20, 12, 10, 14]

    def fmt_row(name: str, r: dict) -> list[str]:
        return [
            name,
            f"{r['mean_reward']:.3f} ± {r['std_reward']:.3f}",
            f"{r['mean_throughput_mbps']:.2f} ± {r['std_throughput_mbps']:.2f}",
            f"{r['mean_delay_ms']:.2f}",
            f"{r['mean_fairness']:.4f}",
            f"{r['mean_interference_dbm']:.2f}",
        ]

    sep = "=" * sum(widths + [2 * (len(widths) - 1)])
    print(f"\n{sep}")
    print("EVALUATION SUMMARY")
    print(sep)
    print("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    print("-" * len(sep))
    for name, res in results.items():
        row = fmt_row(name, res)
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)))
    print(sep)

    # Throughput improvement vs baselines
    trained_tp = results[trained_label]["mean_throughput_mbps"]
    for ref_name in ("fixed_spread", "fixed_same_ch"):
        ref_tp = results[ref_name]["mean_throughput_mbps"]
        if ref_tp > 0:
            improvement = (trained_tp - ref_tp) / ref_tp * 100
            target_met  = "✓" if improvement >= 38 else "✗ (target: +38%)"
            print(f"Throughput improvement vs {ref_name}: {improvement:+.1f}% {target_met}")

    # ------------------------------------------------------------------
    # Save JSON
    # ------------------------------------------------------------------
    results_dir = _ROOT / args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    ts       = int(time.time())
    run_name = f"eval_{algo}__{num_aps}ap__{num_stas}sta__{ts}"
    out_path = results_dir / f"{run_name}.json"

    payload = {
        "checkpoint":   str(ckpt_path),
        "algo":         algo,
        "num_aps":      num_aps,
        "num_stas":     num_stas,
        "steps":        steps,
        "decision_ms":  decision_ms,
        "num_episodes": args.num_episodes,
        "seed":         args.seed,
        "timestamp":    ts,
        "results":      results,
    }
    with open(out_path, "w") as fh:
        json.dump(payload, fh, indent=2)

    print(f"\nResults saved → {out_path}")
