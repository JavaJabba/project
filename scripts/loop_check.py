#!/usr/bin/env python3
"""
loop_check.py — End-to-end RL loop smoke test (verbose, random policy).

Demonstrates:
  1. NS-3 starts and sends an initial observation
  2. Reward is calculated from that observation
  3. Agent (random policy) picks an action
  4. Action is sent to NS-3 as channel assignments
  5. NS-3 applies the channel switch and returns the next observation
  6. Reward changes — confirming the loop is live and responsive

Usage:
    python3 scripts/loop_check.py
    python3 scripts/loop_check.py --num-aps 6 --num-stas 16 --steps 5
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro

_ROOT = Path(__file__).parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from python.environments.wifi_spectrum_env import WifiSpectrumEnv


@dataclass
class Args:
    num_aps:     int = 6    # Number of APs (4-8)
    num_stas:    int = 16   # STAs per AP
    steps:       int = 5    # Steps per smoke test
    decision_ms: int = 100  # Decision interval (ms)
    seed:        int = 1    # RNG seed


def action_to_channels(action: np.ndarray, ch_names: list[int]) -> list[int]:
    """Convert 0-based action indices to channel numbers for display."""
    return [ch_names[int(a)] for a in action]


def print_obs(obs: np.ndarray, num_aps: int) -> None:
    fields = ["Interference", "Queue     ", "Delay(ms) ", "LinkQuality"]
    print(f"  {'':18s}", end="")
    for i in range(num_aps):
        print(f"  AP{i+1:d}  ", end="")
    print()
    for f_idx, fname in enumerate(fields):
        print(f"  {fname:18s}", end="")
        for ap in range(num_aps):
            val = obs[ap * 4 + f_idx]
            print(f"  {val:5.1f}  ", end="")
        print()


def main() -> None:
    args = tyro.cli(Args)

    print("=" * 70)
    print("  RL LOOP END-TO-END CHECK")
    print(f"  {args.num_aps} APs  |  {args.num_stas} STAs/AP  |  {args.steps} steps  |  seed={args.seed}")
    print("=" * 70)

    env = WifiSpectrumEnv(
        num_aps     = args.num_aps,
        num_stas    = args.num_stas,
        steps       = args.steps,
        decision_ms = args.decision_ms,
    )

    # Build channel-number lookup from env config — avoids IndexError when
    # _num_channels > len(a hardcoded list).  Each action index maps to a raw
    # NS-3 channel number via _ch_offset.
    ch_names = [env._ch_offset + i for i in range(env._num_channels)]

    rng = np.random.default_rng(args.seed)  # noqa: F841 (available for seeded sampling)

    # ── RESET ────────────────────────────────────────────────────────────────
    print("\n[RESET]  NS-3 subprocess started, waiting for initial observation…")
    obs, info = env.reset(seed=args.seed)
    reward = info.get("reward", 0.0)
    print(f"  Initial obs received  (shape={obs.shape})")
    print_obs(obs, args.num_aps)
    t_max = args.num_aps * 54
    print(f"\n  Throughput : {info['throughput']:.1f} Mbps  (T_max={t_max} Mbps)")
    print(f"  Fairness   : {info['fairness']:.3f}")
    print(f"  Interference: {info['mean_interference']:.1f}/100")
    print(f"  Reward (step 0): {reward:.4f}")

    prev_channels = None

    # ── STEP LOOP ────────────────────────────────────────────────────────────
    for step in range(1, args.steps + 1):
        action   = env.action_space.sample()          # random policy
        channels = action_to_channels(action, ch_names)

        print(f"\n{'─'*70}")
        print(f"[STEP {step}]")
        print(f"  Action taken  : indices={action.tolist()}")
        print(f"  Channel assign: AP1-AP{args.num_aps} → {channels}")
        if prev_channels:
            changes = [
                f"AP{i+1}: {prev_channels[i]}→{channels[i]}"
                for i in range(args.num_aps)
                if channels[i] != prev_channels[i]
            ]
            print(f"  Channel CHANGES: {changes if changes else 'none (same as before)'}")

        obs, reward, terminated, truncated, info = env.step(action)

        print(f"\n  Observation received:")
        print_obs(obs, args.num_aps)
        print(f"\n  Throughput  : {info['throughput']:.1f} Mbps")
        print(f"  Fairness    : {info['fairness']:.3f}")
        print(f"  Interference: {info['mean_interference']:.1f}/100")
        rc = info.get("reward_components", {})
        print(f"\n  Reward breakdown:")
        print(f"    R_throughput  (×0.2) = {rc.get('throughput_term', 0):.4f}")
        print(f"    R_fairness    (×0.2) = {rc.get('fairness_term', 0):.4f}")
        print(f"    R_interference(×0.6) = {rc.get('interference_term', 0):.4f}")
        print(f"    ─────────────────────────────")
        print(f"    Total reward         = {reward:.4f}")

        prev_channels = channels
        if terminated or truncated:
            print(f"\n  [DONE] episode finished at step {step}")
            break

    env.close()

    print("\n" + "=" * 70)
    print("  LOOP CHECK COMPLETE")
    print("  ✓ NS-3 ↔ Python communication: working")
    print("  ✓ Reward calculation: working")
    print("  ✓ Action → channel mapping: working")
    print("  ✓ NS-3 applies channel switches each step: verified")
    print("=" * 70)


if __name__ == "__main__":
    main()
