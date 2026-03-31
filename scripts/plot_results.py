"""
scripts/plot_results.py — aggregate sweep results and produce paper-style figures.

Use this when you want a single command to evaluate every saved checkpoint and
produce figures in one shot, without running evaluate.py first.

Figures produced (matching the paper's layout):
  fig1_throughput.png   — aggregated throughput by method × density  (Fig 2)
  fig2_latency.png      — end-to-end latency by method × density     (Fig 4)
  fig3_fairness.png     — Jain's fairness index by method × density  (Fig 6)
  fig4_packet_loss.png  — packet loss % by method × density
  fig5_reward.png       — mean cumulative reward by method × density
  fig6_combined.png     — 2×3 summary panel

All numeric results are also saved as experiments/results/plots/summary.json.

Usage:
    # Evaluate all discovered checkpoints (5 eval episodes each, cpu)
    python3 scripts/plot_results.py

    # More episodes, specific models dir
    python3 scripts/plot_results.py --num-episodes 10 --models-dir experiments/models

    # Dry-run: print what would be evaluated without running NS-3
    python3 scripts/plot_results.py --dry-run
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import tyro

_ROOT = Path(__file__).parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from python.agents.dqn import QNetwork
from python.agents.ppo import Agent
from python.environments.wifi_spectrum_env import WifiSpectrumEnv
from scripts.evaluate import (
    dqn_policy,
    fixed_policy,
    ppo_policy,
    random_policy,
    run_episodes,
)


# ---------------------------------------------------------------------------
# Palette — consistent with test_agent_benchmark
# ---------------------------------------------------------------------------
COLOURS = {
    "PPO":            "#2196F3",
    "DQN":            "#4CAF50",
    "fixed_same_ch":  "#F44336",
    "random":         "#FF9800",
}
METHOD_ORDER = ["PPO", "DQN", "fixed_same_ch", "random"]
METHOD_LABELS = {
    "PPO":            "PPO",
    "DQN":            "DQN",
    "fixed_same_ch":  "Fixed same-ch",
    "random":         "Random",
}


# ---------------------------------------------------------------------------
# Checkpoint discovery
# ---------------------------------------------------------------------------

def _discover_checkpoints(models_dir: Path) -> list[dict]:
    """Return list of {path, algo, num_aps, num_stas, seed} for every .pt file."""
    found = []
    for pt in sorted(models_dir.rglob("*.pt")):
        ckpt = torch.load(pt, map_location="cpu")
        ckpt_args = ckpt.get("args", {})
        if "agent_state_dict" in ckpt:
            algo = "PPO"
        elif "q_network_state_dict" in ckpt:
            algo = "DQN"
        else:
            continue
        found.append({
            "path":     pt,
            "algo":     algo,
            "num_aps":  int(ckpt_args.get("num_aps",  6)),
            "num_stas": int(ckpt_args.get("num_stas", 50)),
            "seed":     int(ckpt_args.get("seed",     1)),
            "ckpt_args": ckpt_args,
        })
    return found


# ---------------------------------------------------------------------------
# Per-checkpoint evaluation
# ---------------------------------------------------------------------------

def _eval_checkpoint(info: dict, num_episodes: int, device: torch.device) -> dict[str, dict]:
    """Evaluate one checkpoint + its three baselines. Returns {method: result_dict}."""
    pt         = info["path"]
    algo       = info["algo"]
    num_aps    = info["num_aps"]
    num_stas   = info["num_stas"]
    seed       = info["seed"]
    obs_dim    = num_aps * 4

    ckpt = torch.load(pt, map_location="cpu")
    if algo == "PPO":
        # Infer num_channels from saved weights to handle _num_channels=6 runs
        num_channels_ckpt = ckpt["agent_state_dict"]["actor_heads.0.weight"].shape[0]
        net = Agent(obs_dim, num_aps, num_channels=num_channels_ckpt).to(device)
        net.load_state_dict(ckpt["agent_state_dict"])
        trained_pol = ppo_policy(net, device)
    else:
        num_channels_ckpt = ckpt["q_network_state_dict"]["heads.0.weight"].shape[0]
        net = QNetwork(obs_dim, num_aps, num_channels=num_channels_ckpt).to(device)
        net.load_state_dict(ckpt["q_network_state_dict"])
        trained_pol = dqn_policy(net, device)

    steps       = int(info["ckpt_args"].get("steps",       100))
    decision_ms = int(info["ckpt_args"].get("decision_ms", 100))

    def _make_env() -> WifiSpectrumEnv:
        return WifiSpectrumEnv(num_aps=num_aps, num_stas=num_stas,
                               steps=steps, decision_ms=decision_ms)

    policies: list[tuple[str, Any]] = [
        (algo,             trained_pol),
        ("fixed_same_ch",  fixed_policy(num_aps, channel_idx=0)),
        ("random",         None),
    ]

    results = {}
    for name, pol in policies:
        env = _make_env()
        if pol is None:
            pol = random_policy(env.action_space)
        results[name] = run_episodes(env, pol, num_episodes, seed=seed)
        env.close()
    return results


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

def _ci95(values: list[float]) -> float:
    """95 % confidence interval half-width (t-distribution, numpy-only)."""
    n = len(values)
    if n < 2:
        return 0.0
    se = np.std(values, ddof=1) / np.sqrt(n)
    # t critical values for common small n; fall back to 1.96 for n >= 30
    _T = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571,
          7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262, 15: 2.131, 20: 2.086}
    t = _T.get(n, _T.get(min(_T, key=lambda k: abs(k - n)), 1.96)) if n < 30 else 1.96
    return float(t * se)


def _aggregate(
    records: list[dict],
) -> dict[tuple[str, int, str], dict]:
    """
    Aggregate per-seed results.

    records: list of {algo, num_stas, method, **metric_scalars}

    Returns {(method, num_stas): {metric: (mean, ci95), ...}}
    """
    # bucket: (method, num_stas) → list of result dicts
    buckets: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for rec in records:
        key = (rec["method"], rec["num_stas"])
        buckets[key].append(rec)

    agg: dict[tuple[str, int], dict] = {}
    metrics = [
        "mean_reward", "mean_throughput_mbps", "mean_delay_ms",
        "mean_fairness", "mean_interference_dbm",
    ]
    for key, recs in buckets.items():
        agg[key] = {}
        for m in metrics:
            vals = [r[m] for r in recs if m in r]
            if vals:
                agg[key][m] = (float(np.mean(vals)), _ci95(vals))
    return agg


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _bar_group(
    ax: plt.Axes,
    scenarios: list[int],
    method_data: dict[str, list[tuple[float, float]]],  # method → [(mean, ci), ...]
    ylabel: str,
    title: str,
    ymin: float = 0,
) -> None:
    """Grouped bar chart: x = density scenario, grouped bars = methods."""
    n_groups  = len(scenarios)
    n_methods = len(METHOD_ORDER)
    width     = 0.18
    x         = np.arange(n_groups)

    for i, method in enumerate(METHOD_ORDER):
        if method not in method_data:
            continue
        means = [method_data[method][j][0] for j in range(n_groups)]
        cis   = [method_data[method][j][1] for j in range(n_groups)]
        offset = (i - n_methods / 2 + 0.5) * width
        ax.bar(
            x + offset, means, width,
            yerr=cis, capsize=4,
            label=METHOD_LABELS[method],
            color=COLOURS[method],
            edgecolor="white", linewidth=0.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{s} users" for s in scenarios])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(bottom=ymin)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")


# ---------------------------------------------------------------------------
# Individual figures
# ---------------------------------------------------------------------------

def _fig_throughput(agg, scenarios, out_dir):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    data = {
        m: [(agg.get((m, s), {}).get("mean_throughput_mbps", (0, 0))) for s in scenarios]
        for m in METHOD_ORDER
    }
    _bar_group(ax, scenarios, data, "Throughput (Mbps)",
               "Aggregated Throughput by Method and User Density")
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_throughput.png", dpi=130)
    plt.close(fig)


def _fig_latency(agg, scenarios, out_dir):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    data = {
        m: [(agg.get((m, s), {}).get("mean_delay_ms", (0, 0))) for s in scenarios]
        for m in METHOD_ORDER
    }
    _bar_group(ax, scenarios, data, "End-to-End Latency (ms)",
               "Latency by Method and User Density")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_latency.png", dpi=130)
    plt.close(fig)


def _fig_fairness(agg, scenarios, out_dir):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    data = {
        m: [(agg.get((m, s), {}).get("mean_fairness", (0, 0))) for s in scenarios]
        for m in METHOD_ORDER
    }
    _bar_group(ax, scenarios, data, "Jain's Fairness Index",
               "Fairness by Method and User Density", ymin=0)
    ax.set_ylim(0, 1.15)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_fairness.png", dpi=130)
    plt.close(fig)


def _fig_packet_loss(agg, scenarios, out_dir):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    data = {
        m: [(agg.get((m, s), {}).get("mean_interference_dbm", (0, 0))) for s in scenarios]
        for m in METHOD_ORDER
    }
    _bar_group(ax, scenarios, data, "Mean Interference (dBm)",
               "Interference by Method and User Density")
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_interference.png", dpi=130)
    plt.close(fig)


def _fig_reward(agg, scenarios, out_dir):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    data = {
        m: [(agg.get((m, s), {}).get("mean_reward", (0, 0))) for s in scenarios]
        for m in METHOD_ORDER
    }
    _bar_group(ax, scenarios, data, "Mean Cumulative Reward",
               "Reward by Method and User Density")
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_reward.png", dpi=130)
    plt.close(fig)


def _fig_combined(agg, scenarios, out_dir):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("Sweep Results — PPO / DQN vs Baselines", fontsize=13)

    specs = [
        (axes[0, 0], "mean_throughput_mbps", "Throughput (Mbps)",      "Throughput"),
        (axes[0, 1], "mean_delay_ms",         "Latency (ms)",           "Latency"),
        (axes[0, 2], "mean_fairness",          "Jain's Fairness Index",  "Fairness"),
        (axes[1, 0], "mean_reward",            "Mean Reward",            "Reward"),
        (axes[1, 1], "mean_interference_dbm",  "Interference (dBm)",     "Interference"),
    ]

    for ax, metric, ylabel, title in specs:
        data = {
            m: [(agg.get((m, s), {}).get(metric, (0, 0))) for s in scenarios]
            for m in METHOD_ORDER
        }
        _bar_group(ax, scenarios, data, ylabel, title)
        if metric == "mean_fairness":
            ax.set_ylim(0, 1.15)

    # Legend in the last panel
    axes[1, 2].axis("off")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLOURS[m], label=METHOD_LABELS[m])
        for m in METHOD_ORDER
    ]
    axes[1, 2].legend(handles=handles, loc="center", fontsize=11, title="Method", title_fontsize=12)

    fig.tight_layout()
    fig.savefig(out_dir / "fig6_combined.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Learning curves from sweep log
# ---------------------------------------------------------------------------

def _rolling_mean(values: list[float], window: int = 10) -> np.ndarray:
    out = np.full(len(values), np.nan)
    for i in range(len(values)):
        start = max(0, i - window + 1)
        out[i] = float(np.mean(values[start : i + 1]))
    return out


def _plot_learning_curves(out_dir: Path, window: int = 10) -> None:
    import re
    sweep_log = _ROOT / "experiments" / "sweep_ppo.log"
    if not sweep_log.exists():
        print("[plot] No sweep_ppo.log found — skipping learning curves.")
        return

    text = sweep_log.read_text()
    runs = re.findall(
        r"ppo\s+aps=\d+\s+seed=(\d+)\s+users=\d+.*?"
        r"((?:episode=\d+.*?\n)+)"
        r"Model saved",
        text, re.DOTALL,
    )
    seed_data: dict[int, list[float]] = {}
    for seed_str, ep_block in runs:
        seed = int(seed_str)
        returns = [float(m) for m in re.findall(r"return=([\d.]+)", ep_block)]
        seed_data[seed] = returns

    if not seed_data:
        print("[plot] Could not parse episodes from sweep log — skipping learning curves.")
        return

    seed_colors = {1: "#E53935", 2: "#43A047", 3: "#1E88E5"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "PPO Learning Curves — 100-user scenario, 6 APs, "
        "\u03b1=0.2 \u03b2=0.2 \u03b3=0.6 (interference dominant)",
        fontsize=12,
    )

    ax_raw  = axes[0]
    ax_roll = axes[1]
    ax_raw.set_title("Episode Return (raw)", fontsize=11)
    ax_raw.set_xlabel("Episode"); ax_raw.set_ylabel("Return")
    ax_roll.set_title(f"Episode Return ({window}-ep rolling mean)", fontsize=11)
    ax_roll.set_xlabel("Episode"); ax_roll.set_ylabel("Return")

    all_rolled: list[np.ndarray] = []
    for seed, returns in sorted(seed_data.items()):
        color = seed_colors.get(seed, "black")
        eps   = list(range(len(returns)))
        ax_raw.plot(eps, returns, alpha=0.35, linewidth=0.8, color=color, label=f"Seed {seed}")
        rolled = _rolling_mean(returns, window)
        ax_roll.plot(eps, rolled, linewidth=2.0, color=color, label=f"Seed {seed}")
        all_rolled.append(rolled)

    if len(all_rolled) > 1:
        min_len   = min(len(r) for r in all_rolled)
        arr       = np.array([r[:min_len] for r in all_rolled])
        mean_c    = np.nanmean(arr, axis=0)
        std_c     = np.nanstd(arr,  axis=0)
        eps       = list(range(min_len))
        ax_roll.plot(eps, mean_c, color="black", linewidth=2.5,
                     linestyle="--", label="Mean (all seeds)", zorder=5)
        ax_roll.fill_between(eps, mean_c - std_c, mean_c + std_c,
                             alpha=0.15, color="black")

    for ax in axes:
        ax.legend(fontsize=9)
        ax.yaxis.grid(True, alpha=0.3)
        ax.set_axisbelow(True)

    fig.tight_layout()
    out_path = out_dir / "learning_curves.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] Saved → {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@dataclass
class Args:
    models_dir:   str            = "experiments/models"        # Directory to search for .pt checkpoints
    out_dir:      str            = "experiments/results/plots" # Output directory for figures and summary JSON
    num_episodes: int            = 5                           # Evaluation episodes per checkpoint
    scenarios:    Optional[list[int]] = None                   # Station counts to include in plots; defaults to all discovered
    dry_run:      bool           = False                       # Discover checkpoints and print what would be evaluated, then exit


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = tyro.cli(Args)

    models_dir = _ROOT / args.models_dir
    out_dir    = _ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")

    # ------------------------------------------------------------------ #
    # Discover                                                            #
    # ------------------------------------------------------------------ #
    if not models_dir.exists():
        print(f"[plot] Models directory not found: {models_dir}")
        sys.exit(1)

    checkpoints = _discover_checkpoints(models_dir)
    if not checkpoints:
        print(f"[plot] No .pt checkpoints found under {models_dir}")
        sys.exit(1)

    print(f"[plot] Found {len(checkpoints)} checkpoint(s) under {models_dir}")
    for c in checkpoints:
        print(f"  {c['algo']:3}  aps={c['num_aps']}  stas={c['num_stas']}  seed={c['seed']}  {c['path'].name}")

    if args.dry_run:
        print("[plot] --dry-run: exiting without evaluation.")
        return

    # ------------------------------------------------------------------ #
    # Evaluate                                                            #
    # ------------------------------------------------------------------ #
    # flat list of records: {algo, num_stas, method, metric...}
    records: list[dict] = []

    for i, ck in enumerate(checkpoints, 1):
        tag = f"{ck['algo']} aps={ck['num_aps']} stas={ck['num_stas']} seed={ck['seed']}"
        print(f"\n[plot] [{i}/{len(checkpoints)}] evaluating {tag} ...")
        try:
            eval_results = _eval_checkpoint(ck, args.num_episodes, device)
        except Exception as exc:
            print(f"  WARNING: evaluation failed — {exc}")
            continue

        for method, res in eval_results.items():
            records.append({
                "algo":     ck["algo"],
                "num_aps":  ck["num_aps"],
                "num_stas": ck["num_stas"],
                "seed":     ck["seed"],
                "method":   method,
                **{k: v for k, v in res.items() if k != "episode_rewards"},
            })
            print(
                f"  {method:<12} reward={res['mean_reward']:+.3f}"
                f"  tp={res['mean_throughput_mbps']:.1f}Mbps"
                f"  fair={res['mean_fairness']:.3f}"
            )

    if not records:
        print("[plot] No evaluation results — nothing to plot.")
        sys.exit(1)

    # ------------------------------------------------------------------ #
    # Aggregate                                                           #
    # ------------------------------------------------------------------ #
    agg = _aggregate(records)

    all_scenarios = sorted({r["num_stas"] for r in records})
    if args.scenarios:
        scenarios = [s for s in args.scenarios if s in all_scenarios]
    else:
        scenarios = all_scenarios

    if not scenarios:
        print(f"[plot] No matching scenarios found. Available: {all_scenarios}")
        sys.exit(1)

    # Print summary table
    metrics_display = [
        ("mean_throughput_mbps",  "Throughput (Mbps)"),
        ("mean_delay_ms",         "Latency (ms)"),
        ("mean_fairness",         "Fairness"),
        ("mean_reward",           "Reward"),
    ]
    print(f"\n{'='*72}")
    print(f"  {'Method':<14}", end="")
    for s in scenarios:
        print(f"  {s} users".rjust(16), end="")
    print()
    for metric, label in metrics_display:
        print(f"\n  {label}")
        for method in METHOD_ORDER:
            print(f"    {METHOD_LABELS[method]:<14}", end="")
            for s in scenarios:
                val = agg.get((method, s), {}).get(metric, (float("nan"), 0))
                print(f"  {val[0]:>6.2f} ±{val[1]:>5.2f}", end="")
            print()
    print(f"{'='*72}\n")

    # ------------------------------------------------------------------ #
    # Figures                                                             #
    # ------------------------------------------------------------------ #
    _fig_throughput(agg, scenarios, out_dir)
    _fig_latency(agg, scenarios, out_dir)
    _fig_fairness(agg, scenarios, out_dir)
    _fig_packet_loss(agg, scenarios, out_dir)
    _fig_reward(agg, scenarios, out_dir)
    _fig_combined(agg, scenarios, out_dir)

    # Learning curves (if sweep log exists)
    _plot_learning_curves(out_dir)

    figs = list(out_dir.glob("*.png"))
    print(f"[plot] Saved {len(figs)} figure(s) to {out_dir}")

    # ------------------------------------------------------------------ #
    # JSON summary                                                        #
    # ------------------------------------------------------------------ #
    summary = {
        "generated_at": int(time.time()),
        "num_checkpoints_evaluated": len(checkpoints),
        "num_episodes_per_checkpoint": args.num_episodes,
        "scenarios": scenarios,
        "aggregated": {
            f"{method}__{stas}sta": {
                m: {"mean": v[0], "ci95": v[1]}
                for m, v in metrics.items()
            }
            for (method, stas), metrics in agg.items()
        },
        "raw_records": records,
    }
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"[plot] Summary JSON → {summary_path}")


if __name__ == "__main__":
    main()
