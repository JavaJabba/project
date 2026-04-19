"""
scripts/make_plots.py — generate paper-style figures from saved evaluation JSONs.

Use this after running evaluate.py.  Reads the eval_*.json files it produces
and renders figures without re-running NS-3 or loading any checkpoints.

  fig1_baseline_comparison.png  — throughput, latency, fairness, interference bar
                                  charts (PPO + DQN vs fixed_same_ch + random)
  fig2_learning_curves.png      — training return curves read from TensorBoard logs
                                  (per-seed + rolling mean, PPO vs DQN)
  fig3_paper_metrics.png        — throughput + Jain's fairness side-by-side (paper
                                  Fig 2 / Fig 6 style, constrained-experiment note)

Usage:
    python3 scripts/make_plots.py
    python3 scripts/make_plots.py --results-dir experiments/results --out-dir experiments/results/plots
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tyro

_ROOT = Path(__file__).parents[1]

# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------
COLOURS = {
    "PPO":           "#2196F3",
    "DQN":           "#4CAF50",
    "fixed_same_ch": "#F44336",
    "obsspd":        "#9C27B0",
    "random":        "#FF9800",
}
METHOD_ORDER  = ["PPO", "DQN", "fixed_same_ch", "obsspd", "random"]
METHOD_LABELS = {
    "PPO":           "PPO",
    "DQN":           "DQN",
    "fixed_same_ch": "Fixed same-ch",
    "obsspd":        "OBSS/PD (802.11ax)",
    "random":        "Random",
}
SEED_COLORS = {1: "#E53935", 2: "#43A047", 3: "#1E88E5"}
WINDOW = 10


# ---------------------------------------------------------------------------
# Load evaluation JSONs
# ---------------------------------------------------------------------------

def load_eval_records(results_dir: Path) -> list[dict]:
    """Load all eval_*.json files, return flat list of per-algo results."""
    records = []
    for f in sorted(results_dir.glob("eval_*.json")):
        data = json.loads(f.read_text())
        algo  = data.get("algo", "unknown").upper()
        seed  = data.get("seed", 0)
        stas  = data.get("num_stas", 0)
        for method, res in data.get("results", {}).items():
            records.append({
                "algo":   algo,
                "seed":   seed,
                "stas":   stas,
                "method": method,
                "reward":       res.get("mean_reward",          float("nan")),
                "throughput":   res.get("mean_throughput_mbps", float("nan")),
                "fairness":     res.get("mean_fairness",        float("nan")),
                "interference": res.get("mean_interference_dbm",float("nan")),
                "delay_ms":     res.get("mean_delay_ms",        float("nan")),
                "episode_rewards": res.get("episode_rewards", []),
            })
    return records


def _aggregate_across_seeds(records: list[dict]) -> dict[str, dict]:
    """
    Collapse per-seed records into {method: {metric: (mean, std, n)}}.
    Uses the per-episode rewards list for accurate statistics.
    """
    buckets: dict[str, list] = defaultdict(list)
    for r in records:
        buckets[r["method"]].append(r)

    agg: dict[str, dict] = {}
    for method, recs in buckets.items():
        def _ms(key: str) -> tuple[float, float]:
            vals = [r[key] for r in recs if not np.isnan(r.get(key, float("nan")))]
            return (float(np.mean(vals)), float(np.std(vals))) if vals else (float("nan"), 0.0)
        agg[method] = {
            "reward":       _ms("reward"),
            "throughput":   _ms("throughput"),
            "fairness":     _ms("fairness"),
            "interference": _ms("interference"),
            "delay_ms":     _ms("delay_ms"),
            "n_seeds":      len(recs),
        }
    return agg


# ---------------------------------------------------------------------------
# Figure 1 — Baseline comparison
# ---------------------------------------------------------------------------

def _draw_bar_panel(
    ax: plt.Axes,
    agg: dict[str, dict],
    metric: str,
    ylabel: str,
    ymin: float | None,
    ymax: float | None,
    methods: list[str],
    show_legend: bool = True,
) -> None:
    """Draw a grouped bar chart for one metric into ax."""
    n_methods = len(methods)
    width = 0.55
    x = np.arange(1)
    for i, method in enumerate(methods):
        if method not in agg:
            continue
        mean, std = agg[method][metric]
        if np.isnan(mean):
            continue
        offset = (i - n_methods / 2 + 0.5) * (width / n_methods)
        ax.bar(
            x + offset, [mean], width / n_methods,
            yerr=[[0], [std]], capsize=5,
            label=METHOD_LABELS[method],
            color=COLOURS[method],
            edgecolor="white", linewidth=0.6,
        )
        va = "bottom" if mean >= 0 else "top"
        dy = std * 1.05 if mean >= 0 else -std * 1.05
        ax.text(x[0] + offset, mean + dy, f"{mean:.1f}",
                ha="center", va=va, fontsize=7.5)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_xticks([])
    if ymin is not None:
        ax.set_ylim(bottom=ymin)
    if ymax is not None:
        ax.set_ylim(top=ymax)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    if show_legend:
        ax.legend(fontsize=7.5)


def fig1_baseline_comparison(records: list[dict], out_dir: Path) -> None:
    """3-panel bar chart: aggregate throughput, Jain's fairness index, interference."""
    agg = _aggregate_across_seeds(records)

    panels = [
        ("throughput",   "Aggregate Throughput (Mbps)\n[T_max = 6 APs × 54 Mbps = 324 Mbps]",  0,    None),
        ("fairness",     "Jain's Fairness Index",                                               0,    1.12),
        ("interference", "Interference (norm 0–100)",                                           0,    None),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    fig.suptitle(
        "[Constrained Pilot] PPO & DQN vs Baselines — 6 APs, 16 STAs/AP (96 users), 10k timesteps (paper: 50k)\n"
        "Modified reward: α=0.2 · T/T_max + β=0.2 · Jain − γ=0.6 · I/100  |  3 seeds × 5 eval episodes",
        fontsize=10,
    )

    methods = [m for m in METHOD_ORDER if m in agg]
    for ax, (metric, ylabel, ymin, ymax) in zip(axes, panels):
        _draw_bar_panel(ax, agg, metric, ylabel, ymin, ymax, methods, show_legend=(ax is axes[0]))

    # Single shared legend on last axis
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].get_legend().remove()
    fig.legend(handles, labels, loc="lower center", ncol=len(methods),
               fontsize=8.5, bbox_to_anchor=(0.5, -0.02))

    fig.tight_layout(rect=[0, 0.06, 1, 1])
    out = out_dir / "fig1_baseline_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out}")


# ---------------------------------------------------------------------------
# Figure 3 — Paper-style: throughput + fairness (Fig 2 / Fig 6 analogue)
# ---------------------------------------------------------------------------

def fig3_paper_metrics(records: list[dict], out_dir: Path) -> None:
    """2-panel figure mirroring paper Fig 2 (throughput) and Fig 6 (fairness)."""
    agg = _aggregate_across_seeds(records)
    methods = [m for m in METHOD_ORDER if m in agg]

    fig, (ax_tp, ax_fair) = plt.subplots(1, 2, figsize=(11, 5))
    fig.suptitle(
        "[Constrained Pilot] 6 APs, 16 STAs/AP (96 users), 6 channels, 10k timesteps (paper: 50k)\n"
        "Modified reward (α=0.2, β=0.2, γ=0.6) vs paper (α=0.5, β=0.3, γ=0.2)  |  [Alauthman & Shraa, IEEE Access 2025]",
        fontsize=9.5,
    )

    _draw_bar_panel(ax_tp,   agg, "throughput", "Aggregate Throughput (Mbps)", 0, None, methods, show_legend=False)
    _draw_bar_panel(ax_fair, agg, "fairness",   "Jain's Fairness Index",       0, 1.05, methods, show_legend=False)

    ax_tp.set_title("Throughput (paper Fig 2 analogue)", fontsize=9)
    ax_fair.set_title("Jain's Fairness Index (paper Fig 6 analogue)", fontsize=9)

    # Annotate the constraint caveat
    fig.text(
        0.5, 0.01,
        "Note: paper used 3 density tiers (20/50/100 users) × 10 seeds × 50k timesteps. "
        "This pilot uses 1 density tier × 3 seeds × 10k timesteps.",
        ha="center", fontsize=7.5, color="#555555",
    )

    handles = [plt.Rectangle((0, 0), 1, 1, fc=COLOURS[m]) for m in methods]
    labels  = [METHOD_LABELS[m] for m in methods]
    fig.legend(handles, labels, loc="lower center", ncol=len(methods),
               fontsize=9, bbox_to_anchor=(0.5, 0.05))

    fig.tight_layout(rect=[0, 0.12, 1, 1])
    out = out_dir / "fig3_paper_metrics.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out}")


# ---------------------------------------------------------------------------
# Figure 2 — Learning curves read from TensorBoard logs
# ---------------------------------------------------------------------------

def _rolling(values: list[float], w: int = WINDOW) -> np.ndarray:
    out = np.full(len(values), np.nan)
    for i in range(len(values)):
        out[i] = float(np.mean(values[max(0, i - w + 1): i + 1]))
    return out


def _load_tb_runs(logs_dir: Path) -> dict[str, dict[int, list[float]]]:
    """
    Scan experiments/logs/ for tfevents files.  Directory names follow the
    pattern  {algo}__6ap__{seed}__{timestamp}.  Returns
    {algo_upper: {seed: [episodic_returns]}}
    """
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        print("[make_plots] tensorboard not installed — skipping learning curves.")
        return {}

    result: dict[str, dict[int, list[float]]] = defaultdict(dict)
    pattern = re.compile(r"^(ppo|dqn)__\d+ap__(\d+)__", re.IGNORECASE)

    for d in sorted(logs_dir.iterdir()):
        if not d.is_dir():
            continue
        m = pattern.match(d.name)
        if not m:
            continue
        algo = m.group(1).upper()
        seed = int(m.group(2))

        tf_files = sorted(d.glob("events.out.tfevents.*"))
        if not tf_files:
            continue

        try:
            ea = EventAccumulator(str(tf_files[0]), size_guidance={"scalars": 0})
            ea.Reload()
            tags = ea.Tags().get("scalars", [])
            if "charts/episodic_return" not in tags:
                continue
            events = ea.Scalars("charts/episodic_return")
            returns = [float(e.value) for e in events]
            if returns:
                result[algo][seed] = returns
        except Exception as exc:
            print(f"[make_plots] Could not read {d.name}: {exc}")

    return result


def _draw_learning_panel(
    ax: plt.Axes,
    seed_data: dict[int, list[float]],
    algo_label: str,
) -> None:
    """Draw per-seed rolling mean lines + bold mean ± std band for one algo."""
    algo_colour = COLOURS.get(algo_label, "#888888")
    all_rolled: list[np.ndarray] = []
    for seed, returns in sorted(seed_data.items()):
        seed_colour = SEED_COLORS.get(seed, "grey")
        rolled = _rolling(returns)
        ax.plot(range(len(rolled)), rolled, lw=1.5, color=seed_colour, alpha=0.7,
                label=f"Seed {seed}")
        all_rolled.append(rolled)

    if all_rolled:
        min_len = min(len(r) for r in all_rolled)
        arr = np.array([r[:min_len] for r in all_rolled])
        mean_c = np.nanmean(arr, axis=0)
        std_c  = np.nanstd(arr,  axis=0)
        ax.plot(range(min_len), mean_c, color=algo_colour, lw=2.5,
                label="Mean", zorder=5)
        ax.fill_between(range(min_len), mean_c - std_c, mean_c + std_c,
                        alpha=0.15, color=algo_colour)

    ax.set_title(f"{algo_label} — {WINDOW}-episode rolling return", fontsize=10)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Return")
    ax.legend(fontsize=8)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)


def fig2_learning_curves(out_dir: Path) -> None:
    """Training convergence curves — PPO and DQN in separate panels (rolling mean only)."""
    logs_dir = _ROOT / "experiments" / "logs"
    algo_data = _load_tb_runs(logs_dir)

    ppo_data = algo_data.get("PPO", {})
    dqn_data = algo_data.get("DQN", {})

    if not ppo_data and not dqn_data:
        print("[make_plots] No TensorBoard logs found — skipping learning curves.")
        return

    fig, (ax_ppo, ax_dqn) = plt.subplots(1, 2, figsize=(14, 5), sharey=False)
    fig.suptitle(
        "[Constrained Pilot] Training Learning Curves — 6 APs, 16 STAs/AP (96 users), 10k timesteps (paper: 50k)\n"
        "Modified reward: α=0.2 · T/T_max + β=0.2 · Jain − γ=0.6 · I/100  |  3 seeds each",
        fontsize=10,
    )

    if ppo_data:
        _draw_learning_panel(ax_ppo, ppo_data, "PPO")
    else:
        ax_ppo.set_visible(False)

    if dqn_data:
        _draw_learning_panel(ax_dqn, dqn_data, "DQN")
    else:
        ax_dqn.set_visible(False)

    fig.tight_layout()
    out = out_dir / "fig2_learning_curves.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@dataclass
class Args:
    results_dir: str = "experiments/results"       # Directory containing eval_*.json files
    out_dir:     str = "experiments/results/plots"  # Output directory for figures


def main() -> None:
    args   = tyro.cli(Args)
    res_dir = _ROOT / args.results_dir
    out_dir = _ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    records = load_eval_records(res_dir)
    if not records:
        print(f"[make_plots] No eval_*.json files found under {res_dir}. Exiting.")
        sys.exit(1)

    algos   = sorted({r["algo"] for r in records})
    methods = sorted({r["method"] for r in records})
    seeds   = sorted({r["seed"]   for r in records})
    print(f"Loaded {len(records)} records from {res_dir}")
    print(f"  algos={algos}  methods={methods}  seeds={seeds}")

    # Print summary
    agg = _aggregate_across_seeds(records)
    print(f"\n{'Method':<16}  {'Reward':>8}  {'Thput(Mbps)':>12}  {'Latency(ms)':>12}  {'Fairness':>9}  {'Interf':>8}")
    print("-" * 74)
    for m in METHOD_ORDER:
        if m not in agg:
            continue
        a = agg[m]
        print(f"  {METHOD_LABELS[m]:<14}  {a['reward'][0]:>+7.2f}  "
              f"{a['throughput'][0]:>12.1f}  {a['delay_ms'][0]:>12.1f}  "
              f"{a['fairness'][0]:>9.3f}  {a['interference'][0]:>8.1f}")
    print()

    fig1_baseline_comparison(records, out_dir)
    fig2_learning_curves(out_dir)
    fig3_paper_metrics(records, out_dir)
    print("Done.")


if __name__ == "__main__":
    main()
