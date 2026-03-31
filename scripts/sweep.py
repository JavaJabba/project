"""
scripts/sweep.py — full experimental protocol for the project.

Runs algorithms × station scenarios × seeds, matching the paper's experimental
matrix (Alauthman & Shraa, IEEE Access 2025):

    6 APs, three density scenarios:
        (1) low-density    — 20 users  (~3 STAs/AP)
        (2) moderate-density — 50 users (~8 STAs/AP)
        (3) high-density   — 100 users  (capped at 8 STAs/AP)

Full sweep (default): 2 algos × 3 scenarios × 10 seeds = 60 runs

Results land in:
    experiments/logs/<run_name>/      ← TensorBoard
    experiments/models/<run_name>/    ← saved checkpoints

Usage:
    # Full paper sweep (both algorithms)
    python3 scripts/sweep.py ppo dqn

    # Quick smoke test: 1 scenario, 2 seeds
    python3 scripts/sweep.py ppo --scenarios 50 --seeds 1 2

    # Override AP count if needed (non-paper experiment)
    python3 scripts/sweep.py ppo --aps 4 --scenarios 20 50 100
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_ROOT = Path(__file__).parents[1]

# Project spec defaults (Alauthman & Shraa, IEEE Access 2025)
DEFAULT_SEEDS     = list(range(1, 11))   # seeds 1-10
DEFAULT_AP_COUNTS = [6]                  # 6 APs on 6 channels: random policy causes collisions
                                         # 98.5% of the time; agent must learn to spread them
DEFAULT_SCENARIOS = [20, 50, 100]        # low / moderate / high density
AGENTS            = {"ppo", "dqn"}


def _print_help() -> None:
    algos = ", ".join(sorted(AGENTS))
    W     = 80
    title = " options "
    hdr   = f"╭─{title}{'─' * (W - len(title) - 3)}╮"
    sep   = f"╰{'─' * (W - 2)}╯"
    L     = 26   # left-column width

    def row(left: str, right: str) -> str:
        content = f" {left:<{L}}{right}"
        pad = W - 2 - len(content)
        return f"│{content}{' ' * max(0, pad)}│"

    def cont(right: str) -> str:
        """Continuation line — blank left column."""
        return row("", right)

    print(f"usage: sweep.py [{algos}] [OPTIONS] [extra agent flags...]\n")
    print(
        "Run a grid of training experiments across all combinations of\n"
        "algorithms, AP counts, density scenarios, and random seeds.\n\n"
        "Unrecognised flags are forwarded verbatim to the agent module\n"
        "(e.g. --steps 50).  Run  train.py <algo> --help  for agent options.\n"
    )
    print(hdr)
    print(row("-h, --help",            "show this help message and exit"))
    print(row(f"{algos}",              "Algorithm(s) to train (one or both, required)"))
    print(row("--aps A [A ...]",       f"AP count(s) — paper uses 6; override for non-paper"))
    print(cont(                         f"experiments (default: {DEFAULT_AP_COUNTS})"))
    print(row("--seeds S [S ...]",     f"Random seeds (default: 1–{DEFAULT_SEEDS[-1]})"))
    print(row("--scenarios N [N ...]", f"Total users per scenario; divided by num_aps"))
    print(cont(                         f"to get STAs/AP (default: {DEFAULT_SCENARIOS})"))
    print(row("--dry-run",             "Print commands without running them (default: False)"))
    print(row("--workers N",           "Parallel worker processes; use os.cpu_count() to"))
    print(cont(                         "saturate all cores (default: 1 = sequential)"))
    print(row("--total-timesteps T",   "Total env steps per run forwarded to the agent"))
    print(cont(                         "(default: 10_000)"))
    print(row("--max-stas-per-ap M",   "Hard cap on per-AP station count; lower to limit"))
    print(cont(                         "run time for non-paper AP counts (default: 25)"))
    print(sep)


def parse_args() -> tuple[list[str], list[int], list[int], list[int], list[str], bool]:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        _print_help()
        sys.exit(0)

    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("algorithms",  nargs="+", choices=sorted(AGENTS), metavar="{dqn,ppo}")
    p.add_argument("--aps",       nargs="+", type=int, default=DEFAULT_AP_COUNTS, metavar="A")
    p.add_argument("--seeds",     nargs="+", type=int, default=DEFAULT_SEEDS,     metavar="S")
    p.add_argument("--scenarios", nargs="+", type=int, default=DEFAULT_SCENARIOS, metavar="N")
    p.add_argument("--dry-run",   action="store_true")
    p.add_argument("--workers",   type=int, default=1, metavar="N")
    p.add_argument("--total-timesteps", type=int, default=10_000, metavar="T")
    p.add_argument("--max-stas-per-ap", type=int, default=25, metavar="M")

    # Capture any extra flags to forward verbatim to the agent (e.g. --steps 100)
    known, extra = p.parse_known_args()
    return known.algorithms, known.aps, known.seeds, known.scenarios, extra, known.dry_run, known.workers, known.total_timesteps, known.max_stas_per_ap


def run_one(
    algo: str,
    num_aps: int,
    seed: int,
    total_users: int,
    extra: list[str],
    dry_run: bool,
    max_stas_per_ap: int = 8,
    *,
    capture: bool = False,
) -> tuple[bool, str]:
    """Run a single (algo, num_aps, seed, scenario) combination.

    Returns ``(success, output)`` where *output* is the captured combined
    stdout+stderr string (non-empty only when *capture=True*).

    total_users is the paper-level station count (20/50/100).  It is divided
    by num_aps to obtain the per-AP station count that WifiSpectrumEnv expects.
    Minimum 1 stas/AP is enforced; capped at max_stas_per_ap (default 25,
    effectively uncapped for all paper scenarios).
    """
    stas_per_ap = min(max(1, total_users // num_aps), max_stas_per_ap)

    # Inject PPO-specific rollout hyperparms:
    #   --num-steps=100      → 10000/100 = 100 gradient updates per run (was 20)
    #   --num-minibatches=4  → minibatch_size = 100/4 = 25 (PPO spec minimum)
    # DQN updates every step after warm-up so it doesn't use num_steps.
    algo_extra: list[str] = []
    if algo == "ppo":
        if not any(a.startswith("--num-steps") for a in extra):
            algo_extra += ["--num-steps=100"]
        if not any(a.startswith("--num-minibatches") for a in extra):
            algo_extra += ["--num-minibatches=4"]

    cmd = [
        sys.executable, "-m", f"python.agents.{algo}",
        f"--num-aps={num_aps}",
        f"--seed={seed}",
        f"--num-stas={stas_per_ap}",
        f"--exp-name={algo}",
    ] + extra + algo_extra

    label = f"{algo}  aps={num_aps}  seed={seed}  users={total_users} ({stas_per_ap}/AP)"
    if extra:
        label += f"  extra={extra}"

    header = f"\n{'='*60}\n  {label}\n{'='*60}\n"

    if dry_run:
        line = f"[DRY RUN] {' '.join(cmd)}"
        if not capture:
            print(line)
        return True, line + "\n"

    # Pin each worker to 1 thread — prevents PyTorch's default thread pool
    # from spawning os.cpu_count() threads per process, which causes massive
    # CPU oversubscription when N workers run in parallel.
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS":     "1",
        "MKL_NUM_THREADS":     "1",
        "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    })

    t0 = time.time()
    if capture:
        # Stream to a per-run log file so progress is visible via `tail -f`
        # while still buffering for atomic stdout print when the run finishes.
        run_label = f"{algo}_{num_aps}ap_seed{seed}_{total_users}users"
        live_log = _ROOT / "experiments" / "logs" / run_label / "run.log"
        live_log.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        with live_log.open("w", buffering=1) as lf:
            proc = subprocess.Popen(
                cmd, cwd=str(_ROOT), env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            for line in proc.stdout:
                lines.append(line)
                lf.write(line)
                lf.flush()
            proc.wait()
        elapsed = time.time() - t0
        status = "OK" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
        output = header + "".join(lines) + f"  → {status}  ({elapsed:.1f}s)\n"
        return proc.returncode == 0, output
    else:
        print(header, flush=True)
        result = subprocess.run(cmd, cwd=str(_ROOT), env=env)
        elapsed = time.time() - t0
        status = "OK" if result.returncode == 0 else f"FAILED (exit {result.returncode})"
        print(f"  → {status}  ({elapsed:.1f}s)")
        return result.returncode == 0, ""


def main() -> None:
    algorithms, ap_counts, seeds, scenarios, extra, dry_run, workers, total_timesteps, max_stas_per_ap = parse_args()

    # Inject --total-timesteps into agent args if not already specified by caller.
    if not any(a.startswith("--total-timesteps") for a in extra):
        extra = [f"--total-timesteps={total_timesteps}"] + extra

    tasks = [
        (algo, num_aps, seed, total_users)
        for algo in algorithms
        for num_aps in ap_counts
        for total_users in scenarios
        for seed in seeds
    ]
    total  = len(tasks)
    passed = 0
    failed: list[str] = []

    print(f"Sweep: {len(algorithms)} algo(s) × {len(ap_counts)} AP config(s) × {len(scenarios)} scenario(s) × {len(seeds)} seed(s) = {total} runs")
    print(f"Algorithms : {algorithms}")
    print(f"AP counts  : {ap_counts}  {'(paper default)' if ap_counts == [6] else '(non-paper override)'}")
    print(f"Seeds      : {seeds}")
    print(f"Scenarios  : {scenarios} total users")
    print(f"Workers    : {workers} (of {os.cpu_count()} available)")
    print(f"Timesteps  : {total_timesteps} per run")
    print(f"Max STAs/AP: {max_stas_per_ap}")
    if extra:
        print(f"Extra args : {extra}")

    if workers == 1:
        # Sequential — output streams directly to stdout in real time
        for algo, num_aps, seed, total_users in tasks:
            ok, _ = run_one(algo, num_aps, seed, total_users, extra, dry_run, max_stas_per_ap)
            if ok:
                passed += 1
            else:
                stas_per_ap = min(max(1, total_users // num_aps), max_stas_per_ap)
                failed.append(f"{algo} aps={num_aps} seed={seed} users={total_users} ({stas_per_ap}/AP)")
    else:
        # Parallel — each worker captures its own output; main thread prints atomically
        with ProcessPoolExecutor(max_workers=workers) as pool:
            future_to_task = {
                pool.submit(run_one, algo, num_aps, seed, total_users, extra, dry_run, max_stas_per_ap, capture=True):
                (algo, num_aps, seed, total_users)
                for (algo, num_aps, seed, total_users) in tasks
            }
            done = 0
            for fut in as_completed(future_to_task):
                algo, num_aps, seed, total_users = future_to_task[fut]
                done += 1
                try:
                    ok, output = fut.result()
                except Exception as exc:  # noqa: BLE001
                    ok = False
                    stas_per_ap = min(max(1, total_users // num_aps), max_stas_per_ap)
                    output = (
                        f"\n{'='*60}\n"
                        f"  {algo}  aps={num_aps}  seed={seed}  users={total_users} ({stas_per_ap}/AP)\n"
                        f"{'='*60}\n  ERROR: {exc}\n"
                    )
                print(output, end="", flush=True)
                print(f"  Progress: {done}/{total} complete", flush=True)
                if ok:
                    passed += 1
                else:
                    stas_per_ap = max(1, total_users // num_aps)
                    failed.append(f"{algo} aps={num_aps} seed={seed} users={total_users} ({stas_per_ap}/AP)")

    print(f"\n{'='*60}")
    print(f"Sweep complete: {passed}/{total} runs succeeded.")
    if failed:
        print("Failed runs:")
        for f in failed:
            print(f"  {f}")
        sys.exit(1)


if __name__ == "__main__":
    main()
