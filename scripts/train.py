"""
scripts/train.py — single entry point for training any RL agent.

Delegates to the appropriate agent module after injecting the project root onto
sys.path, so this script works correctly when run from any directory.

Usage:
    python3 scripts/train.py ppo
    python3 scripts/train.py ppo --num-aps 6 --num-stas 50 --seed 3
    python3 scripts/train.py dqn --num-aps 4 --num-stas 20 --total-timesteps 50000

Any flags after the algorithm name are forwarded verbatim to the agent module
and parsed by its own tyro CLI.  Run with --help to see all options:
    python3 scripts/train.py ppo --help
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).parents[1]

AGENTS = {"ppo", "dqn"}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        W     = 80
        algos = ", ".join(sorted(AGENTS))
        title = " arguments "
        hdr   = f"╭─{title}{'─' * (W - len(title) - 3)}╮"
        sep   = f"╰{'─' * (W - 2)}╯"

        def row(left: str, right: str) -> str:
            content = f" {left:<18}{right}"
            return f"│{content}{' ' * (W - 2 - len(content))}│"

        print(f"usage: train.py <algorithm> [agent-args...]\n")
        print(hdr)
        print(row("-h, --help",       "show this help message and exit"))
        print(row("algorithm",        f"Algorithm to train: {algos}"))
        print(row("[agent-args...]",  "Forwarded verbatim to the chosen agent module."))
        print(row("",                 "Run  train.py <algo> --help  for full agent options."))
        print(sep)
        sys.exit(0)

    algo = sys.argv[1].lower()
    if algo not in AGENTS:
        print(f"Unknown algorithm '{algo}'. Choose from: {', '.join(sorted(AGENTS))}")
        sys.exit(1)

    agent_args = sys.argv[2:]
    cmd = [sys.executable, "-m", f"python.agents.{algo}"] + agent_args
    result = subprocess.run(cmd, cwd=str(_ROOT))
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
