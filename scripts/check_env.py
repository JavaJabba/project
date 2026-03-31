"""
scripts/check_env.py

Gate script: runs Gymnasium check_env against WifiSpectrumEnv and exits non-zero
if any warnings or errors are raised.  Must pass before training begins.

Usage:
    python3 scripts/check_env.py
    python3 scripts/check_env.py --num-aps 6 --num-stas 5 --steps 8
"""

from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import tyro

# Ensure project root is on the path when run from any directory
_ROOT = Path(__file__).parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from gymnasium.utils.env_checker import check_env

from python.environments.wifi_spectrum_env import WifiSpectrumEnv


@dataclass
class Args:
    num_aps:     int = 6    # Number of APs (4-8)
    num_stas:    int = 16   # STAs per AP
    steps:       int = 100  # Steps per episode
    decision_ms: int = 100  # Decision interval (ms)
    seed:        int = 1    # RNG seed


def main() -> None:
    args = tyro.cli(Args)

    print(
        f"Running Gymnasium check_env  "
        f"num_aps={args.num_aps}  num_stas={args.num_stas}  "
        f"steps={args.steps}  decision_ms={args.decision_ms}  seed={args.seed}"
    )

    env = WifiSpectrumEnv(
        num_aps     = args.num_aps,
        num_stas    = args.num_stas,
        steps       = args.steps,
        decision_ms = args.decision_ms,
        seed        = args.seed,
    )

    # Gymnasium's native check_env emits a render-mode warning for any env
    # instantiated directly (not via gymnasium.make).  That is a known false
    # positive for custom envs and is safe to ignore.
    _IGNORED = frozenset([
        "Not able to test alternative render modes due to the environment not having a spec.",
    ])

    caught: list[str] = []

    def _capture(message, category, *_, **__):
        msg_str = str(message)
        if any(ignored in msg_str for ignored in _IGNORED):
            return
        caught.append(f"{category.__name__}: {msg_str}")

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = _capture 
        try:
            check_env(env)
        finally:
            env.close()

    if caught:
        print("\ncheck_env WARNINGS / ERRORS:")
        for w in caught:
            print(f"  {w}")
        sys.exit(1)

    print("check_env PASSED — no warnings or errors.")


if __name__ == "__main__":
    main()
