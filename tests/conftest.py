"""
tests/conftest.py

Shared topology constants, session helpers, and session-scoped pytest
fixtures for all wifi-spectrum NS-3 integration tests.

Session-scoped fixtures run each NS-3 process exactly ONCE per pytest
invocation, regardless of how many test functions request them.  This
keeps total wall-clock time under 60 seconds for the full suite.

Fixture graph (all session-scoped):

    build_ns3  ←── autouse, runs before any session fixture
        │
        ├─── obs_sep          : ACTION_SEPARATE,   seed=1   (primary)
        ├─── obs_coch         : ACTION_CO_CHANNEL, seed=1   (interference ref)
        ├─── obs_sep_dup      : ACTION_SEPARATE,   seed=1   (reproducibility)
        └─── obs_sep_seed_b   : ACTION_SEPARATE,   seed=42  (seed-diversity)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.environments.ns3_bridge import NS3Bridge  # noqa: E402

# ---------------------------------------------------------------------------
# NS-3 paths
# ---------------------------------------------------------------------------
NS3_DIR    = ROOT / "ns-3-dev"
NS3_BINARY = NS3_DIR / "build" / "scratch" / "wifi-spectrum" / "wifi-spectrum-env"

# ---------------------------------------------------------------------------
# Topology constants — shared by every test file in tests/
# ---------------------------------------------------------------------------
NUM_APS     = 4       # minimum that demonstrates inter-BSS interference
STAS_PER_AP = 2       # offered load: 2 × 4 Mbps = 8 Mbps per BSS
NUM_STEPS   = 4       # enough to observe steady-state behaviour
DECISION_MS = 200     # 200 ms per step → 800 ms total simulated time

SEED_A = 1
SEED_B = 42

# Separate-channel action: APs on ch 36/40/44/48 (indices 11/12/13/14) —
# four adjacent non-overlapping 20 MHz 5 GHz channels.
ACTION_SEPARATE   = [11, 12, 13, 14]
# Co-channel action: all APs on ch 36 (index 11)
ACTION_CO_CHANNEL = [11, 11, 11, 11]

REQUIRED_FIELDS = {
    "step", "interference", "queue", "delay", "cqi",
    "throughput", "per_ap_throughput", "packet_loss", "done",
}
ARRAY_FIELDS = ["interference", "queue", "delay", "cqi", "per_ap_throughput"]


# ---------------------------------------------------------------------------
# Internal session runner — not a fixture, called by fixtures below
# ---------------------------------------------------------------------------
def _run_session(
    action: list[int],
    *,
    seed: int        = SEED_A,
    num_aps: int     = NUM_APS,
    num_stas: int    = STAS_PER_AP,
    steps: int       = NUM_STEPS,
    decision_ms: int = DECISION_MS,
) -> list[dict]:
    """
    Launch one NS-3 session, replay ``action`` at every step, and return
    all observations: [obs_0 (initial), obs_1, ..., obs_steps].
    """
    bridge = NS3Bridge(
        binary="wifi-spectrum-env",
        num_aps=num_aps,
        num_stas=num_stas,
        steps=steps,
        decision_ms=decision_ms,
        extra_args=[f"--seed={seed}"],
    )
    observations: list[dict] = []
    observations.append(bridge.start())
    for _ in range(steps):
        observations.append(bridge.step(action))
    bridge.close()
    return observations


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session", autouse=True)
def build_ns3() -> None:
    """Build wifi-spectrum-env once before any test in the session."""
    assert NS3_DIR.exists(), f"NS-3 directory not found: {NS3_DIR}"
    result = subprocess.run(
        ["./ns3", "build", "wifi-spectrum-env"],
        cwd=NS3_DIR,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"NS-3 build failed:\n{result.stdout}\n{result.stderr}"
    )


@pytest.fixture(scope="session")
def obs_sep(build_ns3) -> list[dict]:
    """4 APs on separate 5 GHz channels, seed 1 — primary session."""
    return _run_session(ACTION_SEPARATE, seed=SEED_A)


@pytest.fixture(scope="session")
def obs_coch(build_ns3) -> list[dict]:
    """4 APs all on ch 36, seed 1 — co-channel interference reference."""
    return _run_session(ACTION_CO_CHANNEL, seed=SEED_A)


@pytest.fixture(scope="session")
def obs_sep_dup(build_ns3) -> list[dict]:
    """Second independent run with identical parameters to obs_sep.

    Used to verify that the same seed produces bit-identical output.
    Must be a *separate* NS-3 process (not the same fixture) so the
    comparison is meaningful.
    """
    return _run_session(ACTION_SEPARATE, seed=SEED_A)


@pytest.fixture(scope="session")
def obs_sep_seed_b(build_ns3) -> list[dict]:
    """Separate channels, seed 42 — used for seed-diversity checks."""
    return _run_session(ACTION_SEPARATE, seed=SEED_B)
