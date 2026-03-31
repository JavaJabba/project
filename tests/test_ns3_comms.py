"""
tests/test_ns3_comms.py — pipe protocol smoke test (test-comms binary).
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from python.environments.ns3_bridge import NS3Bridge

NUM_APS = 6
NUM_STEPS = 5
ACTION = [11] * NUM_APS
REQUIRED_FIELDS = {
    "step", "interference", "queue", "delay", "cqi",
    "throughput", "per_ap_throughput", "packet_loss", "done",
}
ARRAY_FIELDS = ("interference", "queue", "delay", "cqi", "per_ap_throughput")


def test_ns3_comms() -> None:
    bridge = NS3Bridge(binary="test-comms", num_aps=NUM_APS, steps=NUM_STEPS)
    all_obs = [bridge.start()]
    for _ in range(NUM_STEPS):
        all_obs.append(bridge.step(ACTION))
    bridge.close()

    obs0 = all_obs[0]
    # Initial observation: all required fields, step=0, done=False, correct array lengths
    assert REQUIRED_FIELDS.issubset(obs0.keys())
    assert obs0["step"] == 0
    assert obs0["done"] is False
    assert all(len(obs0[f]) == NUM_APS for f in ARRAY_FIELDS)

    # Step protocol: counter increments, done=True only at last step
    for i, obs in enumerate(all_obs):
        assert obs["step"] == i, f"obs[{i}] step counter = {obs['step']}"
    assert all(obs["done"] is False for obs in all_obs[:-1])
    assert all_obs[-1]["done"] is True

    # test-comms generates monotonically increasing throughput
    tps = [obs["throughput"] for obs in all_obs]
    assert all(b > a for a, b in zip(tps, tps[1:]))

    # Clean shutdown
    assert bridge._process is None


def test_ns3_comms_pytest() -> None:
    test_ns3_comms()


if __name__ == "__main__":
    test_ns3_comms()
