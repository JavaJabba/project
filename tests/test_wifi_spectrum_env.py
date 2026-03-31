"""
tests/test_wifi_spectrum_env.py — NS-3 802.11ax integration tests.

Session-scoped fixtures (conftest.py) launch NS-3 once per variant:
  obs_sep      : ACTION_SEPARATE,   seed=1  (primary)
  obs_coch     : ACTION_CO_CHANNEL, seed=1  (interference reference)
  obs_sep_dup  : ACTION_SEPARATE,   seed=1  (reproducibility duplicate)
  obs_sep_seed_b : ACTION_SEPARATE, seed=42 (seed-diversity check)
"""

from __future__ import annotations

import math

from conftest import (
    ACTION_CO_CHANNEL,
    ACTION_SEPARATE,
    ARRAY_FIELDS,
    NUM_APS,
    NUM_STEPS,
    REQUIRED_FIELDS,
    SEED_A,
    SEED_B,
)


def test_initial_obs(obs_sep: list[dict]) -> None:
    obs = obs_sep[0]
    assert REQUIRED_FIELDS.issubset(obs.keys())
    assert obs["step"] == 0
    assert obs["done"] is False
    assert all(len(obs[f]) == NUM_APS for f in ARRAY_FIELDS)


def test_step_protocol(obs_sep: list[dict]) -> None:
    assert len(obs_sep) == NUM_STEPS + 1
    for i, obs in enumerate(obs_sep):
        assert obs["step"] == i, f"obs[{i}] step={obs['step']}"
    assert all(obs["done"] is False for obs in obs_sep[:-1])
    assert obs_sep[-1]["done"] is True


def test_metric_ranges(obs_sep: list[dict]) -> None:
    for obs in obs_sep[1:]:
        assert all(0.0 <= v <= 100.0 for v in obs["interference"])
        assert all(0.0 <= v <= 100.0 for v in obs["cqi"])
        assert all(0.0 < v <= 500.0 for v in obs["delay"])
        assert obs["throughput"] > 0.0
        assert math.isclose(obs["throughput"], sum(obs["per_ap_throughput"]), rel_tol=1e-4)


def test_separate_channels_zero_interference(obs_sep: list[dict]) -> None:
    for obs in obs_sep[1:]:
        assert all(v == 0.0 for v in obs["interference"]), obs["interference"]


def test_co_channel_higher_interference(obs_sep: list[dict], obs_coch: list[dict]) -> None:
    def mean_inter(obs_list: list[dict]) -> float:
        vals = [v for obs in obs_list[1:] for v in obs["interference"]]
        return sum(vals) / len(vals)
    assert mean_inter(obs_coch) > mean_inter(obs_sep)


def test_separate_throughput_at_least_co_channel(obs_sep: list[dict], obs_coch: list[dict]) -> None:
    def mean_tp(obs_list: list[dict]) -> float:
        return sum(obs["throughput"] for obs in obs_list[1:]) / NUM_STEPS
    assert mean_tp(obs_sep) >= mean_tp(obs_coch)


def test_same_seed_deterministic(obs_sep: list[dict], obs_sep_dup: list[dict]) -> None:
    for i, (a, b) in enumerate(zip(obs_sep, obs_sep_dup)):
        assert a["throughput"] == b["throughput"], f"obs[{i}] throughput differs"
        assert a["delay"]      == b["delay"],      f"obs[{i}] delay differs"


def test_different_seed_produces_different_obs(obs_sep: list[dict], obs_sep_seed_b: list[dict]) -> None:
    any_diff = any(
        obs_sep[i]["throughput"] != obs_sep_seed_b[i]["throughput"]
        or obs_sep[i]["delay"] != obs_sep_seed_b[i]["delay"]
        for i in range(1, len(obs_sep))
    )
    assert any_diff, f"Seeds {SEED_A} and {SEED_B} produced identical results"
