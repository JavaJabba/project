"""
tests/test_reward.py — pure unit tests for _calc_reward / _build_info. No NS-3 needed.

Reward formula: r = 0.5·(ΔT/T_max) + 0.3·Jain(per_ap_throughput) − 0.2·(mean_I/100)
  T_max = num_aps × 54 Mbps,  ΔT clipped to [−T_max, T_max]
  Jain guard: all-zero per_ap_throughput → fairness = 1.0
"""

from __future__ import annotations

import pytest

from python.environments.wifi_spectrum_env import WifiSpectrumEnv

N = 4
T_MAX = N * 54.0  # 216.0 Mbps


def _env(n: int = N) -> WifiSpectrumEnv:
    return WifiSpectrumEnv(num_aps=n, num_stas=1, steps=1, decision_ms=200)


def _raw(*, n: int = N, throughput: float = 0.0,
         per_ap: list[float] | None = None,
         interference: list[float] | None = None) -> dict:
    return {
        "step": 1, "done": False, "packet_loss": 0.0,
        "throughput": throughput,
        "per_ap_throughput": per_ap if per_ap is not None else [0.0] * n,
        "interference": interference if interference is not None else [0.0] * n,
        "delay": [0.0] * n, "queue": [0.0] * n, "cqi": [50.0] * n,
    }


# Boundary values — exact formula checks
def test_idle_is_0_3() -> None:
    # ΔT=0, I=0, Jain guard → fairness=1.0 → 0.5·0 + 0.3·1 - 0.2·0 = 0.3
    assert _env()._calc_reward(_raw()) == pytest.approx(0.3, rel=1e-9)


def test_max_is_0_8() -> None:
    # ΔT=T_max, Jain=1, I=0 → 0.5·1 + 0.3·1 - 0 = 0.8
    assert _env()._calc_reward(_raw(throughput=T_MAX, per_ap=[54.0] * N)) == pytest.approx(0.8, rel=1e-9)


def test_full_interference_is_0_1() -> None:
    # ΔT=0, I=100, Jain guard → 0 + 0.3 - 0.2 = 0.1
    assert _env()._calc_reward(_raw(interference=[100.0] * N)) == pytest.approx(0.1, rel=1e-9)


def test_worst_case_is_0_1() -> None:
    # Absolute reward: T=0, I=100 → 0.5·0 + 0.3·1 - 0.2·1 = 0.1
    # (Jain guard fires when all per_ap=0, returning fairness=1.0)
    env = _env()
    assert env._calc_reward(_raw(interference=[100.0] * N)) == pytest.approx(0.1, rel=1e-9)


# Jain index
def test_jain_guard_no_zero_division() -> None:
    # all-zero per_ap → sum_sq=0 → guard activates → fairness=1.0, no ZeroDivisionError
    assert _env()._calc_reward(_raw(per_ap=[0.0] * N)) == pytest.approx(0.3, rel=1e-9)


def test_jain_skewed_gives_0_25() -> None:
    # Jain([10,0,0,0]) = 10²/(4·100) = 0.25
    expected = 0.5 * (10.0 / T_MAX) + 0.3 * 0.25
    assert _env()._calc_reward(_raw(throughput=10.0, per_ap=[10.0, 0.0, 0.0, 0.0])) == pytest.approx(expected, rel=1e-9)


def test_fair_beats_unfair_same_total() -> None:
    env = _env()
    r_fair   = env._calc_reward(_raw(throughput=40.0, per_ap=[10.0] * N))
    r_unfair = env._calc_reward(_raw(throughput=40.0, per_ap=[40.0, 0.0, 0.0, 0.0]))
    assert r_fair > r_unfair


# ΔT clipping
def test_clip_positive() -> None:
    # 10×T_max clamped → same reward as exactly T_max
    env = _env()
    r_exact = env._calc_reward(_raw(throughput=T_MAX,       per_ap=[54.0] * N))
    r_large = env._calc_reward(_raw(throughput=10.0 * T_MAX, per_ap=[54.0] * N))
    assert r_exact == pytest.approx(r_large, rel=1e-9)


def test_clip_negative() -> None:
    # -10×T_max clamped → same reward as -T_max
    env_a = _env(); env_a._prev_throughput = T_MAX
    env_b = _env(); env_b._prev_throughput = 10.0 * T_MAX
    assert env_a._calc_reward(_raw()) == pytest.approx(env_b._calc_reward(_raw()), rel=1e-9)


# reward_components
def test_component_keys() -> None:
    info = _env()._build_info(_raw(), 0.3)
    assert set(info["reward_components"]) == {"throughput_term", "fairness_term", "interference_term"}


@pytest.mark.parametrize("prev_tp,tp,per_ap,inter", [
    (0.0,   0.0,   None,                None),
    (0.0,   T_MAX, [54.0] * N,         None),
    (T_MAX, 0.0,   None,               [100.0] * N),
    (0.0,   10.0,  [10.0, 0.0, 0.0, 0.0], None),
    (50.0,  120.0, [30.0, 40.0, 25.0, 25.0], [20.0, 30.0, 10.0, 40.0]),
])
def test_components_sum_equals_reward(prev_tp, tp, per_ap, inter) -> None:
    env = _env()
    env._prev_throughput = prev_tp
    raw = _raw(throughput=tp, per_ap=per_ap, interference=inter)
    r = env._calc_reward(raw)
    assert sum(env._build_info(raw, r)["reward_components"].values()) == pytest.approx(r, rel=1e-9)


@pytest.mark.parametrize("n", [4, 5, 6, 7, 8])
def test_idle_0_3_for_all_num_aps(n: int) -> None:
    # T_max scales with num_aps; idle state → 0.3 regardless
    assert _env(n)._calc_reward(_raw(n=n)) == pytest.approx(0.3, rel=1e-9)
