"""
tests/test_gymnasium_env.py — Gymnasium API compliance tests for WifiSpectrumEnv.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import (
    ACTION_CO_CHANNEL,
    ACTION_SEPARATE,
    DECISION_MS,
    NUM_APS,
    NUM_STEPS,
    SEED_A,
    SEED_B,
    STAS_PER_AP,
)
from python.environments.wifi_spectrum_env import WifiSpectrumEnv

INFO_KEYS = {
    "step", "throughput", "per_ap_throughput", "interference", "delay",
    "queue", "cqi", "packet_loss", "done", "reward", "fairness",
    "mean_interference", "mean_delay", "episode_step", "reward_components",
}
COMPONENT_KEYS = {"throughput_term", "fairness_term", "interference_term"}


def _env(**kw) -> WifiSpectrumEnv:
    defaults = dict(num_aps=NUM_APS, num_stas=STAS_PER_AP, steps=NUM_STEPS, decision_ms=DECISION_MS)
    defaults.update(kw)
    return WifiSpectrumEnv(**defaults)


# --- Spaces (no NS-3 needed) -----------------------------------------------

@pytest.mark.parametrize("num_aps", [4, 5, 6, 7, 8])
def test_spaces_scale_with_num_aps(num_aps: int) -> None:
    env = _env(num_aps=num_aps)
    assert env.observation_space.shape == (num_aps * 4,)
    assert env.observation_space.dtype == np.float32
    assert env.action_space.shape == (num_aps,)
    np.testing.assert_array_equal(env.action_space.nvec, [25] * num_aps)


def test_observation_space_bounds() -> None:
    env = _env()
    np.testing.assert_array_equal(env.observation_space.low,  np.array([0.0, 0.0, 0.0, 0.0] * NUM_APS, dtype=np.float32))
    np.testing.assert_array_equal(env.observation_space.high, np.array([100.0, 1000.0, 500.0, 100.0] * NUM_APS, dtype=np.float32))


# --- reset() ----------------------------------------------------------------

def test_reset_contract(build_ns3) -> None:
    with _env(seed=SEED_A) as env:
        obs, info = env.reset()
        assert isinstance(obs, np.ndarray) and obs.dtype == np.float32
        assert env.observation_space.contains(obs)
        assert INFO_KEYS.issubset(info.keys())
        assert info["reward"] == pytest.approx(0.0)
        assert info["episode_step"] == 0


def test_reset_rezeroes_counter(build_ns3) -> None:
    with _env(seed=SEED_A) as env:
        env.reset()
        env.step(ACTION_SEPARATE)
        env.reset()
        assert env._episode_step == 0


# --- step() -----------------------------------------------------------------

def test_step_contract(build_ns3) -> None:
    with _env(seed=SEED_A) as env:
        env.reset()
        obs, reward, terminated, truncated, info = env.step(ACTION_SEPARATE)
    assert isinstance(obs, np.ndarray) and obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool) and truncated is False
    assert INFO_KEYS.issubset(info.keys())


def test_step_raises_without_reset() -> None:
    with pytest.raises(RuntimeError, match="reset"):
        _env().step(ACTION_SEPARATE)


def test_sampled_action_produces_valid_obs(build_ns3) -> None:
    with _env(seed=SEED_A) as env:
        env.reset(seed=SEED_A)
        obs, *_ = env.step(env.action_space.sample())
    assert env.observation_space.contains(obs)


# --- Episode lifecycle ------------------------------------------------------

def test_terminated_at_last_step(build_ns3) -> None:
    with _env(seed=SEED_A) as env:
        env.reset()
        for i in range(NUM_STEPS - 1):
            _, _, terminated, _, _ = env.step(ACTION_SEPARATE)
            assert terminated is False, f"premature termination at step {i + 1}"
        _, _, terminated, _, _ = env.step(ACTION_SEPARATE)
    assert terminated is True


def test_full_episode_loop(build_ns3) -> None:
    with _env(seed=SEED_A) as env:
        env.reset()
        step, terminated = 0, False
        while not terminated:
            obs, _, terminated, _, _ = env.step(ACTION_SEPARATE)
            step += 1
    assert step == NUM_STEPS
    assert env.observation_space.contains(obs)


# --- Determinism ------------------------------------------------------------

def test_same_seed_deterministic(build_ns3) -> None:
    with _env() as env_a, _env() as env_b:
        env_a.reset(seed=SEED_A)
        env_b.reset(seed=SEED_A)
        for _ in range(NUM_STEPS):
            obs_a, *_ = env_a.step(ACTION_SEPARATE)
            obs_b, *_ = env_b.step(ACTION_SEPARATE)
            np.testing.assert_array_equal(obs_a, obs_b)


def test_different_seeds_differ(build_ns3) -> None:
    with _env() as env_a, _env() as env_b:
        env_a.reset(seed=SEED_A)
        env_b.reset(seed=SEED_B)
        obs_a, *_ = env_a.step(ACTION_SEPARATE)
        obs_b, *_ = env_b.step(ACTION_SEPARATE)
    assert not np.array_equal(obs_a, obs_b), "different seeds produced identical obs"


# --- Info dict --------------------------------------------------------------

def test_info_consistency(build_ns3) -> None:
    with _env(seed=SEED_A) as env:
        env.reset()
        for _ in range(NUM_STEPS):
            _, reward, _, _, info = env.step(ACTION_SEPARATE)
            assert sum(info["reward_components"].values()) == pytest.approx(reward, rel=1e-9)
            assert info["throughput"] == pytest.approx(sum(info["per_ap_throughput"]), rel=1e-4)
            assert 0.0 <= info["fairness"] <= 1.0 + 1e-9
            assert set(info["reward_components"]) == COMPONENT_KEYS


# --- Context manager --------------------------------------------------------

def test_context_manager_cleanup(build_ns3) -> None:
    with _env(seed=SEED_A) as env:
        env.reset()
    assert env._bridge is None


def test_close_idempotent(build_ns3) -> None:
    env = _env(seed=SEED_A)
    env.reset()
    env.close()
    env.close()  # must not raise
    assert env._bridge is None


def test_cleanup_on_exception(build_ns3) -> None:
    env = _env(seed=SEED_A)
    try:
        with env:
            env.reset()
            raise ValueError("simulated")
    except ValueError:
        pass
    assert env._bridge is None


# --- Reward integration -----------------------------------------------------

def test_separate_reward_higher_than_co_channel(build_ns3) -> None:
    rewards_sep, rewards_coch = [], []
    with _env(seed=SEED_A) as e_sep, _env(seed=SEED_A) as e_coch:
        e_sep.reset(seed=SEED_A)
        e_coch.reset(seed=SEED_A)
        for _ in range(NUM_STEPS):
            _, r_sep,  *_ = e_sep.step(ACTION_SEPARATE)
            _, r_coch, *_ = e_coch.step(ACTION_CO_CHANNEL)
            rewards_sep.append(r_sep)
            rewards_coch.append(r_coch)
    assert sum(rewards_sep) > sum(rewards_coch), (
        f"sep {sum(rewards_sep):.3f} <= co-ch {sum(rewards_coch):.3f}"
    )
