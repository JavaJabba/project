"""
python/environments/wifi_spectrum_env.py

Gymnasium env wrapping the NS-3 802.11ax simulation.

  obs   : Box((num_aps*4,), float32)  [I, Q, D, LQ] per AP  (LQ = link_quality = PDR 0-100)
  action: MultiDiscrete([25]*num_aps) channel index per AP (all 25 5 GHz channels)
  reward: 0.5·(T/T_max) + 0.3·Jain(per_ap_throughput) − 0.2·(mean_I/100)

  Throughput term uses the absolute normalised value T/T_max rather than
  ΔT/T_max.  The delta form collapses to ~0 every step in steady-state
  (throughput barely changes), eliminating the learning signal entirely.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from python.environments.ns3_bridge import NS3Bridge

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Per-feature observation bounds — must stay in sync with NS-3 side
# ---------------------------------------------------------------------------
_OBS_LOW: list[float]  = [0.0,   0.0,  0.0,  0.0]   # [I, Q, D, LQ]
_OBS_HIGH: list[float] = [100.0, 1000.0, 500.0, 100.0]

# Theoretical 802.11ax peak throughput per AP (Mbps) — used for normalisation
_MAX_THROUGHPUT_PER_AP: float = 54.0


class WifiSpectrumEnv(gym.Env):
    """Gymnasium env backed by an NS-3 802.11ax subprocess."""

    # Required by Gymnasium
    metadata: dict[str, Any] = {"render_modes": []}

    # Normalisation constants (derived in __init__ from num_aps)
    _max_throughput: float
    _num_features: int     # num_aps * 4

    def __init__(
        self,
        num_aps: int      = 6,
        num_stas: int     = 5,
        steps: int        = 100,
        decision_ms: int  = 100,
        seed: int | None  = None,
        enable_obsspd: bool  = False,
        obsspd_threshold: float = -72.0,
    ) -> None:
        assert 4 <= num_aps <= 8, f"num_aps must be in [4, 8], got {num_aps}"
        assert num_stas >= 1,     f"num_stas must be >= 1, got {num_stas}"
        assert steps >= 1,        f"steps must be >= 1, got {steps}"
        assert decision_ms >= 1,  f"decision_ms must be >= 1, got {decision_ms}"

        super().__init__()

        self.num_aps     = num_aps
        self.num_stas    = num_stas
        self.steps       = steps
        self.decision_ms = decision_ms
        self._seed       = seed
        self._enable_obsspd    = enable_obsspd
        self._obsspd_threshold = obsspd_threshold

        self._num_features   = num_aps * 4
        self._max_throughput = num_aps * _MAX_THROUGHPUT_PER_AP

        low  = np.array(_OBS_LOW  * num_aps, dtype=np.float32)
        high = np.array(_OBS_HIGH * num_aps, dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        # Action space: all 25 non-overlapping 5 GHz channels (36–177).
        self._ch_offset    = 11   # maps action index 0 → channel 36 (first 5 GHz channel)
        self._num_channels = 25
        self.action_space  = spaces.MultiDiscrete([self._num_channels] * num_aps)

        self._bridge: NS3Bridge | None = None
        self._episode_step: int        = 0

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None,) -> tuple[np.ndarray, dict[str, Any]]:
        """Start a new episode; returns (obs, info) at step 0."""
        super().reset(seed=seed)
        episode_seed: int | None = seed if seed is not None else self._seed

        if self._bridge is not None:
            self._bridge.close()
            self._bridge = None

        self._episode_step = 0

        extra_args: list[str] = []
        if episode_seed is not None:
            # NS-3 RngStream rejects seed=0; clamp to [1, …]
            extra_args.append(f"--seed={max(1, episode_seed)}")
        if self._enable_obsspd:
            extra_args.append("--enableObssPd=true")
            extra_args.append(f"--obssPdThreshold={self._obsspd_threshold}")

        self._bridge = NS3Bridge(
            binary      = "wifi-spectrum-env",
            num_aps     = self.num_aps,
            num_stas    = self.num_stas,
            steps       = self.steps,
            decision_ms = self.decision_ms,
            extra_args  = extra_args,
        )

        raw = self._bridge.start()
        return self._flatten_obs(raw), self._build_info(raw, reward=0.0)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Send action to NS-3, return (obs, reward, terminated, truncated, info)."""
        if self._bridge is None:
            raise RuntimeError("step() called before reset().")

        action_list: list[int] = [int(a) + self._ch_offset for a in action]
        raw = self._bridge.step(action_list)
        self._episode_step += 1

        obs       = self._flatten_obs(raw)
        reward    = self._calc_reward(raw)
        info      = self._build_info(raw, reward)

        return obs, reward, bool(raw["done"]), False, info

    def close(self) -> None:
        """Shut down the NS-3 subprocess; idempotent."""
        if self._bridge is not None:
            self._bridge.close()
            self._bridge = None

    def __enter__(self) -> "WifiSpectrumEnv":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _flatten_obs(self, raw: dict) -> np.ndarray:
        """Dict → flat float32 vector: [I, Q, D, LQ] × num_aps, clipped to bounds."""
        obs = np.empty(self._num_features, dtype=np.float32)
        for i in range(self.num_aps):
            base          = i * 4
            obs[base]     = raw["interference"][i]
            obs[base + 1] = raw["queue"][i]
            obs[base + 2] = raw["delay"][i]
            obs[base + 3] = raw["link_quality"][i]
        np.clip(obs, self.observation_space.low, self.observation_space.high, out=obs)
        return obs

    def _calc_reward(self, raw: dict) -> float:
        """
        r = 0.2·(T/T_max) + 0.2·Jain(per_ap_throughput) − 0.6·(mean_I/100)
        Change in the paper default weights were made to verify algorithms due to lack of resources.

        r = 0.5·(T/T_max) + 0.3·Jain(per_ap_throughput) − 0.2·(mean_I/100)
        Paper default weights (Alauthman & Shraa, IEEE Access 2025).
        """
        alpha, beta, gamma = 0.5, 0.3, 0.2

        # Absolute normalised throughput — provides a dense signal every step.
        # Delta-throughput collapses to ~0 in steady state and kills learning.
        tp_term = float(np.clip(raw["throughput"], 0.0, self._max_throughput)) / self._max_throughput

        per_ap   = np.array(raw["per_ap_throughput"], dtype=np.float64)
        sum_t_sq = float((per_ap ** 2).sum())
        fairness = 1.0 if sum_t_sq == 0.0 else (float(per_ap.sum()) ** 2) / (self.num_aps * sum_t_sq)

        mean_i = float(np.mean(raw["interference"])) / 100.0

        return float(alpha * tp_term + beta * fairness - gamma * mean_i)

    def _build_info(self, raw: dict, reward: float) -> dict[str, Any]:
        """Return info dict with all NS-3 metrics plus derived fairness/reward fields."""
        per_ap_arr = [float(v) for v in raw["per_ap_throughput"]]
        sum_t      = sum(per_ap_arr)
        sum_t_sq   = sum(v * v for v in per_ap_arr)
        fairness   = 1.0 if sum_t_sq == 0.0 else (sum_t ** 2) / (self.num_aps * sum_t_sq)

        mean_i     = float(sum(raw["interference"]) / self.num_aps)
        mean_delay = float(sum(raw["delay"])        / self.num_aps)

        alpha, beta, gamma = 0.5, 0.3, 0.2
        tp_term = min(1.0, float(raw["throughput"]) / self._max_throughput) if self._max_throughput > 0 else 0.0

        return {
            "step":              int(raw["step"]),
            "throughput":        float(raw["throughput"]),
            "per_ap_throughput": per_ap_arr,
            "interference":      [float(v) for v in raw["interference"]],
            "delay":             [float(v) for v in raw["delay"]],
            "queue":             [float(v) for v in raw["queue"]],
            "link_quality":      [float(v) for v in raw["link_quality"]],
            "packet_loss":       float(raw["packet_loss"]),
            "done":              bool(raw["done"]),
            "reward":            float(reward),
            "fairness":          float(fairness),
            "mean_interference": mean_i,
            "mean_delay":        mean_delay,
            "episode_step":      self._episode_step,
            "reward_components": {
                "throughput_term":   float(alpha * tp_term),
                "fairness_term":     float(beta  * fairness),
                "interference_term": float(-gamma * mean_i / 100.0),
            },
        }

    def __repr__(self) -> str:
        status = "running" if self._bridge else "stopped"
        return (
            f"WifiSpectrumEnv(num_aps={self.num_aps}, num_stas={self.num_stas}, "
            f"steps={self.steps}, decision_ms={self.decision_ms}, "
            f"episode_step={self._episode_step}/{self.steps}, status={status})"
        )
