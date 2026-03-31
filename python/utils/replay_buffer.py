"""
python/utils/replay_buffer.py — minimal replay buffer for MultiDiscrete actions.

Stores (obs, action, reward, next_obs, done) tuples in pre-allocated numpy
arrays and samples uniform random minibatches as torch tensors on the target
device.  Actions are stored as (capacity, num_aps) int64 to match
WifiSpectrumEnv's MultiDiscrete([36]*num_aps) action space.
"""

from __future__ import annotations

import numpy as np
import torch


class ReplayBuffer:
    """Circular replay buffer for a single WifiSpectrumEnv instance.

    Args:
        capacity:  Maximum number of transitions to store.
        obs_dim:   Flat observation dimension (num_aps * 4).
        num_aps:   Number of APs — sets the action storage width.
        device:    Torch device tensors are moved to on sample().
    """

    def __init__(self, capacity: int, obs_dim: int, num_aps: int, device: torch.device) -> None:
        self.capacity = capacity
        self.obs_dim  = obs_dim
        self.num_aps  = num_aps
        self.device   = device

        self._obs      = np.zeros((capacity, obs_dim),  dtype=np.float32)
        self._next_obs = np.zeros((capacity, obs_dim),  dtype=np.float32)
        self._actions  = np.zeros((capacity, num_aps),  dtype=np.int64)
        self._rewards  = np.zeros(capacity,              dtype=np.float32)
        self._dones    = np.zeros(capacity,              dtype=np.float32)

        self._ptr  = 0   # next write position
        self._size = 0   # current number of valid transitions

    # ------------------------------------------------------------------
    def add(
        self,
        obs:      np.ndarray,   # (obs_dim,)
        action:   np.ndarray,   # (num_aps,)
        reward:   float,
        next_obs: np.ndarray,   # (obs_dim,)
        done:     bool,
    ) -> None:
        """Store a single transition, overwriting the oldest when full."""
        self._obs[self._ptr]      = obs
        self._actions[self._ptr]  = action
        self._rewards[self._ptr]  = reward
        self._next_obs[self._ptr] = next_obs
        self._dones[self._ptr]    = float(done)

        self._ptr  = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    # ------------------------------------------------------------------
    def sample(self, batch_size: int) -> tuple[
        torch.Tensor,   # obs          (B, obs_dim)   float32
        torch.Tensor,   # actions      (B, num_aps)   int64
        torch.Tensor,   # rewards      (B,)           float32
        torch.Tensor,   # next_obs     (B, obs_dim)   float32
        torch.Tensor,   # dones        (B,)           float32
    ]:
        """Sample a uniform random minibatch of stored transitions."""
        idx = np.random.randint(0, self._size, size=batch_size)
        return (
            torch.tensor(self._obs[idx],      device=self.device),
            torch.tensor(self._actions[idx],  device=self.device),
            torch.tensor(self._rewards[idx],  device=self.device),
            torch.tensor(self._next_obs[idx], device=self.device),
            torch.tensor(self._dones[idx],    device=self.device),
        )

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self._size

    def __repr__(self) -> str:
        return (
            f"ReplayBuffer(capacity={self.capacity}, size={self._size}, "
            f"obs_dim={self.obs_dim}, num_aps={self.num_aps})"
        )
