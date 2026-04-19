"""
python/agents/dqn.py — CleanRL-style DQN for WifiSpectrumEnv (MultiDiscrete).

Adapted from cleanrl/dqn.py.  Key changes vs the original:
  · Single WifiSpectrumEnv instead of SyncVectorEnv (one NS-3 subprocess per run)
  · QNetwork: shared trunk + num_aps independent heads, each outputting 36 Q-values
  · ε-greedy acts per-AP (argmax over each head independently)
  · TD loss sums MSE across all AP heads
  · Hard target-network copy every 100 steps (project spec)
  · Custom ReplayBuffer storing actions as (capacity, num_aps) int64
  · log_step_metrics() called at every decision step (project requirement)
  · Logs  → experiments/logs/{run_name}
  · Models → experiments/models/{run_name}

Usage:
    python3 -m python.agents.dqn
    python3 -m python.agents.dqn --num-aps 6 --num-stas 50 --total-timesteps 50000
"""

from __future__ import annotations

import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from torch.utils.tensorboard import SummaryWriter

_ROOT = Path(__file__).parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from python.environments.wifi_spectrum_env import WifiSpectrumEnv
from python.utils.callbacks import log_episode_summary, log_step_metrics
from python.utils.replay_buffer import ReplayBuffer


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class Args:
    exp_name: str = "dqn"
    seed: int     = 1
    torch_deterministic: bool = True
    cuda: bool    = True

    # Environment
    num_aps:     int = 6    # APs in simulation [4-8]
    num_stas:    int = 20   # stations per scenario (20 / 50 / 100)
    steps:       int = 100  # decision steps per episode
    decision_ms: int = 100   # NS-3 decision interval (ms)

    # Training — values from project spec
    total_timesteps:        int   = 500_000
    learning_rate:          float = 1e-4    # DQN spec
    buffer_size:            int   = 100_000 # increased: retain good experiences longer
    gamma:                  float = 0.99
    target_network_frequency: int = 500     # less frequent: stabilise Q-estimates
    batch_size:             int   = 128     # larger: reduce gradient noise
    start_e:                float = 0.9     # DQN spec
    end_e:                  float = 0.05   # residual stochasticity after ε decay
    exploration_fraction:   float = 0.7    # slower decay: exploration ends at step 35K
    learning_starts:        int   = 1_000   # steps before first gradient update
    train_frequency:        int   = 4       # update every N environment steps


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

class QNetwork(nn.Module):
    """Factored Q-network for MultiDiscrete([num_channels]*num_aps).

    Architecture: shared trunk (obs → 128 → ReLU → 128 → ReLU) followed by
    num_aps independent Linear heads, each outputting num_channels Q-values.

    forward() returns shape (batch, num_aps, num_channels).

    Action selection: argmax over dim=2 → shape (batch, num_aps).
    TD target:        max over dim=2 on target network → shape (batch, num_aps),
                      then average across APs for a single scalar loss.
    """

    def __init__(self, obs_dim: int, num_aps: int, num_channels: int = 25) -> None:
        super().__init__()
        self.num_aps = num_aps
        self.num_channels = num_channels

        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        # One head per AP; outputs num_channels Q-values for that AP's channel selection
        self.heads = nn.ModuleList([
            nn.Linear(128, self.num_channels) for _ in range(num_aps)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, obs_dim)
        Returns:
            q: (batch, num_aps, num_channels)
        """
        feat = self.trunk(x)                                              # (batch, 128)
        return torch.stack([h(feat) for h in self.heads], dim=1)          # (batch, num_aps, num_channels)


# ---------------------------------------------------------------------------
# ε schedule
# ---------------------------------------------------------------------------

def linear_schedule(start_e: float, end_e: float, duration: int, t: int) -> float:
    """Linear decay from start_e to end_e over duration steps, flat after."""
    slope = (end_e - start_e) / duration
    return max(slope * t + start_e, end_e)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = tyro.cli(Args)

    run_name  = f"{args.exp_name}__{args.num_aps}ap__{args.seed}__{int(time.time())}"
    log_dir   = _ROOT / "experiments" / "logs"   / run_name
    model_dir = _ROOT / "experiments" / "models" / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(str(log_dir))
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()),
    )

    # Seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    # Environment
    env = WifiSpectrumEnv(
        num_aps=args.num_aps,
        num_stas=args.num_stas,
        steps=args.steps,
        decision_ms=args.decision_ms,
        seed=args.seed,
    )
    obs_dim      = int(np.prod(env.observation_space.shape))  # num_aps * 4
    num_channels = int(env.action_space.nvec[0])               # 25 (5 GHz only)

    # Networks
    q_network      = QNetwork(obs_dim, args.num_aps, num_channels).to(device)
    target_network = QNetwork(obs_dim, args.num_aps, num_channels).to(device)
    target_network.load_state_dict(q_network.state_dict())
    optimizer = optim.Adam(q_network.parameters(), lr=args.learning_rate)

    # Replay buffer
    rb = ReplayBuffer(args.buffer_size, obs_dim, args.num_aps, device)

    start_time  = time.time()
    episode     = 0

    obs_np, info = env.reset(seed=args.seed)

    ep_rewards: list[float] = []
    ep_infos:   list[dict]  = []

    for global_step in range(args.total_timesteps):

        # ------------------------------------------------------------------ #
        # ε-greedy action selection                                            #
        # ------------------------------------------------------------------ #
        epsilon = linear_schedule(
            args.start_e, args.end_e,
            int(args.exploration_fraction * args.total_timesteps),
            global_step,
        )

        if random.random() < epsilon:
            action_np = env.action_space.sample()                            # (num_aps,) random
        else:
            with torch.no_grad():
                q_vals = q_network(
                    torch.tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(0)
                )                                                             # (1, num_aps, 36)
                action_np = q_vals.squeeze(0).argmax(dim=1).cpu().numpy()    # (num_aps,)

        # ------------------------------------------------------------------ #
        # Environment step                                                     #
        # ------------------------------------------------------------------ #
        next_obs_np, reward, terminated, truncated, info = env.step(action_np)
        done = terminated or truncated

        rb.add(obs_np, action_np, reward, next_obs_np, done)

        # Mandatory per-step KPI logging (project requirement)
        log_step_metrics(writer, info, global_step)
        ep_rewards.append(float(reward))
        ep_infos.append(info)

        obs_np = next_obs_np

        if done:
            log_episode_summary(writer, ep_rewards, ep_infos, episode)
            print(
                f"episode={episode}  step={global_step}"
                f"  return={sum(ep_rewards):.3f}"
                f"  eps={epsilon:.3f}"
                f"  throughput={info['throughput']:.1f}Mbps"
                f"  fairness={info['fairness']:.3f}",
                flush=True,
            )
            ep_rewards, ep_infos = [], []
            episode += 1
            obs_np, info = env.reset()

        # ------------------------------------------------------------------ #
        # Learning                                                             #
        # ------------------------------------------------------------------ #
        if global_step >= args.learning_starts:

            if global_step % args.train_frequency == 0:
                obs_b, act_b, rew_b, nobs_b, done_b = rb.sample(args.batch_size)
                # obs_b   : (B, obs_dim)
                # act_b   : (B, num_aps)   int64
                # rew_b   : (B,)
                # nobs_b  : (B, obs_dim)
                # done_b  : (B,)

                with torch.no_grad():
                    # Target Q-values: max over channels for each AP
                    # target_network(nobs_b) → (B, num_aps, 36)
                    target_max = target_network(nobs_b).max(dim=2).values    # (B, num_aps)
                    # Broadcast scalar reward/done across APs
                    td_target = (
                        rew_b.unsqueeze(1) +
                        args.gamma * target_max * (1.0 - done_b.unsqueeze(1))
                    )                                                         # (B, num_aps)

                # Current Q-values for the taken actions
                # q_network(obs_b) → (B, num_aps, 36)
                current_q = q_network(obs_b).gather(
                    2, act_b.unsqueeze(2)
                ).squeeze(2)                                                  # (B, num_aps)

                loss = F.mse_loss(current_q, td_target)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                if global_step % 100 == 0:
                    writer.add_scalar("losses/td_loss",  loss.item(),              global_step)
                    writer.add_scalar("losses/q_values", current_q.mean().item(),  global_step)
                    writer.add_scalar("charts/epsilon",  epsilon,                  global_step)
                    writer.add_scalar("charts/SPS",      int(global_step / (time.time() - start_time)), global_step)

            # Hard target network copy every target_network_frequency steps (DQN spec)
            if global_step % args.target_network_frequency == 0:
                target_network.load_state_dict(q_network.state_dict())

    # Save final model
    torch.save(
        {"q_network_state_dict": q_network.state_dict(), "args": vars(args)},
        model_dir / "dqn_final.pt",
    )
    print(f"Model saved → {model_dir / 'dqn_final.pt'}")

    env.close()
    writer.close()
