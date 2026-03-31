"""
python/agents/ppo.py — CleanRL-style PPO for WifiSpectrumEnv (MultiDiscrete).

Adapted from cleanrl/ppo.py.  Key changes vs the original:
  · Single WifiSpectrumEnv instead of SyncVectorEnv (one NS-3 subprocess per run)
  · Actor: shared trunk + num_aps independent Categorical heads (MultiDiscrete)
  · log_step_metrics() called at every decision step (project requirement)
  · Logs  → experiments/logs/{run_name}
  · Models → experiments/models/{run_name}

Usage:
    python3 -m python.agents.ppo
    python3 -m python.agents.ppo --num-aps 6 --num-stas 50 --total-timesteps 50000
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
import torch.optim as optim
import tyro
from torch.distributions.categorical import Categorical
from torch.utils.tensorboard import SummaryWriter

_ROOT = Path(__file__).parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from python.environments.wifi_spectrum_env import WifiSpectrumEnv
from python.utils.callbacks import log_episode_summary, log_step_metrics


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class Args:
    exp_name: str  = "ppo"
    seed: int      = 1
    torch_deterministic: bool = True
    cuda: bool     = True

    # Environment
    num_aps:     int = 6    # APs in simulation [4-8]
    num_stas:    int = 20   # stations per scenario (20 / 50 / 100)
    steps:       int = 100  # decision steps per episode
    decision_ms: int = 100   # NS-3 decision interval (ms)

    # Training — values from project spec
    total_timesteps: int   = 500_000
    learning_rate:   float = 3e-4    # PPO spec
    num_steps:       int   = 2048    # rollout length per update; PPO spec
    anneal_lr:       bool  = True
    gamma:           float = 0.99
    gae_lambda:      float = 0.95
    num_minibatches: int   = 16      # → minibatch_size = 2048 // 16 = 128 (PPO spec)
    update_epochs:   int   = 10      # PPO spec
    norm_adv:        bool  = True
    clip_coef:       float = 0.2     # PPO spec
    clip_vloss:      bool  = True
    ent_coef:        float = 0.01
    vf_coef:         float = 0.5
    max_grad_norm:   float = 0.5
    target_kl: float | None = None   # early-stop KL threshold; None = disabled

    # Computed at runtime — do not set via CLI
    batch_size:     int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Linear:
    """Orthogonal weight init — standard CleanRL practice."""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    """Actor-Critic for MultiDiscrete([num_channels]*num_aps).

    Critic : obs → 64 → Tanh → 64 → Tanh → scalar value.
    Actor  : shared trunk (obs → 64 → Tanh → 64 → Tanh) then num_aps
             independent Linear heads, each producing num_channels channel-selection
             logits.  A separate Categorical is formed per AP; log-prob and
             entropy are summed across APs (factored-action assumption —
             valid because each AP decides independently given the global obs).
    """

    def __init__(self, obs_dim: int, num_aps: int, num_channels: int = 25) -> None:
        super().__init__()
        self.num_aps = num_aps
        self.num_channels = num_channels

        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        # Trunk shared across all AP heads
        self.actor_trunk = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
        )
        # One output head per AP; small std → near-uniform initial policy
        self.actor_heads = nn.ModuleList([
            layer_init(nn.Linear(64, self.num_channels), std=0.01)
            for _ in range(num_aps)
        ])

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x)

    def get_action_and_value(
        self,
        x: torch.Tensor,
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x:      (batch, obs_dim)
            action: (batch, num_aps) int64 — if provided, evaluates these
                    actions instead of sampling (used during the PPO update).
        Returns:
            action:   (batch, num_aps) int64
            log_prob: (batch,)  sum of per-AP log-probs under the current policy
            entropy:  (batch,)  sum of per-AP entropies
            value:    (batch, 1)
        """
        trunk  = self.actor_trunk(x)                                            # (batch, 64)
        logits = torch.stack([h(trunk) for h in self.actor_heads], dim=1)       # (batch, num_aps, 36)
        dists  = [Categorical(logits=logits[:, i]) for i in range(self.num_aps)]

        if action is None:
            action = torch.stack([d.sample() for d in dists], dim=1)            # (batch, num_aps)

        log_prob = torch.stack(
            [dists[i].log_prob(action[:, i]) for i in range(self.num_aps)], dim=1
        ).sum(dim=1)                                                             # (batch,)

        entropy = torch.stack(
            [d.entropy() for d in dists], dim=1
        ).sum(dim=1)                                                             # (batch,)

        return action, log_prob, entropy, self.critic(x)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = tyro.cli(Args)
    args.batch_size     = args.num_steps                           # single env → batch = rollout length
    args.minibatch_size = args.batch_size // args.num_minibatches  # 2048 // 16 = 128
    args.num_iterations = args.total_timesteps // args.batch_size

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

    # Agent & optimiser
    agent     = Agent(obs_dim, args.num_aps, num_channels).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    # Rollout buffers — no num_envs dimension (single env)
    obs      = torch.zeros((args.num_steps, obs_dim), device=device)
    actions  = torch.zeros((args.num_steps, args.num_aps), device=device, dtype=torch.long)
    logprobs = torch.zeros(args.num_steps, device=device)
    rewards  = torch.zeros(args.num_steps, device=device)
    dones    = torch.zeros(args.num_steps, device=device)
    values   = torch.zeros(args.num_steps, device=device)

    global_step = 0
    episode     = 0
    start_time  = time.time()

    next_obs_np, info = env.reset(seed=args.seed)
    next_obs  = torch.tensor(next_obs_np, dtype=torch.float32, device=device)
    next_done = torch.tensor(0.0, device=device)

    ep_rewards: list[float] = []
    ep_infos:   list[dict]  = []

    for iteration in range(1, args.num_iterations + 1):
        # Learning-rate annealing
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            optimizer.param_groups[0]["lr"] = frac * args.learning_rate

        # ------------------------------------------------------------------ #
        # Rollout collection                                                   #
        # ------------------------------------------------------------------ #
        for step in range(args.num_steps):
            global_step += 1
            obs[step]   = next_obs
            dones[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs.unsqueeze(0))
                values[step] = value.squeeze()
            actions[step]  = action.squeeze(0)
            logprobs[step] = logprob.squeeze()

            next_obs_np, reward, terminated, truncated, info = env.step(actions[step].cpu().numpy())
            rewards[step] = torch.tensor(reward, dtype=torch.float32, device=device)
            next_obs      = torch.tensor(next_obs_np, dtype=torch.float32, device=device)
            next_done     = torch.tensor(float(terminated or truncated), device=device)

            # Mandatory per-step KPI logging (project requirement)
            log_step_metrics(writer, info, global_step)
            ep_rewards.append(float(reward))
            ep_infos.append(info)

            if terminated or truncated:
                log_episode_summary(writer, ep_rewards, ep_infos, episode)
                print(
                    f"episode={episode}  step={global_step}"
                    f"  return={sum(ep_rewards):.3f}"
                    f"  throughput={info['throughput']:.1f}Mbps"
                    f"  fairness={info['fairness']:.3f}"
                )
                ep_rewards, ep_infos = [], []
                episode += 1
                next_obs_np, info = env.reset()
                next_obs  = torch.tensor(next_obs_np, dtype=torch.float32, device=device)
                next_done = torch.tensor(0.0, device=device)

        # ------------------------------------------------------------------ #
        # GAE advantage estimation                                             #
        # ------------------------------------------------------------------ #
        with torch.no_grad():
            next_value = agent.get_value(next_obs.unsqueeze(0)).squeeze()
            advantages  = torch.zeros_like(rewards, device=device)
            lastgaelam  = 0.0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues      = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues      = values[t + 1]
                delta         = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        # ------------------------------------------------------------------ #
        # PPO policy & value update                                            #
        # ------------------------------------------------------------------ #
        b_values = values.detach()  # snapshot of old value estimates for clipped loss
        b_inds   = np.arange(args.batch_size)
        clipfracs: list[float] = []

        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                mb_inds = b_inds[start : start + args.minibatch_size]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    obs[mb_inds], actions[mb_inds]
                )
                logratio = newlogprob - logprobs[mb_inds]
                ratio    = logratio.exp()

                with torch.no_grad():
                    old_approx_kl = (-logratio).mean()
                    approx_kl     = ((ratio - 1) - logratio).mean()
                    clipfracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())

                mb_adv = advantages[mb_inds]
                if args.norm_adv:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                # Clipped policy loss
                pg_loss = torch.max(
                    -mb_adv * ratio,
                    -mb_adv * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef),
                ).mean()

                # Clipped value loss
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds], -args.clip_coef, args.clip_coef
                    )
                    v_loss = 0.5 * torch.max(
                        (newvalue    - returns[mb_inds]) ** 2,
                        (v_clipped   - returns[mb_inds]) ** 2,
                    ).mean()
                else:
                    v_loss = 0.5 * ((newvalue - returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        # Diagnostics logged once per iteration
        y_pred = b_values.cpu().numpy()
        y_true = returns.cpu().numpy()
        var_y  = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        writer.add_scalar("charts/learning_rate",      optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss",         v_loss.item(),                   global_step)
        writer.add_scalar("losses/policy_loss",        pg_loss.item(),                  global_step)
        writer.add_scalar("losses/entropy",            entropy_loss.item(),             global_step)
        writer.add_scalar("losses/old_approx_kl",      old_approx_kl.item(),            global_step)
        writer.add_scalar("losses/approx_kl",          approx_kl.item(),                global_step)
        writer.add_scalar("losses/clipfrac",           np.mean(clipfracs),              global_step)
        writer.add_scalar("losses/explained_variance", explained_var,                   global_step)
        writer.add_scalar("charts/SPS",                int(global_step / (time.time() - start_time)), global_step)

    # Save final model
    torch.save(
        {"agent_state_dict": agent.state_dict(), "args": vars(args)},
        model_dir / "ppo_final.pt",
    )
    print(f"Model saved → {model_dir / 'ppo_final.pt'}")

    env.close()
    writer.close()
