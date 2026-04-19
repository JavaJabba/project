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
    learning_rate:   float = 1e-3    # raised: prior LR left clipfrac at 0.6% (need ~10%)
    num_steps:       int   = 512     # shorter rollout → more update iterations at 50K steps
    anneal_lr:       bool  = False   # disabled: LR anneals to ~0 too fast at 50K steps
    gamma:           float = 0.99
    gae_lambda:      float = 0.95
    num_minibatches: int   = 4       # → minibatch_size = 512 // 4 = 128
    update_epochs:   int   = 4       # fewer epochs: avoid overfitting single rollout
    norm_adv:        bool  = True
    # Per-AP ratio clipping: clip_coef is applied independently to each AP's ratio,
    # so the standard 0.2 from the paper applies correctly to the factored action space.
    clip_coef:       float = 0.2
    clip_vloss:      bool  = False   # paper uses plain MSE; clipped form suppresses critic
    # ent_coef must be small: with 6 APs the summed entropy ≈ 19 nats (99% of max) and
    # at 0.05 the entropy term is 16-100× larger than pg_loss, completely silencing it.
    ent_coef_start:  float = 0.003   # entropy coefficient annealed from start → end
    ent_coef_end:    float = 0.0003
    vf_coef:         float = 0.5
    max_grad_norm:   float = 0.5
    target_kl: float | None = None  # let per-AP clipping handle trust-region; no early stop  # KL early-stop: guard against large policy updates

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

    Critic : fully independent obs → 128 → Tanh → 128 → Tanh → scalar value.
             Decoupled from the actor: separate weights, updated via its own
             optimizer so that value gradients cannot corrupt policy gradients
             through a shared trunk (gap vs. paper Algorithm 2 L14/L15).
    Actor  : independent trunk (obs → 128 → Tanh → 128 → Tanh) then num_aps
             independent Linear heads, each producing num_channels channel-
             selection logits.  A separate Categorical is formed per AP;
             log-prob and entropy are summed across APs (factored-action
             assumption — valid because each AP decides independently).
    """

    def __init__(self, obs_dim: int, num_aps: int, num_channels: int = 25) -> None:
        super().__init__()
        self.num_aps = num_aps
        self.num_channels = num_channels

        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 128)),
            nn.Tanh(),
            layer_init(nn.Linear(128, 128)),
            nn.Tanh(),
            layer_init(nn.Linear(128, 1), std=1.0),
        )
        # Trunk shared across all AP heads
        self.actor_trunk = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 128)),
            nn.Tanh(),
            layer_init(nn.Linear(128, 128)),
            nn.Tanh(),
        )
        # One output head per AP; small std → near-uniform initial policy
        self.actor_heads = nn.ModuleList([
            layer_init(nn.Linear(128, self.num_channels), std=0.01)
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
            log_prob: (batch, num_aps)  per-AP log-probs under the current policy
            entropy:  (batch,)  sum of per-AP entropies
            value:    (batch, 1)
        """
        trunk  = self.actor_trunk(x)                                            # (batch, 128)
        logits = torch.stack([h(trunk) for h in self.actor_heads], dim=1)       # (batch, num_aps, 36)
        dists  = [Categorical(logits=logits[:, i]) for i in range(self.num_aps)]

        if action is None:
            action = torch.stack([d.sample() for d in dists], dim=1)            # (batch, num_aps)

        log_prob = torch.stack(
            [dists[i].log_prob(action[:, i]) for i in range(self.num_aps)], dim=1
        )                                                                        # (batch, num_aps)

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
    args.minibatch_size = args.batch_size // args.num_minibatches  # 512 // 4 = 128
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

    # Agent & decoupled optimizers (paper Algorithm 2: actor θ and critic ψ updated
    # independently so value gradients don't corrupt policy gradients)
    agent            = Agent(obs_dim, args.num_aps, num_channels).to(device)
    actor_params     = list(agent.actor_trunk.parameters()) + list(agent.actor_heads.parameters())
    critic_params    = list(agent.critic.parameters())
    actor_optimizer  = optim.Adam(actor_params,  lr=args.learning_rate, eps=1e-5)
    critic_optimizer = optim.Adam(critic_params, lr=args.learning_rate, eps=1e-5)

    # Rollout buffers — no num_envs dimension (single env)
    obs      = torch.zeros((args.num_steps, obs_dim), device=device)
    actions  = torch.zeros((args.num_steps, args.num_aps), device=device, dtype=torch.long)
    logprobs = torch.zeros((args.num_steps, args.num_aps), device=device)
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
            logprobs[step] = logprob.squeeze(0)                              # (num_aps,)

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
                    f"  fairness={info['fairness']:.3f}",
                    flush=True,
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
        b_inds    = np.arange(args.batch_size)
        clipfracs: list[float] = []

        # Rollout-level advantage normalisation (paper Algorithm 2, L6):
        # normalise once over the full rollout before splitting into minibatches
        # so all minibatches share the same scale throughout this iteration.
        if args.norm_adv:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Entropy coefficient: linear anneal over training (paper Algorithm 2, L17)
        ent_frac = 1.0 - (iteration - 1.0) / args.num_iterations
        ent_coef = args.ent_coef_end + ent_frac * (args.ent_coef_start - args.ent_coef_end)

        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                mb_inds = b_inds[start : start + args.minibatch_size]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    obs[mb_inds], actions[mb_inds]
                )
                # Per-AP log-ratio and ratio — shape (minibatch, num_aps)
                per_ap_logratio = newlogprob - logprobs[mb_inds]
                per_ap_ratio    = per_ap_logratio.exp()

                with torch.no_grad():
                    old_approx_kl = (-per_ap_logratio).mean()
                    approx_kl     = ((per_ap_ratio - 1) - per_ap_logratio).mean()
                    clipfracs.append(((per_ap_ratio - 1.0).abs() > args.clip_coef).float().mean().item())

                mb_adv = advantages[mb_inds]

                # Per-AP clipped policy loss (paper Algorithm 2, L11)
                # Expand advantage to (minibatch, 1) so it broadcasts over num_aps.
                # Sum over APs then mean over batch — consistent with how entropy is
                # computed (sum of per-AP values), avoids 6× gradient dilution from mean.
                mb_adv_exp = mb_adv.unsqueeze(-1)
                pg_loss = torch.max(
                    -mb_adv_exp * per_ap_ratio,
                    -mb_adv_exp * torch.clamp(per_ap_ratio, 1 - args.clip_coef, 1 + args.clip_coef),
                ).sum(dim=1).mean()

                # Actor update: policy loss + entropy bonus (paper L14)
                # Decoupled from critic: actor_optimizer only touches actor params.
                actor_loss = pg_loss - ent_coef * entropy.mean()
                actor_optimizer.zero_grad()
                actor_loss.backward(retain_graph=True)
                nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm)
                actor_optimizer.step()

                # Value loss: plain MSE (paper Algorithm 2, L12 — no clipping)
                newvalue = newvalue.view(-1)
                v_loss = 0.5 * ((newvalue - returns[mb_inds]) ** 2).mean()

                # Critic update: value loss only (paper L15)
                critic_optimizer.zero_grad()
                v_loss.backward()
                nn.utils.clip_grad_norm_(critic_params, args.max_grad_norm)
                critic_optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break

        entropy_loss = entropy.mean()  # last minibatch value — for logging

        # Diagnostics logged once per iteration
        # explained_var: how well the value function explains the actual returns
        y_pred = values.detach().cpu().numpy()
        y_true = returns.detach().cpu().numpy()
        var_y  = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        writer.add_scalar("charts/ent_coef",          ent_coef,                            global_step)
        writer.add_scalar("charts/learning_rate",      actor_optimizer.param_groups[0]["lr"], global_step)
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
