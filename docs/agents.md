# Agent Reference

Covers `python/agents/ppo.py` and `python/agents/dqn.py`.

Both follow the [CleanRL](https://docs.cleanrl.dev) single-file pattern: one `@dataclass Args`, one network class, one training loop, all in a single importable module.

---

## Shared Conventions

### Environment
Both agents operate on a single `WifiSpectrumEnv` instance (one NS-3 subprocess per run).

- **Observation**: `Box((num_aps * 4,), float32)` — `[I, Q, D, CQI]` for each AP
- **Action**: `MultiDiscrete([25] * num_aps)` — one of 25 5 GHz channels per AP, decided independently
- **Reward**: `0.2·(T/T_max) + 0.2·Jain − 0.6·(mean_I/100)` where T is **absolute** aggregate throughput

### Factored action space
All AP heads in both networks operate on the **same shared global observation**. Each head produces an independent decision for its AP. Joint-action enumeration is never used.

### Run naming & artifact paths
```
run_name  = {exp_name}__{num_aps}ap__{seed}__{unix_timestamp}
logs      → experiments/logs/{run_name}/       (TensorBoard)
model     → experiments/models/{run_name}/     (.pt checkpoint)
```

### Logging (both agents)
- `log_step_metrics(writer, info, global_step)` — called at **every** environment step
- `log_episode_summary(writer, ep_rewards, ep_infos, episode)` — called at every episode boundary

---

## PPO (`python/agents/ppo.py`)

### Algorithm overview
Proximal Policy Optimisation with GAE advantage estimation and clipped surrogate objective. On-policy: collects a full rollout then updates before discarding experience.

### Hyperparameters (`Args`)

The table below shows the values used in the constrained pilot sweep. Code defaults differ for `num_steps` and `num_minibatches`.

| Parameter         | Pilot value | Notes                                |
| ----------------- | ----------- | ------------------------------------ |
| `learning_rate`   | `3e-4`      | Annealed linearly to 0               |
| `num_steps`       | `100`       | One full episode per rollout         |
| `num_minibatches` | `4`         | → minibatch size = 100 // 4 = **25** |
| `update_epochs`   | `10`        | PPO epochs per rollout               |
| `clip_coef`       | `0.2`       | PPO clip range                       |
| `gae_lambda`      | `0.95`      | GAE λ                                |
| `gamma`           | `0.99`      | Discount                             |
| `ent_coef`        | `0.01`      | Entropy bonus                        |
| `vf_coef`         | `0.5`       | Value loss weight                    |
| `max_grad_norm`   | `0.5`       | Gradient clip                        |
| `anneal_lr`       | `True`      | Linear LR decay                      |

### Network: `Agent(obs_dim, num_aps)`

```
Critic      : obs_dim → Linear(64) → Tanh → Linear(64) → Tanh → Linear(1)
Actor trunk : obs_dim → Linear(64) → Tanh → Linear(64) → Tanh           (shared)
Actor heads : 64 → Linear(25)   × num_aps                               (ModuleList)
```

All layers use orthogonal initialisation. Actor heads use `std=0.01` for near-uniform initial policy.

#### `get_action_and_value(x, action=None)`

```
Input  x      : (batch, obs_dim)
Input  action : (batch, num_aps) int64  [optional — used during update]

trunk  = actor_trunk(x)                         # (batch, 64)
logits = stack([head(trunk) for heads], dim=1)  # (batch, num_aps, 25)
dists  = [Categorical(logits[:,i]) for i in range(num_aps)]

action   : sample from each dist            → (batch, num_aps) int64
log_prob : sum of per-AP log_probs          → (batch,)
entropy  : sum of per-AP entropies          → (batch,)
value    : critic(x)                        → (batch, 1)
```

Summing log-probs is correct under the factored-action independence assumption.

### Training loop

```
for iteration in range(num_iterations):
    ┌── Rollout (num_steps steps) ────────────────────────────────────────┐
    │   action, logprob, _, value = agent.get_action_and_value(obs)       │
    │   obs, reward, done, info   = env.step(action)                      │
    │   log_step_metrics(writer, info, global_step)                       │
    │   if done: log_episode_summary(...); env.reset()                    │
    └─────────────────────────────────────────────────────────────────────┘
    GAE advantage estimation (reversed loop over rollout)
    ┌── Update (update_epochs × num_minibatches) ─────────────────────────┐
    │   for each minibatch (shuffled):                                    │
    │     recompute log_prob, entropy, value                              │
    │     pg_loss  = clipped surrogate (PPO-clip)                         │
    │     v_loss   = clipped value loss                                   │
    │     loss     = pg_loss − ent_coef·entropy + vf_coef·v_loss          │
    │     backward + clip_grad_norm + step                                │
    │   early stop if approx_kl > target_kl (disabled by default)         │
    └─────────────────────────────────────────────────────────────────────┘
torch.save({"agent_state_dict": ..., "args": ...}, "ppo_final.pt")
```

### Checkpoint format
```python
{
    "agent_state_dict": agent.state_dict(),   # all weights
    "args": vars(args),                        # full hyperparameter dict
}
```
Load with:
```python
ckpt  = torch.load("ppo_final.pt")
agent = Agent(obs_dim, num_aps)
agent.load_state_dict(ckpt["agent_state_dict"])
```

---

## DQN (`python/agents/dqn.py`)

### Algorithm overview
Deep Q-Network with ε-greedy exploration, experience replay, and a hard target network. Off-policy: transitions are stored in a replay buffer and sampled uniformly for each update.

### Hyperparameters (`Args`)

| Parameter                  | Value    | Notes                                   |
| -------------------------- | -------- | --------------------------------------- |
| `learning_rate`            | `1e-4`   | Adam, no annealing                      |
| `buffer_size`              | `10_000` | Circular replay buffer                  |
| `batch_size`               | `64`     | Transitions per update                  |
| `start_e`                  | `0.9`    | Initial ε                               |
| `end_e`                    | `0.01`   | Final ε                                 |
| `exploration_fraction`     | `0.5`    | Fraction of total_timesteps for ε decay |
| `learning_starts`          | `1_000`  | Steps before first gradient update      |
| `train_frequency`          | `4`      | Update every N steps                    |
| `target_network_frequency` | `100`    | Hard target copy every N steps          |
| `gamma`                    | `0.99`   | Discount                                |

### Network: `QNetwork(obs_dim, num_aps)`

```
Trunk : obs_dim → Linear(128) → ReLU → Linear(128) → ReLU   (shared)
Heads : 128 → Linear(25)  × num_aps                          (ModuleList)
```

#### `forward(x)` → `(batch, num_aps, 25)`
```
feat = trunk(x)                              # (batch, 128)
return stack([head(feat) for heads], dim=1)  # (batch, num_aps, 25)
```

### ε schedule: `linear_schedule(start_e, end_e, duration, t)`
Linear decay from `start_e` to `end_e` over `duration` steps; flat at `end_e` after.
```python
slope = (end_e - start_e) / duration
return max(slope * t + start_e, end_e)
```

At 10,000 total timesteps with `exploration_fraction=0.5`, ε reaches 0.01 at step 5,000
(episode ~50), making the first 50 episodes exploratory and the last 50 fully greedy.

### Training loop

```
for global_step in range(total_timesteps):
    ┌── Action selection ─────────────────────────────────────────────────┐
    │   ε = linear_schedule(...)                                          │
    │   if random() < ε: action = env.action_space.sample()              │
    │   else:            action = q_network(obs).argmax(dim=2)           │
    └─────────────────────────────────────────────────────────────────────┘
    obs, reward, done, info = env.step(action)
    rb.add(obs, action, reward, next_obs, done)
    log_step_metrics(writer, info, global_step)
    if done: log_episode_summary(...); env.reset()

    if global_step >= learning_starts:
        if global_step % train_frequency == 0:
            ┌── TD update ────────────────────────────────────────────────┐
            │   obs_b, act_b, rew_b, nobs_b, done_b = rb.sample(64)      │
            │   target_max = target_network(nobs_b).max(dim=2).values     │
            │                                          # (B, num_aps)     │
            │   td_target  = rew_b[:,None] + γ·target_max·(1−done_b[:,None])│
            │   current_q  = q_network(obs_b)                             │
            │                .gather(2, act_b[:,: ,None]).squeeze(2)      │
            │   loss = MSE(current_q, td_target)  # averaged over B×APs  │
            │   backward + step                                           │
            └─────────────────────────────────────────────────────────────┘
        if global_step % target_network_frequency == 0:
            target_network.load_state_dict(q_network.state_dict())

torch.save({"q_network_state_dict": ..., "args": ...}, "dqn_final.pt")
```

### TD target broadcasting
The environment returns a **single scalar reward** per step (not per-AP). To compute a TD target for each AP's head independently, the scalar reward and done flag are broadcast across the AP dimension:
```python
td_target = rew_b.unsqueeze(1) + gamma * target_max * (1.0 - done_b.unsqueeze(1))
#           (B, 1)               (B, num_aps)           (B, 1)
# result: (B, num_aps)
```

### Checkpoint format
```python
{
    "q_network_state_dict": q_network.state_dict(),
    "args": vars(args),
}
```
Load with:
```python
ckpt    = torch.load("dqn_final.pt")
q_net   = QNetwork(obs_dim, num_aps)
q_net.load_state_dict(ckpt["q_network_state_dict"])
```

---

## PPO vs DQN — Key Differences

| Property               | PPO                                 | DQN                             |
| ---------------------- | ----------------------------------- | ------------------------------- |
| Learning paradigm      | On-policy                           | Off-policy                      |
| Experience reuse       | No (rollout discarded after update) | Yes (replay buffer)             |
| Exploration            | Stochastic policy (entropy bonus)   | ε-greedy (explicit schedule)    |
| Network width          | 64 hidden units                     | 128 hidden units                |
| Updates per episode    | 10 epochs × 4 minibatches = 40      | ~25 (100 steps ÷ train_freq 4)  |
| Stability at 10k steps | Stable but slow to improve          | Faster signal, risk of collapse |

---

## Supporting Utilities

### `python/utils/replay_buffer.py` — `ReplayBuffer`

Circular buffer used exclusively by DQN.

```python
rb = ReplayBuffer(capacity=10_000, obs_dim=24, num_aps=6, device=device)
rb.add(obs, action, reward, next_obs, done)
obs_b, act_b, rew_b, nobs_b, done_b = rb.sample(batch_size=64)
```

- `action` stored as `(capacity, num_aps)` int64 — one integer channel index per AP
- Samples are returned as PyTorch tensors on the specified device
- Wraps circularly when full; uniform random sampling

### `python/utils/callbacks.py`

Two functions called by both agents:

| Function                  | When called         | What it logs                                                             |
| --------------------------|---------------------|--------------------------------------------------------------------------|
| `log_step_metrics`        | Every decision step | throughput, mean_delay, fairness, packet_loss, mean_interference         |
| `log_episode_summary`     | Episode boundary    | mean/std/min/max reward, throughput, fairness, interference (10 metrics) |
