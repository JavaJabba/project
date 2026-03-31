# Test Coverage

## Overview

The project has four distinct layers of testing. Our custom pytest suite lives in `tests/` and covers the environment and reward logic. Gymnasium's built-in checker and NS-3's own test runner provide additional validation of the framework dependencies we rely on.

---

## Custom Test Suite (`tests/`)

38 tests across 4 files. The test session is kept under 60 seconds by using session-scoped fixtures — each NS-3 process variant is launched **once** per `pytest` invocation and shared across all tests that need it.

### `tests/test_reward.py` — 12 tests (no NS-3 required)

Tests `_calc_reward()` and `_build_info()` in complete isolation. No NS-3 process is started.

Reward formula under test:
```
r = 0.5·(ΔT / T_max) + 0.3·Jain(per_ap_throughput) − 0.2·(mean_I / 100)
```

| Test                                   | What it checks                                                    |
| -------------------------------------- | ----------------------------------------------------------------- |
| `test_idle_is_0_3`                     | Idle state (ΔT=0, I=0, Jain guard) → exactly 0.3                  |
| `test_max_is_0_8`                      | Max throughput, Jain=1, I=0 → exactly 0.8                         |
| `test_full_interference_is_0_1`        | ΔT=0, I=100 → exactly 0.1                                         |
| `test_worst_case_is_0_1`               | Combined worst case → 0.1                                         |
| `test_jain_guard_no_zero_division`     | All-zero per-AP throughput does not raise ZeroDivisionError       |
| `test_jain_skewed_gives_0_25`          | Jain([10,0,0,0]) = 0.25, exact formula check                      |
| `test_fair_beats_unfair_same_total`    | Equal total throughput — fair split beats skewed split            |
| `test_clip_positive`                   | 10×T_max clamped to same reward as exactly T_max                  |
| `test_clip_negative`                   | Large negative ΔT clamped symmetrically                           |
| `test_component_keys`                  | `reward_components` dict has exactly the three expected keys      |
| `test_components_sum_equals_reward` ×5 | Components sum to total reward across 5 parametrized input combos |
| `test_idle_0_3_for_all_num_aps` ×5     | Idle reward is 0.3 regardless of `num_aps` (parametrized 4–8)     |

### `tests/test_wifi_spectrum_env.py` — 8 tests (NS-3 integration)

Tests the raw NS-3 bridge using session-scoped fixtures (`obs_sep`, `obs_coch`, `obs_sep_dup`, `obs_sep_seed_b`). NS-3 is launched once per variant and reused across all tests.

| Test                                           | What it checks                                                                              |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------- |
| `test_initial_obs`                             | Initial observation has all required fields, step=0, done=False, correct array lengths      |
| `test_step_protocol`                           | Step counter increments correctly; `done=True` only at the final step                       |
| `test_metric_ranges`                           | Interference/CQI ∈ [0,100], delay ∈ (0,500], throughput positive, per-AP sum matches total  |
| `test_separate_channels_zero_interference`     | Separate 5 GHz channels produce zero inter-BSS interference                                 |
| `test_co_channel_higher_interference`          | Co-channel assignment raises mean interference vs separate channels                         |
| `test_separate_throughput_at_least_co_channel` | Separate channels throughput ≥ co-channel throughput                                        |
| `test_same_seed_deterministic`                 | Same seed produces bit-identical throughput and delay across two independent NS-3 processes |
| `test_different_seed_produces_different_obs`   | Different seeds produce at least one differing observation                                  |

### `tests/test_gymnasium_env.py` — 16 tests (Gymnasium API compliance)

Tests `WifiSpectrumEnv` through the full Gymnasium `reset()` / `step()` interface.

| Test                                          | What it checks                                                                                          |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `test_spaces_scale_with_num_aps` ×5           | Observation shape `(num_aps×4,)`, action shape `(num_aps,)`, `nvec=[25]*num_aps` — parametrized 4–8 APs |
| `test_observation_space_bounds`               | Exact low/high bounds for interference, queue, delay, CQI                                               |
| `test_reset_contract`                         | Returns `(np.float32 ndarray, info)`, obs in space, all info keys present, reward=0.0, step=0           |
| `test_reset_rezeroes_counter`                 | `_episode_step` resets to 0 on second `reset()`                                                         |
| `test_step_contract`                          | Correct 5-tuple types, truncated=False, obs in space, info keys                                         |
| `test_step_raises_without_reset`              | `RuntimeError` raised if `step()` called without prior `reset()`                                        |
| `test_sampled_action_produces_valid_obs`      | Random sampled action still produces obs within observation space                                       |
| `test_terminated_at_last_step`                | Not terminated early; terminated exactly at `steps`                                                     |
| `test_full_episode_loop`                      | `while not terminated` loop runs exactly `steps` iterations                                             |
| `test_same_seed_deterministic`                | Two parallel env instances with same seed produce identical obs at every step                           |
| `test_different_seeds_differ`                 | Different seeds → different obs                                                                         |
| `test_info_consistency`                       | Components sum == reward, throughput == sum of per-AP, fairness ∈ [0,1]                                 |
| `test_context_manager_cleanup`                | `_bridge` is None after `with` block exits                                                              |
| `test_close_idempotent`                       | Calling `close()` twice does not raise                                                                  |
| `test_cleanup_on_exception`                   | Bridge cleaned up even if exception raised inside `with` block                                          |
| `test_separate_reward_higher_than_co_channel` | End-to-end reward higher for separate channels than co-channel                                          |

### `tests/test_ns3_comms.py` — 2 tests (pipe protocol smoke test)

Tests the JSON pipe protocol using the lightweight `test-comms` binary, which simulates the protocol without running a real NS-3 wifi simulation.

Test & What it checks
`test_ns3_comms`  All required fields present; step counter; `done` flag; array lengths; monotonically increasing synthetic throughput; clean shutdown
`test_ns3_comms_pytest` The same assertions invoked as a standard pytest test


## `scripts/check_env.py` — Gymnasium Built-in Validator

Running `python3 scripts/check_env.py` invokes `gymnasium.utils.env_checker.check_env`, Gymnasium's own compliance checker. It validates:

- Observation and action space types, dtypes, and bounds
- `reset()` and `step()` return signatures match the API spec
- Info dict conventions
- Render mode handling (the render-mode false-positive warning is suppressed intentionally)

This is a CLI gate, not a pytest test — it exits non-zero on any compliance failure and should be run before training begins.

---

## NS-3 Built-in Test Infrastructure

NS-3 ships its own test runner (`ns-3-dev/test.py`) with each module containing a `test/` subdirectory. These tests validate the simulation engine itself and are run via `./ns3 test`, orthogonal to our pytest suite.

| Module                                | Files          | Covers                                                                                                               |
| ------------------------------------- | -------------- | -------------------------------------------------------------------------------------------------------------------- |
| `src/wifi/test/`                      | 43 `.cc` files | 802.11ax PHY/MAC: block-ack, spectrum WiFi PHY, power-save, inter-BSS, channel access manager, power/rate adaptation |
| `src/internet/test/`                  | Many           | TCP variants (Vegas, BIC, slow-start, timestamps), IPv4/IPv6, global routing                                         |
| `scratch/wifi-spectrum/test-comms.cc` | 1              | Our custom C++ binary that generates synthetic pipe protocol data — used by `test_ns3_comms.py`                      |

---

## Coverage Summary

| Layer                            | Tool                      | Tests                    | NS-3 required           |
| -------------------------------- | ------------------------- | ------------------------ | ----------------------- |
| Reward function (pure math)      | pytest                    | 12                       | No                      |
| NS-3 bridge / simulation physics | pytest (session fixtures) | 10                       | Yes (wifi-spectrum-env) |
| Gymnasium API compliance         | pytest                    | 16                       | Yes                     |
| Pipe protocol smoke test         | pytest                    | 2                        | Yes (test-comms)        |
| Gymnasium standard compliance    | `check_env` script        | —                        | Yes                     |
| NS-3 wifi/internet stack         | `./ns3 test`              | 43+ wifi, hundreds total | Yes                     |

---

## What Is Not Covered and Why It Matters

### 1. Agent Training Logic (PPO and DQN)

**Not covered**: No tests verify that `train.py` produces a valid checkpoint, that the PPO/DQN networks have the correct architecture for the state/action dimensions, or that loss decreases monotonically over training.

**Benefit of covering**: Catch architecture mismatches early (e.g., wrong input dimension after changing `num_aps`) before a multi-hour training run. A smoke test that trains for 100 steps and asserts loss is finite would catch most regressions in the training loop in under 30 seconds.

---

### 2. Sweep Orchestration (`scripts/sweep.py`)

**Not covered**: No test verifies that the sweep config is read correctly, that seeds are varied as expected, or that per-seed checkpoint directories are created. A misconfigured sweep silently produces the wrong number of results.

**Benefit of covering**: A dry-run test with a minimal config (1 seed, 200 timesteps) would verify the full orchestration path — config parsing, subprocess launch, checkpoint saving — without significant wall-clock cost.

---

### 3. `evaluate.py` Baseline Comparison Arithmetic

**Not covered**: No test verifies that the random and fixed-channel baselines use the same topology parameters (`num_aps`, `num_stas`, `steps`, `decision_ms`) as the agent checkpoint, or that the output JSON has the required keys and sensible value ranges.

**Benefit of covering**: Baseline comparison is the core scientific claim of the project. A regression that accidentally uses mismatched parameters would silently skew all results. A test that loads a known checkpoint, runs all three policies, and asserts relative ordering would protect this.

---

### 4. Plot Output Correctness (`make_plots.py`, `plot_results.py`)

**Not covered**: No test checks that the plotting scripts produce output files, that figures have the expected series, or that the JSON summary contains required keys.

**Benefit of covering**: Plotting bugs are often only caught visually. An automated check that the output files exist and the summary JSON validates against a schema catches most regressions without needing to inspect the images.

---

### 5. `NS3Bridge` Error Handling

**Not covered**: No test exercises what happens when the NS-3 binary crashes mid-episode, sends malformed JSON, times out, or the process exits unexpectedly. The current tests only cover the happy path.

**Benefit of covering**: A crashed NS-3 process is the most likely production failure mode. Tests that inject `SIGKILL` into the subprocess, send garbage bytes into the pipe, or use a binary that exits immediately would ensure the bridge cleans up cleanly and raises a meaningful Python exception rather than hanging indefinitely.

---

### 6. Observation Normalisation Stability

**Not covered**: The observation is normalised against fixed bounds (e.g., max delay = 500 ms). No test checks that real NS-3 output never exceeds those bounds at high station counts or under extreme interference, which would silently clip or saturate the state fed to the agent.

**Benefit of covering**: A parametrized integration test with high load (`num_stas=100`, co-channel) that asserts all normalised values remain in `[0, 1]` would validate the bounds before a full training run where out-of-range observations could degrade learning without any error message.

---

### 7. Multi-Seed Reproducibility of Training

**Not covered**: There is no test that trains with two different seeds and verifies that both produce checkpoints with different weights but comparable reward trajectories — confirming that the seed parameter actually affects initialisation and exploration rather than being silently ignored.

**Benefit of covering**: If a seed is accidentally hardcoded somewhere in the agent or environment, all "independent" seeds would produce identical checkpoints, invalidating the statistical analysis in the experiments.

---

### 8. Channel Index Bounds

**Not covered**: No test verifies that the action-to-channel index mapping in `wifi_spectrum_env.py` is consistent with what `ap-controller.cc` expects. A mismatch (e.g., index 24 mapping to channel 161 in Python but 165 in C++) would go undetected until visual inspection of NS-3 output.

**Benefit of covering**: A simple parametrized unit test comparing the Python channel list against a reference fixture extracted from the C++ source would catch any drift between the two sides of the bridge without needing a live NS-3 process.
