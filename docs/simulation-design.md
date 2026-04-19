# Simulation Design Choices: Realism vs. Channel Assignment Isolation

This document records the deliberate design decisions in the NS-3 simulation and
explains the tension between simulation realism and isolating the channel assignment
learning problem.

---

## Design Philosophy

The simulation is intentionally designed to **stress-test channel assignment** rather
than to model a statistically average WLAN deployment. Each simplification below is
a conscious trade-off: reducing realism in exchange for a cleaner, more interpretable
RL learning signal. This is standard methodology in RL benchmarking — the environment
should make the target behaviour (good channel selection) clearly rewarded and clearly
differentiated from bad behaviour.

---

## 1. AP Grid Spacing

| Parameter        | Current value | Typical real-world range       |
| ---------------- | ------------- | ------------------------------ |
| AP spacing       | 10 m          | 5–15 m (dense)  /  15–40 m (office) |
| Deployment model | 3×2 grid      | Irregular, building-constrained |

**Current choice**: 10 m — dense indoor deployment (conference hall, stadium concourse).

**Realism impact**: At 10 m with an 8 m STA ring, STAs from adjacent BSSs overlap
significantly. This creates genuine OBSS (overlapping BSS) interference even on
different channels — a harder and more realistic version of the channel assignment
problem than the previous 60 m spacing, which only produced interference when APs
were explicitly co-channel.

**Previous value**: 60 m — more representative of outdoor hotspot or warehouse
deployment. Produced clean interference only in the co-channel case, making the
learning problem easier and less representative of "dense Wi-Fi."

**Isolation trade-off**: A fixed grid with equal spacing removes building topology,
irregular AP placement, and coverage holes. Real deployments rarely have APs on a
perfect grid. However, a grid provides a reproducible, symmetric worst-case that
is easy to reason about.

---

## 2. STA Ring Radius

| Parameter     | Current value | Comment                                |
| ------------- | ------------- | -------------------------------------- |
| Ring radius   | 8 m           | Exceeds half the 10 m AP spacing       |
| Mobility      | Static (none) | `ConstantPositionMobilityModel`        |

**Current choice**: 8 m radius kept unchanged after reducing AP spacing to 10 m.
This means STAs from adjacent BSSs physically overlap — a STA associated with AP0
may be only 2 m from AP1.

**Realism impact**: Physically plausible — devices in a dense venue genuinely sit
closer to a neighbouring AP than their own. However, in a real network, such a device
would re-associate to the closer AP. This is prevented by `WifiStaticSetupHelper::
SetStaticAssociation`.

**Static association justification**: Fixing association isolates the channel
selection variable. If association were dynamic, the agent would need to learn a
combined channel + association policy, confounding the experiment. Static association
is a standard assumption in channel assignment RL literature.

**Alternative**: Reducing to 4 m radius would keep all STAs within their own cell
boundary (half of 10 m spacing), producing a cleaner cell model. The interference
would still exist from adjacent-cell STAs whose rings reach into neighbouring cells.

---

## 3. Traffic Model

| Parameter        | Current value   | Realistic office range              |
| ---------------- | --------------- | ----------------------------------- |
| Traffic type     | UDP CBR         | Mixed HTTP / video / VoIP           |
| Rate per STA     | 4 Mbps          | 1–5 Mbps average (video-heavy office)|
| Packet size      | 1000 bytes      | Varies (VoIP ~200 B, HTTP ~1500 B)  |
| Direction        | Downlink only   | Asymmetric (mostly downlink)        |
| Total offered load (6 AP × 16 STA) | 384 Mbps | Deliberately above PHY ceiling (324 Mbps) |

**Current choice**: Saturating CBR UDP at 4 Mbps/STA — intentional overload. The
offered load (384 Mbps) exceeds the 802.11ax HeMcs7 PHY capacity (≈324 Mbps),
ensuring channels are always congested.

**Realism impact**: Real enterprise WLANs rarely sustain 4 Mbps/device
simultaneously. More realistic aggregate per-device: 1–2 Mbps (video conferencing
mix). A saturating load overstates how often the network is congested.

**Isolation justification**: Saturation maximises the performance gap between good
and bad channel assignments. Under light load, almost any channel assignment achieves
acceptable performance — the agents would show little differentiation and the reward
signal would be weak. Saturation ensures the channel selection decision always
matters, producing a strong, consistent learning signal.

**Paper note**: The reference paper (Alauthman & Shraa, IEEE Access 2025) does not
specify the per-STA traffic rate. The 4 Mbps/STA saturating load is an independent
design decision in this implementation, not replicated from the paper.

---

## 4. Rate Adaptation (Wi-Fi Manager)

| Parameter      | Current value              | Realistic alternative           |
| -------------- | -------------------------- | ------------------------------- |
| Station manager| `ConstantRateWifiManager`  | `MinstrelHtWifiManager` (Linux) |
| Data MCS       | HeMcs7 (fixed)             | Adaptive (SNR-based)            |
| Control rate   | OfdmRate24Mbps (fixed)     | Fixed (standard)                |

**Current choice**: Fixed MCS (`ConstantRateWifiManager` at HeMcs7). Every packet
is transmitted at the same rate regardless of channel conditions. If the PHY cannot
decode the packet, it is dropped — counted as interference.

**Realism impact**: Real devices use adaptive rate control (Minstrel on Linux) —
they step down to lower MCS under interference, achieving lower throughput but fewer
drops. This simulation produces a binary outcome: either the packet succeeds at full
rate, or it fails entirely.

**Isolation justification**: `MinstrelHtWifiManager` performs its own probing by
randomly trying different MCS rates every few frames. This introduces variation into
the reward that is unrelated to the agent's channel decisions, making it harder for
the agent to learn the channel→reward mapping. Constant rate keeps the simulation's
response to channel assignment deterministic.

**`IdealWifiManager` as a middle ground**: Adapts MCS to SNR perfectly and
deterministically, without Minstrel's probing noise. Would be a more realistic
upgrade than constant rate while maintaining a clean reward signal. Would require
rerunning all experiments as throughput numbers would change.

---

## 5. Channel / Propagation Model

| Parameter         | Current value                          | Realistic alternative               |
| ----------------- | -------------------------------------- | ----------------------------------- |
| Channel type      | `MultiModelSpectrumChannel`            | Same (correct for inter-channel)    |
| Path loss         | Log-distance (exponent 3.0, ref 1 m)  | ITU-R P.1238 or TGax D-model        |
| Shadowing         | None                                   | Log-normal (~7 dB std dev)          |
| Multipath/fading  | None                                   | Frequency-selective (TGax D-model)  |
| Wall attenuation  | None                                   | ~5–15 dB per wall                   |

**Current choice**: Simple log-distance path loss with default NS-3 parameters.
No shadowing, no fading, no building topology.

**Realism impact**: The absence of shadowing and fading makes the environment fully
deterministic given a fixed channel assignment — the same channel always produces the
same interference level. Real deployments have significant shadowing variance (~7 dB
std dev) and multipath that changes both path loss and effective SNR.

**What the model does correctly**: `MultiModelSpectrumChannel` correctly handles
inter-channel isolation — signals on different 5 GHz channels do not interfere with
each other. This is the core mechanism the RL agent exploits and it is modelled
accurately.

**Isolation justification**: Shadowing and fading would add stochasticity to the
reward that the agent cannot control — channel assignment would produce variable
outcomes even in identical configurations. This would require more training steps
and make it harder to verify convergence. The deterministic channel model allows
reproducible experiments with fewer seeds.

---

## 6. Channel Space (5 GHz Only vs Dual-Band)

| Parameter             | Current value          | Paper / realistic alternative              |
| --------------------- | ---------------------- | ------------------------------------------ |
| Agent channel space   | 25 × 5 GHz channels    | Dual-band (2.4 + 5 GHz)                    |
| Action space per AP   | `Discrete(25)`         | `Discrete(28)` (US) / `Discrete(29)` (EU) |
| 2.4 GHz in C++        | Defined but locked out | Indices 0–10 in `sim-env.h`                |

**Current choice**: The Python wrapper (`wifi_spectrum_env.py`) applies a fixed
offset (`_ch_offset = 11`) that maps action index 0 → global channel index 11,
accessing only the 5 GHz block. The 2.4 GHz channels defined in `sim-env.h` are
fully implemented in C++ but never selected by the agent.

**Realism impact**: Real 802.11ax APs operate on both 2.4 GHz and 5 GHz. The paper
(Alauthman & Shraa 2025) describes a dual-band environment. Exposing both bands would
better match the paper's scenario — an agent that can assign APs to either band has
more flexibility to avoid interference.

**Why it is not implemented yet — the 2.4 GHz channel list is incorrect**:
`sim-env.h` defines `k24GHzCh = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}` — all 11
channels. In 20 MHz planning, 2.4 GHz channels overlap heavily: only **3 are
non-overlapping in the US** (1, 6, 11) and **4 in Europe** (1, 5, 9, 13). Treating
all 11 as independent would cause NS-3's spectrum channel to silently miscalculate
interference between channels that physically overlap — no crash, but quietly wrong
results.

**Correct fix required before exposing dual-band**:

1. Replace `k24GHzCh` in `sim-env.h`:
   ```cpp
   // US plan — 3 non-overlapping 20 MHz channels
   static constexpr std::array<uint8_t, 3> k24GHzCh{1, 6, 11};
   ```
2. Update `GetChannelFromIdx`: indices 0–2 → 2.4 GHz, indices 3–27 → 5 GHz (28 total).
3. In `wifi_spectrum_env.py`: set `_ch_offset = 0`, `_num_channels = 28`.

**Action space impact**: Expanding from 25 to 28 channels per AP grows the joint
space from $25^6 \approx 244M$ to $28^6 \approx 481M$ — roughly 2×. In practice
agents are likely to learn that 5 GHz dominates (higher throughput at HeMcs7), so
the 2.4 GHz options may remain underused unless the reward explicitly values band
diversity.

**Isolation trade-off**: A mixed-band action space adds band selection as a degree
of freedom on top of channel selection, making the learned policy harder to
interpret. 5 GHz only keeps the action space smaller and results more comparable to
the constrained pilot.

---

## Summary

| Design choice            | Realism gap | Impact on RL training                      | Recommended change?                                      |
| ------------------------ | ----------- | ------------------------------------------ | -------------------------------------------------------- |
| AP spacing (10 m)        | Low–medium  | Dense OBSS — harder problem                | No — good balance                                        |
| STA ring (8 m)           | Medium      | Overlapping cells — realistic interference | Optional: reduce to 4 m for cleaner cells                |
| Saturating CBR traffic   | Medium      | Strong, consistent reward signal           | No — appropriate for benchmarking                        |
| Constant rate (HeMcs7)   | Medium      | Deterministic reward                       | No — keeps signal clean; `IdealWifiManager` if upgrading |
| Log-distance, no fading  | High        | Fully deterministic                        | Consider for future work with more timesteps             |
| 5 GHz only (no 2.4 GHz)  | Medium      | Smaller, cleaner action space              | Fix C++ channel list first; then expose if paper requires|

The **most impactful realism upgrade** for a future experiment would be adding
log-normal shadowing (NS-3 `RandomPropagationLossModel` or `ThreeLogDistancePropagationLossModel`)
combined with increased timesteps to compensate for the added variance.

---

## 7. Observation Feature Naming: `link_quality` vs CQI vs RSSI

The fourth per-AP observation feature is named `link_quality` in this codebase.
The paper uses the label "CQI"; the OBSS/PD mechanism (Section 6 above) operates on
RSSI. These are three distinct concepts:

### RSSI (Received Signal Strength Indicator)

A raw physical-layer measurement of received signal power, expressed in dBm. It is
measured at the antenna before any decoding occurs. In this simulation RSSI is used
exclusively inside NS-3's `ConstantObssPdAlgorithm`: each received PPDU's RSSI is
compared against the `ObssPdLevel` threshold (default −72 dBm); frames below the
threshold from a different BSS are suppressed to allow spatial reuse. RSSI is **not
exposed to the RL agent** because it is an input to a physical process, not an
outcome — with fixed topology and power it would be constant every step and carry no
useful decision signal.

### CQI (Channel Quality Indicator)

The 3GPP (LTE/5G) definition of CQI is a 4-bit feedback index (0–15) that a UE
reports to its base station to request a specific Modulation and Coding Scheme.
**CQI is not a native 802.11 (Wi-Fi) metric** — the 802.11 standard has no
equivalent feedback mechanism. The paper (Alauthman & Shraa, IEEE Access 2025) defines
it as:

> *"CQI_t: Channel Quality Indicator based on historical throughput and error rates."*

No formula is given. The description implies a composite of throughput history and
error rate over multiple past steps, but the exact computation is unspecified.

### `link_quality` (this implementation)

The fourth observation feature is the **packet delivery ratio (PDR)** over the last
decision interval, scaled to [0, 100]:

```
link_quality = 100 × Δrx / (Δrx + drops)   [falls back to 50 when idle]
```

where `Δrx` is the number of successfully received packets and `drops` is the number
of PHY-layer RX failures in the interval (counted via NS-3's `PhyRxDrop` trace).

This is a **composite outcome** that reflects both signal quality and interference
together — a low value means the channel is bad (whether from weak signal, collisions,
or OBSS interference). It approximates the paper's "error rates" component of CQI,
but omits the throughput history component the paper implies (the paper's definition
is "historical throughput and error rates" — no formula is given). The name
`link_quality` is more accurate than "CQI" because:

1. It is implementation-defined, not the 3GPP standard.
2. It is computed from packet outcomes (layer 2), not signal measurements (layer 1).
3. It is distinct from RSSI, which operates at layer 1 pre-decoding.

### Why `link_quality` is sufficient for the RL agent

The agent's goal is to pick channels that result in high PDR. `link_quality` directly
measures that outcome. RSSI would add value only for power control (fixed in this sim)
or mobility prediction (static topology). RSSI is not included in the observation
vector.
