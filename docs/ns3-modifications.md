# NS-3 Modifications

## The Core Problem

The RL environment requires switching Wi-Fi channels **at runtime, mid-simulation**, on every decision step. This is something NS-3's 802.11 stack was never designed for — it was built for normal station-managed roaming (where one device decides to move to a better AP), not for an external controller synchronously reassigning all APs and their STAs at regular 100ms intervals.

This created four distinct failure modes that had to be solved.

---

## The Four Fixes

### 1. STA Disassociation (`src/wifi/model/sta-wifi-mac.h`, `sta-wifi-mac.cc`)

**Problem:** When the PHY retunes, `StaWifiMac` interpreted it as the AP disappearing and triggered a full 802.11 re-association handshake. Data flow stopped during the handshake, making observations invalid.

**Fix:** Added `SetPreserveAssocOnChannelSwitch()` — when the RL controller is managing the switch, the STA is told to skip disassociation since it knows the AP moved with it. Gated by a `m_preserveAssocOnChannelSwitch` flag (default `false`, preserving normal NS-3 behaviour).

```cpp
// sta-wifi-mac.cc — NotifyChannelSwitching()
if (IsInitialized() && IsAssociated() && !m_preserveAssocOnChannelSwitch)
{
    Disassociated();
}
```

---

### 2. Station Manager Reset (`src/wifi/model/wifi-mac.h`, `wifi-mac.cc`)

**Problem:** Every channel switch unconditionally called `stationManager->Reset()`, wiping all per-peer capability and rate records the AP had built up. The downlink data path silently broke every step.

**Fix:** Added `SetPreserveStationMgrOnChannelSwitch()` — intra-band switches preserve the records; cross-band switches (which would make 5 GHz records invalid on a 2.4 GHz PHY) still trigger a reset. The current PHY band is tracked in `m_lastKnownPhyBand` to detect band changes.

```cpp
// wifi-mac.cc — NotifyChannelSwitching()
const bool bandChanged = (prevBand == WIFI_PHY_BAND_UNSPECIFIED || prevBand != currentBand);
if (!m_preserveStationMgrOnChannelSwitch || bandChanged)
{
    GetLink(linkId).stationManager->Reset();
}
```

---

### 3. ACK Race Condition (`src/wifi/model/frame-exchange-manager.h`, `.cc`, `qos-frame-exchange-manager.cc`)

**Problem:** With 2ms packet intervals, an ACK is almost always pending in the SIFS queue (~16 µs) when a channel switch fires. The PHY enters `SWITCHING` state, then the ACK fires and tries to `SwitchToTx()` — causing `NS_FATAL_ERROR`.

**Fix:** The pending ACK event is now tracked as `m_sendAckEvent` and cancelled synchronously when `NotifySwitchingStartNow()` fires. Additionally, `SendNormalAck()` checks `m_phy->IsStateSwitching()` and drops the ACK silently if a switch is in progress.

```cpp
// frame-exchange-manager.cc — SendNormalAck()
if (m_phy->IsStateSwitching())
{
    NS_LOG_DEBUG("SendNormalAck: PHY switching channel, dropping ACK");
    return;
}

// frame-exchange-manager.cc — NotifySwitchingStartNow()
m_sendAckEvent.Cancel();  // cancel before deferred Reset()
```

---

### 4. Interference Helper Abort (`src/wifi/model/interference-helper.cc`)

**Problem:** If a packet was mid-reception when the channel switched, the NI (noise+interference) record for that band was cleared. The helper then hit `NS_ABORT_IF` trying to look up a record that no longer existed, crashing the simulation outright.

**Fix:** When the record is missing (indicating a mid-reception channel switch), populate minimal start/end markers and return zero signal strength — the packet fails to decode cleanly rather than crashing.

```cpp
// interference-helper.cc — CalculateNoiseInterferenceW()
if (it == niIt->second.end())
{
    // Channel switched mid-reception: return noise floor so decode fails cleanly.
    auto& ni = nis[band];
    ni.emplace(event->GetStartTime(), NiChange(Watt_u{0}, event));
    ni.emplace(event->GetEndTime(),   NiChange(Watt_u{0}, event));
    return noiseInterference;
}
```

---

## Why Extend NS-3 Rather Than Work Around It

The alternative would have been to avoid switching channels mid-episode entirely — either restart NS-3 for every single step (one process per action), or add long guard intervals to let ACKs drain before switching. Both were rejected:

- **Per-step restart** would have made each training step take seconds instead of milliseconds, making 10,000-step training runs completely infeasible on available hardware.
- **Guard intervals** would have hidden the real channel transition physics from the agent's observations, degrading simulation fidelity.
- **Python-layer workarounds** were impossible for crashes 3 and 4 — `NS_FATAL_ERROR` and `NS_ABORT_IF` terminate the process immediately with no recovery path from Python.

The root cause in all four cases was that NS-3's WiFi model made hard assumptions (association is always STA-initiated, station manager is always valid after a switch, ACKs are never in flight during a switch) that are true for normal roaming but break under RL control where switches are externally forced. Extending NS-3 with explicit opt-in flags was the minimal, correct solution — it preserves all normal NS-3 behaviour by default and only changes behaviour when the RL environment explicitly requests it.

---

## Modified Files

| File                                           | Lines changed  | Purpose                                         |
| ---------------------------------------------- | -------------- | ----------------------------------------------- |
| `src/wifi/model/sta-wifi-mac.h`                |       +13      | Flag declaration + setter declaration           |
| `src/wifi/model/sta-wifi-mac.cc`               |       +8       | Setter implementation + disassoc guard          |
| `src/wifi/model/wifi-mac.h`                    |       +17      | Flag + band tracker declarations + setter       |
| `src/wifi/model/wifi-mac.cc`                   |       +29      | Conditional reset logic + band initialisation   |
| `src/wifi/model/frame-exchange-manager.h`      |       +1       | `m_sendAckEvent` member                         |
| `src/wifi/model/frame-exchange-manager.cc`     |       +17      | ACK tracking, switching guard, cancel on switch |
| `src/wifi/model/qos-frame-exchange-manager.cc` |       +1       | ACK event tracking (QoS path)                   |
| `src/wifi/model/interference-helper.cc`        |       +19      | Missing-band graceful fallback                  |
