/*
 * ap-controller.h
 *
 * Channel switching and PHY interference trace callback for the
 * wifi-spectrum RL environment.
 *
 * SwitchBssChannel / ApplyAction: switch the operating channel of one or
 * all APs (and their associated STAs) in response to an RL action.
 *
 * OnPhyRxDropAt: WifiPhy "PhyRxDrop" trace callback that accumulates the
 * per-AP drop counter used as an interference proxy.
 */
#pragma once

#include "sim-env.h"

#include "ns3/packet.h"

/// PHY RX drop trace callback.  Bound to each AP's WifiPhy "PhyRxDrop"
/// trace via Config::Connect.  Increments rxDropCount for all drop reasons
/// except CHANNEL_SWITCHING, which is an expected artefact of a switch action.
void OnPhyRxDropAt(int                          apIdx,
                   std::string                  context,
                   ns3::Ptr<const ns3::Packet>  packet,
                   ns3::WifiPhyRxfailureReason  reason);

/// Switch the operating channel of AP apIdx (and all its associated STAs)
/// to the channel described by channelIdx (0-35).  No-ops when already on
/// the requested channel+band.
void SwitchBssChannel(int apIdx, int channelIdx);

/// Apply a vector of per-AP channel indices from a parsed RL action.
/// Calls SwitchBssChannel(i, channels[i]) for every AP.
void ApplyAction(const std::vector<int>& channels);
