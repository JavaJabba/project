/*
 * sim-env.h
 *
 * Shared state declarations for the wifi-spectrum RL environment.
 * Included by wifi-spectrum-env.cc, ap-controller.cc and
 * metrics-collector.cc.  Global variables are DEFINED in
 * wifi-spectrum-env.cc and declared extern here.
 */
#pragma once

#include "ns3/flow-monitor-helper.h"
#include "ns3/ipv4-flow-classifier.h"
#include "ns3/udp-server.h"
#include "ns3/wifi-mac-queue.h"
#include "ns3/wifi-net-device.h"
#include "ns3/wifi-phy-common.h"
#include "ns3/wifi-types.h"
#include "ns3/wifi-units.h"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Channel index tables
//  0-10  : 2.4 GHz channels 1-11  (20 MHz)
//  11-35 : 5 GHz channels          (20 MHz)
// ---------------------------------------------------------------------------
static constexpr std::array<uint8_t, 11> k24GHzCh{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
static constexpr std::array<uint8_t, 25> k5GHzCh{
    36,  40,  44,  48,  52,  56,  60,  64,  100, 104, 108, 112, 116,
    120, 124, 128, 132, 136, 140, 144, 149, 153, 157, 161, 165};
// Default initial 5 GHz channel indices (evenly spread across band)
static constexpr std::array<int, 8> kInitChIdx{11, 13, 15, 19, 23, 27, 31, 35};

// ---------------------------------------------------------------------------
// GetChannelFromIdx: maps a 0-35 channel index to NS-3 channel tuple fields.
// Clamped to [0, 35].  Indices 0-10 → 2.4 GHz; 11-35 → 5 GHz.
// ---------------------------------------------------------------------------
inline void
GetChannelFromIdx(int idx, uint8_t& chNum, ns3::MHz_u& width, ns3::WifiPhyBand& band)
{
    idx = std::max(0, std::min(idx, 35));
    if (idx <= 10)
    {
        chNum = k24GHzCh[static_cast<std::size_t>(idx)];
        width = ns3::MHz_u{20};
        band  = ns3::WIFI_PHY_BAND_2_4GHZ;
    }
    else
    {
        chNum = k5GHzCh[static_cast<std::size_t>(idx) - 11];
        width = ns3::MHz_u{20};
        band  = ns3::WIFI_PHY_BAND_5GHZ;
    }
}

// ---------------------------------------------------------------------------
// Per-AP simulation state
// ---------------------------------------------------------------------------
struct ApInfo
{
    ns3::Ptr<ns3::WifiNetDevice>              apDev;
    std::vector<ns3::Ptr<ns3::WifiNetDevice>> staDevs;    ///< one per STA
    std::vector<ns3::Ptr<ns3::UdpServer>>     udpServers; ///< one per STA (on STA node)
    ns3::Ipv4Address                          apIp;       ///< AP IPv4 (identifies DL flows)

    // Throughput tracking (cumulative packet counts from UdpServer)
    uint64_t lastRxPackets{0};

    // Interference tracking (cumulative PHY RX drop count)
    uint64_t rxDropCount{0};
    uint64_t rxDropLast{0};

    // FlowMonitor per-flow delay tracking (incremental deltas)
    std::map<ns3::FlowId, uint32_t>  lastFlowRxPkts;
    std::map<ns3::FlowId, ns3::Time> lastFlowDelaySum;
};

// ---------------------------------------------------------------------------
// Global simulation state — defined in wifi-spectrum-env.cc,
// declared extern here so ap-controller and metrics-collector can access them.
// ---------------------------------------------------------------------------
extern int                           g_numAps;
extern int                           g_numStasPerAp;
extern int                           g_totalSteps;
extern double                        g_decisionMs;
extern int                           g_payloadSize;
extern std::vector<ApInfo>           g_aps;
extern ns3::Ptr<ns3::FlowMonitor>    g_flowMonitor;
extern ns3::Ptr<ns3::Ipv4FlowClassifier> g_flowClassifier;
extern int                           g_currentStep;
