/*
 * metrics-collector.cc
 *
 * Metric collection and JSON serialisation for the wifi-spectrum RL
 * environment.
 *
 * Metrics reported per AP each decision interval:
 *   interference  – PHY RX drop count in the interval, normalised 0-100
 *                   (proxy: 100 drops/interval = scale max of 100)
 *   queue         – packets waiting in the AC_BE TXOP queue at the AP
 *   delay         – average end-to-end delay (ms) from FlowMonitor deltas
 *   link_quality  – packet delivery ratio: 100 * rx / (rx + drops), 0-100
 *                   (falls back to 50.0 when both rx and drops are zero)
 *   throughput    – aggregate downlink Mbps across all APs for the interval
 *   per_ap_throughput – per-AP downlink Mbps
 *   packet_loss   – cumulative FlowMonitor lost/tx % across all flows
 */

#include "metrics-collector.h"

#include "ns3/log.h"
#include "ns3/wifi-mac.h"

#include <cmath>
#include <iomanip>
#include <sstream>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("MetricsCollector");

// ---------------------------------------------------------------------------
// WriteDoubleArray
// ---------------------------------------------------------------------------
void
WriteDoubleArray(std::ostringstream&       ss,
                 const std::string&        name,
                 const std::vector<double>& vals,
                 bool                      trailingComma)
{
    ss << "\"" << name << "\":[";
    for (std::size_t i = 0; i < vals.size(); ++i)
    {
        if (i > 0)
            ss << ",";
        ss << vals[i];
    }
    ss << "]";
    if (trailingComma)
        ss << ",";
}

// ---------------------------------------------------------------------------
// ParseAction
// ---------------------------------------------------------------------------
std::vector<int>
ParseAction(const std::string& line, int numAps)
{
    std::vector<int> channels(numAps, 0);

    auto start = line.find('[');
    auto end   = line.rfind(']');
    if (start == std::string::npos || end == std::string::npos || end <= start)
    {
        NS_LOG_WARN("ParseAction: malformed JSON, defaulting to zeros. Input: " << line);
        return channels;
    }

    std::string       inner = line.substr(start + 1, end - start - 1);
    std::istringstream ts(inner);
    std::string        token;
    int                idx = 0;
    while (std::getline(ts, token, ',') && idx < numAps)
    {
        auto first = token.find_first_not_of(" \t\r\n");
        if (first == std::string::npos)
            continue;
        token = token.substr(first, token.find_last_not_of(" \t\r\n") - first + 1);
        try
        {
            channels[idx++] = std::stoi(token);
        }
        catch (const std::exception& e)
        {
            NS_LOG_WARN("ParseAction: bad token '" << token << "': " << e.what());
        }
    }
    return channels;
}

// ---------------------------------------------------------------------------
// ComputeIntervalDelay
// ---------------------------------------------------------------------------
void
ComputeIntervalDelay(std::vector<double>& delayMs)
{
    std::vector<double>   intervalDelaySum(g_numAps, 0.0);
    std::vector<uint32_t> intervalRxPkts(g_numAps, 0);

    const auto& stats = g_flowMonitor->GetFlowStats();
    for (const auto& [flowId, fStat] : stats)
    {
        if (fStat.rxPackets == 0)
            continue;

        // Identify which AP owns this downlink flow (AP is the sender)
        auto tuple  = g_flowClassifier->FindFlow(flowId);
        int  apIdx  = -1;
        for (int i = 0; i < g_numAps; i++)
        {
            if (tuple.sourceAddress == g_aps[i].apIp)
            {
                apIdx = i;
                break;
            }
        }
        if (apIdx < 0)
            continue;

        // Delta since last observation
        uint32_t prevRx    = 0;
        Time     prevDelay = Seconds(0);
        if (g_aps[apIdx].lastFlowRxPkts.count(flowId))
        {
            prevRx    = g_aps[apIdx].lastFlowRxPkts.at(flowId);
            prevDelay = g_aps[apIdx].lastFlowDelaySum.at(flowId);
        }

        uint32_t newRx    = fStat.rxPackets - prevRx;
        Time     newDelay = fStat.delaySum  - prevDelay;

        if (newRx > 0)
        {
            intervalDelaySum[apIdx] += newDelay.GetMilliSeconds();
            intervalRxPkts[apIdx]   += newRx;
        }

        // Save for next call
        g_aps[apIdx].lastFlowRxPkts[flowId]   = fStat.rxPackets;
        g_aps[apIdx].lastFlowDelaySum[flowId]  = fStat.delaySum;
    }

    for (int i = 0; i < g_numAps; i++)
    {
        delayMs[i] = (intervalRxPkts[i] > 0)
                         ? intervalDelaySum[i] / static_cast<double>(intervalRxPkts[i])
                         : 0.0;
    }
}

// ---------------------------------------------------------------------------
// CollectObservation
// ---------------------------------------------------------------------------
std::string
CollectObservation(int step, bool done)
{
    // Flush FlowMonitor accounting before reading stats
    g_flowMonitor->CheckForLostPackets();

    std::vector<double> interference(g_numAps, 0.0);
    std::vector<double> queue(g_numAps, 0.0);
    std::vector<double> delay(g_numAps, 0.0);
    std::vector<double> link_quality(g_numAps, 0.0);
    std::vector<double> perApTp(g_numAps, 0.0);
    double              totalTp = 0.0;

    ComputeIntervalDelay(delay);

    const double intervalSec = g_decisionMs / 1000.0;

    for (int i = 0; i < g_numAps; i++)
    {
        // ------ Throughput ------
        uint64_t currRx = 0;
        for (auto& srv : g_aps[i].udpServers)
            currRx += srv->GetReceived();
        uint64_t deltaRx         = currRx - g_aps[i].lastRxPackets;
        g_aps[i].lastRxPackets   = currRx;

        // Convert delta packet count to Mbps (only valid from step 1 onward)
        perApTp[i] = (step > 0 && intervalSec > 0.0)
                         ? (deltaRx * static_cast<double>(g_payloadSize) * 8.0) /
                               (intervalSec * 1.0e6)
                         : 0.0;
        totalTp += perApTp[i];

        // ------ Queue depth (packets in BE TXOP queue at AP) ------
        auto mac = g_aps[i].apDev->GetMac();
        auto q   = mac->GetTxopQueue(AC_BE);
        queue[i] = q ? static_cast<double>(q->GetNPackets()) : 0.0;

        // ------ Interference (PHY drop proxy, normalised 0-100) ------
        // 100 drops per interval = max of scale.
        uint64_t drops           = g_aps[i].rxDropCount - g_aps[i].rxDropLast;
        g_aps[i].rxDropLast      = g_aps[i].rxDropCount;
        interference[i]          = std::min(100.0, static_cast<double>(drops));

        // ------ Link quality (PDR, 0-100) ------
        // Packet delivery ratio within the interval: 100 * rx / (rx + drops).
        // Falls back to 50.0 (neutral) when no data has flowed.
        double denom = static_cast<double>(deltaRx + drops);
        link_quality[i] = (denom > 0.0) ? std::min(100.0, 100.0 * deltaRx / denom) : 50.0;
    }

    // ------ Packet loss % (cumulative FlowMonitor lost / tx across all flows) ------
    double packetLoss = 0.0;
    {
        uint64_t totalLost = 0;
        uint64_t totalTx   = 0;
        for (const auto& [fid, fStat] : g_flowMonitor->GetFlowStats())
        {
            totalLost += fStat.lostPackets;
            totalTx   += fStat.txPackets;
        }
        packetLoss = (totalTx > 0)
                         ? 100.0 * static_cast<double>(totalLost) /
                               static_cast<double>(totalTx)
                         : 0.0;
    }

    std::ostringstream ss;
    ss << std::fixed;
    ss.precision(3);

    ss << "{";
    ss << "\"step\":" << step << ",";
    WriteDoubleArray(ss, "interference", interference);
    WriteDoubleArray(ss, "queue",        queue);
    WriteDoubleArray(ss, "delay",        delay);
    WriteDoubleArray(ss, "link_quality", link_quality);
    ss << "\"throughput\":" << totalTp << ",";
    WriteDoubleArray(ss, "per_ap_throughput", perApTp);
    ss << "\"packet_loss\":" << packetLoss << ",";
    ss << "\"done\":" << (done ? "true" : "false");
    ss << "}";

    return ss.str();
}
