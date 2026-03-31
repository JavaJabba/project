/*
 * ap-controller.cc
 *
 * AP channel switching for the wifi-spectrum RL environment.
 * Handles per-BSS channel switching and the PHY drop trace callback
 * used to approximate the interference level at each AP.
 */

#include "ap-controller.h"

#include "ns3/log.h"
#include "ns3/wifi-phy.h"

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("ApController");

void
OnPhyRxDropAt(int                         apIdx,
              std::string                  /*context*/,
              Ptr<const Packet>            /*packet*/,
              WifiPhyRxfailureReason       reason)
{
    // CHANNEL_SWITCHING drops are an expected side-effect of a switch action;
    // exclude them so they don't inflate the interference metric.
    if (reason != WifiPhyRxfailureReason::CHANNEL_SWITCHING)
    {
        g_aps[apIdx].rxDropCount++;
    }
}

void
SwitchBssChannel(int apIdx, int channelIdx)
{
    uint8_t    ch;
    MHz_u      w;
    WifiPhyBand band;
    GetChannelFromIdx(channelIdx, ch, w, band);

    Ptr<WifiPhy> apPhy = g_aps[apIdx].apDev->GetPhy();

    // Skip if already on the requested channel+band (avoids redundant switch)
    if (apPhy->GetChannelNumber() == ch && apPhy->GetPhyBand() == band)
        return;

    NS_LOG_INFO("AP " << apIdx << " ch " << static_cast<int>(apPhy->GetChannelNumber())
                      << " -> " << static_cast<int>(ch));

    apPhy->SetOperatingChannel(WifiPhy::ChannelTuple{ch, w, band, 0});

    // Switch every associated STA to the same channel
    for (auto& staDev : g_aps[apIdx].staDevs)
    {
        staDev->GetPhy()->SetOperatingChannel(WifiPhy::ChannelTuple{ch, w, band, 0});
    }
}

void
ApplyAction(const std::vector<int>& channels)
{
    for (int i = 0; i < g_numAps; i++)
    {
        SwitchBssChannel(i, channels[i]);
    }
}
