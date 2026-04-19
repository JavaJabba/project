/*
 * wifi-spectrum-env.cc
 *
 * Orchestrator for the 802.11ax step-driven RL environment.
 * Builds the multi-BSS 802.11ax network, owns all global simulation state,
 * and runs the step loop that exchanges JSON observations and actions with
 * a Python agent via stdin/stdout.
 *
 * Logical components (each in its own file):
 *   ap-controller     – channel switching + PHY drop trace callback
 *   metrics-collector – metric collection + JSON serialisation
 *   sim-env.h         – shared ApInfo struct + global externs
 *
 * Protocol (identical to test-comms.cc):
 *   ON START  : send initial obs (step=0, done=false)
 *               read action(0) from stdin
 *               apply channels from action(0)
 *               Simulator::Run()
 *   EACH STEP : collect metrics [prev, now], send obs(step)
 *               if done -> stop
 *               else read action, apply, schedule next step
 *
 * Observation JSON (stdout, one line per step):
 *   {"step":<int>, "interference":[...], "queue":[...], "delay":[...],
 *    "link_quality":[...], "throughput":<float>, "per_ap_throughput":[...],
 *    "packet_loss":<float>, "done":<bool>}
 *
 * Action JSON (stdin, one line per step):
 *   {"channels":[<int>, ...]}   // 0-35 index per AP
 *
 * Channel index mapping (36 total):
 *   0-10  : 2.4 GHz channels 1-11   (20 MHz)
 *   11-35 : 5 GHz channels 36..165  (20 MHz)
 *
 * Usage:
 *   ./wifi-spectrum-env --numAps=6 --numStasPerAp=5 --steps=50 \
 *       --decisionMs=100 --seed=42
 */

#include "ap-controller.h"
#include "metrics-collector.h"
#include "sim-env.h"

#include "ns3/boolean.h"
#include "ns3/command-line.h"
#include "ns3/config.h"
#include "ns3/double.h"
#include "ns3/internet-stack-helper.h"
#include "ns3/ipv4-address-helper.h"
#include "ns3/log.h"
#include "ns3/mobility-helper.h"
#include "ns3/multi-model-spectrum-channel.h"
#include "ns3/neighbor-cache-helper.h"
#include "ns3/node-container.h"
#include "ns3/rng-seed-manager.h"
#include "ns3/spectrum-wifi-helper.h"
#include "ns3/ssid.h"
#include "ns3/string.h"
#include "ns3/udp-client-server-helper.h"
#include "ns3/uinteger.h"
#include "ns3/obss-pd-algorithm.h"
#include "ns3/wifi-mac.h"
#include "ns3/wifi-static-setup-helper.h"

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("WifiSpectrumEnv");

// Global simulation state definitions 
int                      g_numAps;
int                      g_numStasPerAp;
int                      g_totalSteps;
double                   g_decisionMs;
int                      g_payloadSize = 1000; ///< UDP payload bytes
std::vector<ApInfo>      g_aps;
Ptr<FlowMonitor>         g_flowMonitor;
Ptr<Ipv4FlowClassifier>  g_flowClassifier;
int                      g_currentStep{0};


// StepCallback — fires every decisionMs inside Simulator::Run()
static void
StepCallback()
{
    g_currentStep++;
    const bool done = (g_currentStep >= g_totalSteps);

    std::cout << CollectObservation(g_currentStep, done) << "\n" << std::flush;

    NS_LOG_INFO("Sent obs step=" << g_currentStep << " done=" << done);

    if (done)
    {
        Simulator::Stop();
        return;
    }

    std::string line;
    if (!std::getline(std::cin, line))
    {
        NS_LOG_ERROR("stdin closed at step " << g_currentStep << " — stopping simulation");
        Simulator::Stop();
        return;
    }

    auto channels = ParseAction(line, g_numAps);
    NS_LOG_INFO("Received action: channels[0]=" << channels[0]);

    ApplyAction(channels);

    Simulator::Schedule(MilliSeconds(g_decisionMs), &StepCallback);
}

// main
int main(int argc, char* argv[])
{
    int    numAps          = 6;
    int    numStasPerAp    = 5;
    int    steps           = 50;
    double decisionMs      = 100.0;
    int    seed            = 42;
    bool   enableObssPd    = false;
    double obssPdThreshold = -72.0;

    CommandLine cmd(__FILE__);
    cmd.AddValue("numAps",          "Number of access points (1-8)",                    numAps);
    cmd.AddValue("numStasPerAp",    "Number of stations per AP",                        numStasPerAp);
    cmd.AddValue("steps",           "Number of RL decision steps",                      steps);
    cmd.AddValue("decisionMs",      "Decision interval in milliseconds",                decisionMs);
    cmd.AddValue("seed",            "Random seed for reproducibility",                  seed);
    cmd.AddValue("enableObssPd",    "Enable 802.11ax OBSS/PD spatial reuse baseline",  enableObssPd);
    cmd.AddValue("obssPdThreshold", "OBSS/PD CCA threshold in dBm (default -72.0)",    obssPdThreshold);
    cmd.Parse(argc, argv);

    NS_ASSERT_MSG(numAps >= 1 && numAps <= 8, "numAps must be in [1, 8]");

    g_numAps       = numAps;
    g_numStasPerAp = numStasPerAp;
    g_totalSteps   = steps;
    g_decisionMs   = decisionMs;
    g_aps.resize(numAps);

    RngSeedManager::SetSeed(static_cast<uint32_t>(seed));
    RngSeedManager::SetRun(static_cast<uint64_t>(seed));

    NS_LOG_INFO("WifiSpectrumEnv: numAps=" << numAps
                << " numStasPerAp=" << numStasPerAp
                << " steps=" << steps
                << " decisionMs=" << decisionMs
                << " seed=" << seed);

    // ---- Shared spectrum channel ----
    auto spectrumChannel = CreateObject<MultiModelSpectrumChannel>();
    auto lossModel       = CreateObject<LogDistancePropagationLossModel>();
    spectrumChannel->AddPropagationLossModel(lossModel);

    InternetStackHelper stack;

    std::vector<NodeContainer>          apNodeVec(numAps);
    std::vector<NodeContainer>          staNodeVec(numAps);
    std::vector<Ipv4InterfaceContainer> staIfaceVec(numAps);
    std::vector<Ipv4InterfaceContainer> apIfaceVec(numAps);

    int64_t streamBase = 100;

    for (int i = 0; i < numAps; i++)
    {
        apNodeVec[i].Create(1);
        staNodeVec[i].Create(numStasPerAp);

        Ssid ssid("bss-" + std::to_string(i));

        int     initIdx = kInitChIdx[static_cast<std::size_t>(i) % kInitChIdx.size()];
        uint8_t initCh  = k5GHzCh[static_cast<std::size_t>(initIdx) - 11];
        std::string chanStr =
            "{" + std::to_string(static_cast<int>(initCh)) + ", 20, BAND_5GHZ, 0}";

        SpectrumWifiPhyHelper phy;
        phy.SetPcapDataLinkType(WifiPhyHelper::DLT_IEEE802_11_RADIO);
        phy.SetChannel(spectrumChannel);
        phy.Set("ChannelSettings", StringValue(chanStr));

        WifiHelper wifi;
        wifi.SetStandard(WIFI_STANDARD_80211ax);
        wifi.SetRemoteStationManager("ns3::ConstantRateWifiManager", "DataMode", StringValue("HeMcs7"), "ControlMode", StringValue("OfdmRate24Mbps"));
        wifi.ConfigHeOptions("GuardInterval", TimeValue(NanoSeconds(800)));

        if (enableObssPd)
        {
            wifi.SetObssPdAlgorithm("ns3::ConstantObssPdAlgorithm",
                                    "ObssPdLevel", DoubleValue(obssPdThreshold));
        }

        WifiMacHelper mac;

        mac.SetType("ns3::StaWifiMac", "Ssid", SsidValue(ssid), "MpduBufferSize", UintegerValue(64));
        NetDeviceContainer staDev = wifi.Install(phy, mac, staNodeVec[i]);

        mac.SetType("ns3::ApWifiMac", "Ssid", SsidValue(ssid), "EnableBeaconJitter", BooleanValue(false), "BeaconGeneration",   BooleanValue(false));
        NetDeviceContainer apDev = wifi.Install(phy, mac, apNodeVec[i]);

        WifiHelper::AssignStreams(apDev,  streamBase);
        WifiHelper::AssignStreams(staDev, streamBase + 50);
        streamBase += 100;

        if (enableObssPd)
        {
            // BSS color must be unique and in [1, 63]; we use AP index + 1.
            auto apWifiDev = DynamicCast<WifiNetDevice>(apDev.Get(0));
            apWifiDev->GetHeConfiguration()->SetAttribute("BssColor",
                                                          UintegerValue(static_cast<uint8_t>(i + 1)));
        }

        g_aps[i].apDev = DynamicCast<WifiNetDevice>(apDev.Get(0));
        NS_ASSERT(g_aps[i].apDev);
        for (int j = 0; j < numStasPerAp; j++)
        {
            g_aps[i].staDevs.push_back(DynamicCast<WifiNetDevice>(staDev.Get(j)));
            NS_ASSERT(g_aps[i].staDevs.back());
        }

        WifiStaticSetupHelper::SetStaticAssociation(g_aps[i].apDev, staDev);
        WifiStaticSetupHelper::SetStaticBlockAck(g_aps[i].apDev, staDev, {0});

        // Mobility: AP in centre, STAs in a ring at 8 m
        // AP grid spacing: 10 m (dense indoor deployment)
        MobilityHelper mobility;
        auto pos = CreateObject<ListPositionAllocator>();
        double apX = (i % 3) * 10.0;
        double apY = (i / 3) * 10.0;
        pos->Add(Vector(apX, apY, 0.0));
        for (int j = 0; j < numStasPerAp; j++)
        {
            double angle = j * 2.0 * M_PI / static_cast<double>(numStasPerAp);
            pos->Add(Vector(apX + 8.0 * std::cos(angle),
                            apY + 8.0 * std::sin(angle), 0.0));
        }
        mobility.SetPositionAllocator(pos);
        mobility.SetMobilityModel("ns3::ConstantPositionMobilityModel");
        mobility.Install(apNodeVec[i]);
        mobility.Install(staNodeVec[i]);

        stack.Install(apNodeVec[i]);
        stack.Install(staNodeVec[i]);

        Ipv4AddressHelper addr;
        addr.SetBase(("10." + std::to_string(i) + ".0.0").c_str(), "255.255.255.0");
        staIfaceVec[i] = addr.Assign(staDev);
        apIfaceVec[i]  = addr.Assign(apDev);
        g_aps[i].apIp  = apIfaceVec[i].GetAddress(0);

        // PHY RX drop trace for interference measurement
        uint32_t apNodeId = apNodeVec[i].Get(0)->GetId();
        Config::Connect(
            "/NodeList/" + std::to_string(apNodeId) +
                "/DeviceList/0/$ns3::WifiNetDevice/Phy/PhyRxDrop",
            MakeBoundCallback(&OnPhyRxDropAt, i));

        // UDP downlink traffic: AP (client) -> each STA (server)
        // Offered load: 1000 B * 8 / 2 ms = 4 Mbps per STA
        const Time     appStart  = MilliSeconds(1);
        const Time     appStop   = Seconds(steps * decisionMs / 1000.0 + 5.0);
        constexpr uint16_t udpPort = 9;

        for (int j = 0; j < numStasPerAp; j++)
        {
            UdpServerHelper      srvHelper(udpPort);
            ApplicationContainer srvApp = srvHelper.Install(staNodeVec[i].Get(j));
            srvApp.Start(Seconds(0.0));
            srvApp.Stop(appStop);
            g_aps[i].udpServers.push_back(DynamicCast<UdpServer>(srvApp.Get(0)));

            UdpClientHelper      cliHelper(staIfaceVec[i].GetAddress(j), udpPort);
            cliHelper.SetAttribute("MaxPackets",  UintegerValue(4294967295U));
            cliHelper.SetAttribute("Interval",    TimeValue(MilliSeconds(2)));
            cliHelper.SetAttribute("PacketSize",  UintegerValue(g_payloadSize));
            ApplicationContainer cliApp = cliHelper.Install(apNodeVec[i].Get(0));
            cliApp.Start(appStart);
            cliApp.Stop(appStop);
        }
    }

    NeighborCacheHelper nbCache;
    nbCache.PopulateNeighborCache();

    FlowMonitorHelper flowHelper;
    g_flowMonitor    = flowHelper.InstallAll();
    g_flowClassifier = DynamicCast<Ipv4FlowClassifier>(flowHelper.GetClassifier());

    // Send initial observation (step 0, before first action)
    std::cout << CollectObservation(0, steps == 0) << "\n" << std::flush;

    if (steps > 0)
    {
        // Read first action so it is applied before the sim starts running
        std::string firstLine;
        if (std::getline(std::cin, firstLine))
        {
            ApplyAction(ParseAction(firstLine, numAps));
        }
        else
        {
            NS_LOG_WARN("stdin closed before first action — running with default channels");
        }

        Simulator::Schedule(MilliSeconds(decisionMs), &StepCallback);
        Simulator::Stop(Seconds(steps * decisionMs / 1000.0 + 5.0));
    }

    Simulator::Run();
    Simulator::Destroy();

    NS_LOG_INFO("WifiSpectrumEnv: simulation complete after " << g_currentStep << " steps");
    return 0;
}
