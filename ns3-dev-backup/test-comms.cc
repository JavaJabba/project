/*
 * test-comms.cc
 *
 * Minimal NS-3 binary for testing Python <-> NS-3 pipe communication.
 * Does NOT set up any Wi-Fi network — it purely validates the JSON
 * stdin/stdout protocol used by the real wifi-spectrum-env.
 *
 *   On start  : sends one initial observation (step=0, done=false)
 *   Each step : reads one JSON action from stdin, then sends the next obs
 *   Last step : sends obs with done=true, then exits (no action read)
 *
 * Observation format (one JSON line on stdout):
 *   {"step":<int>, "interference":[...], "queue":[...], "delay":[...],
 *    "link_quality":[...], "throughput":<float>, "per_ap_throughput":[...],
 *    "packet_loss":<float>, "done":<bool>}
 *
 * Action format (one JSON line on stdin):
 *   {"channels":[<int>, ...]}   // one channel index (0-35) per AP
 *
 * Usage
 *   ./binary --numAps=6 --steps=5
 *   python tests/test_ns3_comms.py
 */

#include "ns3/command-line.h"
#include "ns3/log.h"

#include <cmath>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("TestComms");


// JSON helper method to write a JSON array of doubles to an output stream.
static void WriteDoubleArray(std::ostringstream& ss, const std::string& name, const std::vector<double>& vals, bool trailing_comma = true)
{
    
    ss << "\"" << name << "\":[";
    for (std::size_t i = 0; i < vals.size(); ++i)
    {
        if (i > 0)
            ss << ",";
        ss << vals[i];
    }
    ss << "]";
    if (trailing_comma)
        ss << ",";
}

// Observation method to gather metrics needed for training and formatting them as a JSON string.
static std::string MakeObservation(int step, int numAps, bool done)
{
    std::ostringstream ss;
    ss << std::fixed;
    ss.precision(3);

    // Per-AP metric vectors
    std::vector<double> interference(numAps);
    std::vector<double> queue(numAps);
    std::vector<double> delay(numAps);
    std::vector<double> link_quality(numAps);
    std::vector<double> perApThroughput(numAps);

    for (int i = 0; i < numAps; ++i)
    {
        // interference: 0-100 range, increases with step and AP index
        interference[i] = std::min(100.0, 10.0 + i * 5.0 + step * 2.0);

        // queue: non-negative integer-like value
        queue[i] = static_cast<double>(5 + i + step * 2);

        // delay: 0-500 range (ms)
        delay[i] = 1.0 + i * 0.5 + step * 0.2;

        // link_quality (PDR): 0-100, inversely related to interference
        link_quality[i] = std::max(0.0, 90.0 - i * 5.0 - step * 1.5);

        // per-AP throughput (Mbps)
        perApThroughput[i] = 5.0 + i * 0.5 + step * 0.3;
    }

    double totalThroughput = 0.0;
    for (double t : perApThroughput)
        totalThroughput += t;

    ss << "{";
    ss << "\"step\":" << step << ",";
    WriteDoubleArray(ss, "interference", interference);
    WriteDoubleArray(ss, "queue", queue);
    WriteDoubleArray(ss, "delay", delay);
    WriteDoubleArray(ss, "link_quality", link_quality);
    ss << "\"throughput\":" << totalThroughput << ",";
    WriteDoubleArray(ss, "per_ap_throughput", perApThroughput);
    ss << "\"packet_loss\":0.5,";
    ss << "\"done\":" << (done ? "true" : "false");
    ss << "}";

    return ss.str();
}

/**
 * Parse: {"channels": [0, 11, 22, 0, 11, 22]}
 * Returns a vector of channel indices. Falls back to all-zeros on parse error.
 */
static std::vector<int> ParseAction(const std::string& line, int numAps)
{
    std::vector<int> channels(numAps, 0);

    auto start = line.find('[');
    auto end = line.rfind(']');
    if (start == std::string::npos || end == std::string::npos || end <= start)
    {
        NS_LOG_WARN("ParseAction: malformed JSON, using default channels. Input: " << line);
        return channels;
    }

    std::string inner = line.substr(start + 1, end - start - 1);
    std::istringstream tokenStream(inner);
    std::string token;
    int idx = 0;

    while (std::getline(tokenStream, token, ',') && idx < numAps)
    {
        // trim whitespace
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
            NS_LOG_WARN("ParseAction: could not parse token '" << token << "': " << e.what());
        }
    }

    return channels;
}

int main(int argc, char* argv[])
{
    int numAps = 6;
    int numStas = 5;
    int steps = 5;
    double decisionMs = 100.0;

    CommandLine cmd(__FILE__);
    cmd.AddValue("numAps", "Number of APs (4-8)", numAps);
    cmd.AddValue("numStasPerAp", "Stations per AP (unused in test-comms)", numStas);
    cmd.AddValue("steps", "Number of RL steps to run", steps);
    cmd.AddValue("decisionMs", "Decision interval ms (unused in test-comms)", decisionMs);
    cmd.Parse(argc, argv);

    NS_LOG_INFO("test-comms starting: numAps=" << numAps << " steps=" << steps);

    // --- Initial observation (step 0, no action read beforehand) ----------
    std::cout << MakeObservation(0, numAps, steps == 0) << "\n" << std::flush;

    if (steps == 0)
    {
        // Edge case: zero steps requested — just send the initial obs and exit
        return 0;
    }

    // --- Main step loop ---------------------------------------------------
    for (int step = 1; step <= steps; ++step)
    {
        // 1. Read action from Python (blocks until line arrives)
        std::string line;
        if (!std::getline(std::cin, line))
        {
            NS_LOG_ERROR("stdin closed at step " << step << " — exiting");
            return 1;
        }

        NS_LOG_INFO("Step " << step << " received action: " << line);

        // 2. Parse action (validate but no actual channel switching in test-comms)
        std::vector<int> channels = ParseAction(line, numAps);

        // Log parsed channels to stderr so the Python test can verify them
        std::ostringstream chStr;
        for (int i = 0; i < numAps; ++i)
        {
            if (i > 0)
                chStr << ",";
            chStr << channels[i];
        }
        NS_LOG_INFO("Step " << step << " parsed channels: [" << chStr.str() << "]");

        // 3. Send next observation
        bool done = (step == steps);
        std::cout << MakeObservation(step, numAps, done) << "\n" << std::flush;

        // 4. If done, exit without reading another action
        if (done)
            break;
    }

    NS_LOG_INFO("test-comms finished cleanly");
    return 0;
}
