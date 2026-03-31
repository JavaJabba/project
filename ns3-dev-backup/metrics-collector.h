/*
 * metrics-collector.h
 *
 * Metric collection and JSON serialisation for the wifi-spectrum RL
 * environment.  Reads throughput, queue depth, delay and interference
 * from the live NS-3 simulation state and formats them as a JSON
 * observation line suitable for the Python agent.
 */
#pragma once

#include "sim-env.h"

#include <sstream>
#include <string>
#include <vector>

/// Write a JSON key-array pair of doubles into ss.
/// Example output: "interference":[0.0,12.5,3.1],
/// Pass trailingComma=false for the last field in the object.
void WriteDoubleArray(std::ostringstream&      ss,
                      const std::string&       name,
                      const std::vector<double>& vals,
                      bool                     trailingComma = true);

/// Parse {"channels":[idx0, idx1, ...]} from a single JSON line.
/// Returns a vector of length numAps; defaults to all-zeros on parse error.
std::vector<int> ParseAction(const std::string& line, int numAps);

/// Compute per-AP average end-to-end delay (ms) over the current interval
/// using incremental FlowMonitor delta tracking.  Updates
/// g_aps[i].lastFlowRxPkts / lastFlowDelaySum in-place.
/// delayMs must be pre-sized to g_numAps.
void ComputeIntervalDelay(std::vector<double>& delayMs);

/// Collect all per-AP metrics for the current simulation instant, format
/// them as a JSON observation line and return the string.
/// step  : the current decision step number (0 = initial obs before first action)
/// done  : true when this is the terminal observation
std::string CollectObservation(int step, bool done);
