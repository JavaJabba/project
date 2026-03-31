# scratch/wifi-spectrum/CMakeLists.txt
#
# Each .cc file with a main() function is a separate executable.
# Add a new build_exec() block for each new source file.
#
# Binary naming:  ns3-dev-scratch-wifi-spectrum-{EXECNAME}-optimized
# Binary location: build/scratch/wifi-spectrum/

# Make local headers (sim-env.h, ap-controller.h, metrics-collector.h)
# resolvable via #include "..." without a path prefix.
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# ---------------------------------------------------------------------------
# test-comms: minimal IPC smoke test (no NS-3 wifi simulation).
# Used by tests/test_ns3_comms.py to validate Python <-> NS-3 pipe comms
# before the full wifi-spectrum-env is implemented.
# ---------------------------------------------------------------------------
build_exec(
    EXECNAME      test-comms
    EXECNAME_PREFIX scratch_wifi-spectrum_
    SOURCE_FILES  ${CMAKE_CURRENT_SOURCE_DIR}/test-comms.cc
    LIBRARIES_TO_LINK ${libcore}
    EXECUTABLE_DIRECTORY_PATH ${CMAKE_OUTPUT_DIRECTORY}/scratch/wifi-spectrum
)

# ---------------------------------------------------------------------------
# wifi-spectrum-env: full 802.11ax step-driven RL environment.
# Split into three logical compilation units:
#   wifi-spectrum-env.cc  – network setup, global state, step orchestration
#   ap-controller.cc      – channel switching + PHY drop trace callback
#   metrics-collector.cc  – metric collection + JSON serialisation
# ---------------------------------------------------------------------------
build_exec(
    EXECNAME      wifi-spectrum-env
    EXECNAME_PREFIX scratch_wifi-spectrum_
    SOURCE_FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/wifi-spectrum-env.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/ap-controller.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/metrics-collector.cc
    LIBRARIES_TO_LINK "${ns3-libs}" "${ns3-contrib-libs}"
    EXECUTABLE_DIRECTORY_PATH ${CMAKE_OUTPUT_DIRECTORY}/scratch/wifi-spectrum
)
