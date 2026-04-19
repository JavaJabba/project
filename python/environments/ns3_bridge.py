"""
python/environments/ns3_bridge.py

Low-level NS-3 <-> Python communication layer.

Launches an NS-3 binary as a subprocess and exchanges observations and
actions as JSON lines over stdin/stdout.

Protocol (defined by the NS-3 side)
------------------------------------
  Start  : NS-3 sends initial observation (step=0) without waiting for an action
  Step   : Python sends action -> NS-3 sends next observation
  Done   : final observation has "done": true; NS-3 exits without reading another action

JSON formats
------------
  Observation (NS-3 -> Python stdout, one line):
    {
      "step": <int>,
      "interference":      [<float> x num_aps],   // 0-100
      "queue":             [<float> x num_aps],   // packets
      "delay":             [<float> x num_aps],   // ms
      "link_quality":      [<float> x num_aps],   // 0-100, packet delivery ratio
      "throughput":        <float>,               // Mbps, aggregate
      "per_ap_throughput": [<float> x num_aps],   // Mbps per AP
      "packet_loss":       <float>,               // %
      "done":              <bool>
    }
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# NS-3 binary discovery
# ---------------------------------------------------------------------------
_ROOT    = Path(__file__).parent.parent.parent   # → project root
_NS3_DIR = _ROOT / "ns-3-dev"
_BUILD   = _NS3_DIR / "build" / "scratch"


def _find_binary(name: str) -> Path:
    """Locate a compiled NS-3 binary by searching build/scratch/ recursively."""
    if not _BUILD.exists():
        raise FileNotFoundError(
            f"NS-3 build directory not found: {_BUILD}\n"
            f"Run:  cd {_NS3_DIR} && ./ns3 build"
        )
    candidates: list[Path] = []
    for path in _BUILD.rglob("*"):
        if not (path.is_file() and os.access(path, os.X_OK)):
            continue
        n = path.name
        if f"-{name}-" in n or n.endswith(f"-{name}") or n == name:
            candidates.append(path)
    if not candidates:
        raise FileNotFoundError(
            f"NS-3 binary '{name}' not found in {_BUILD}.\n"
            f"Run:  cd {_NS3_DIR} && ./ns3 build"
        )
    preferred = [c for c in candidates if name in str(c.parent)]
    chosen = (preferred or candidates)[0]
    logger.debug("Found NS-3 binary: %s", chosen)
    return chosen



class NS3Bridge:
    """
    Manages the NS-3 subprocess and JSON line communication.
    """

    def __init__(
        self,
        binary: str = "wifi-spectrum-env",
        num_aps: int = 6,
        num_stas: int = 5,
        steps: int = 0,
        decision_ms: float = 100.0,
        extra_args: Optional[list[str]] = None,
    ) -> None:

        assert 1 <= num_aps <= 8, f"num_aps must be 1-8, got {num_aps}"

        self.binary = binary
        self.num_aps = num_aps
        self.num_stas = num_stas
        self.steps = steps
        self.decision_ms = decision_ms
        self.extra_args: list[str] = extra_args or []

        self._process: Optional[subprocess.Popen] = None

    def start(self) -> dict:
        """
        Launch the NS-3 subprocess and return the initial observation.

        Returns a dictionary parsed observation JSON from NS-3 (step=0)
        """
        binary_path = _find_binary(self.binary)

        cmd: list[str] = [
            str(binary_path),
            f"--numAps={self.num_aps}",
            f"--numStasPerAp={self.num_stas}",
            f"--steps={self.steps}",
            f"--decisionMs={self.decision_ms}",
        ] + self.extra_args

        logger.info("Launching NS-3: %s", " ".join(cmd))

        self._process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,  # NS-3 NS_LOG output goes here
            text=True,
            bufsize=1,  # line-buffered
        )

        return self._read_obs()

    def step(self, channels: list[int]) -> dict:
        """
        Send a channel action and receive the next observation.
        """
        if self._process is None:
            raise RuntimeError("NS-3 process is not running. Call start() first.")
        if self._process.poll() is not None:
            raise RuntimeError("NS-3 process has already exited.")
        if len(channels) != self.num_aps:
            raise ValueError(
                f"Expected {self.num_aps} channel indices, got {len(channels)}"
            )
        for idx in channels:
            if not (0 <= idx <= 35):
                raise ValueError(f"Channel index {idx} out of range [0, 35]")

        self._write_action(channels)
        return self._read_obs()

    def close(self) -> None:
        """Gracefully shut down the NS-3 subprocess."""
        if self._process is None:
            return
        try:
            if self._process.stdin:
                self._process.stdin.close()
            self._process.wait(timeout=10)
        except Exception:
            self._process.kill()
            self._process.wait()
        finally:
            # Explicitly close remaining pipe FDs to prevent ResourceWarning
            if self._process is not None:
                for stream in (self._process.stdout, self._process.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
            self._process = None

    # Internal I/O helpers
    def _write_action(self, channels: list[int]) -> None:
        """Serialise and write one action JSON line to NS-3 stdin."""
        msg = json.dumps({"channels": channels}) + "\n"
        try:
            self._process.stdin.write(msg)
            self._process.stdin.flush()
        except BrokenPipeError as exc:
            raise RuntimeError("NS-3 stdin pipe broken — process may have exited") from exc
        logger.debug("Sent action: %s", msg.strip())

    def _read_obs(self) -> dict:
        """Read and parse one observation JSON line from NS-3 stdout."""
        line = self._process.stdout.readline()
        if not line:
            stderr_out = self._process.stderr.read() if self._process.stderr else ""
            raise RuntimeError(
                f"NS-3 process produced no output.\nNS-3 stderr:\n{stderr_out}"
            )
        line = line.strip()
        logger.debug("Received obs: %s", line)
        try:
            return json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"NS-3 sent invalid JSON: {line!r}") from exc

    def __enter__(self) -> "NS3Bridge":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def __repr__(self) -> str:
        status = "running" if self._process else "stopped"
        return (
            f"NS3Bridge(binary={self.binary!r}, num_aps={self.num_aps}, "
            f"steps={self.steps}, status={status})"
        )
