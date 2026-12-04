"""Command channel between the PC and the onboard locomotion runner, over Ethernet or Wi-Fi.

JSON over UDP, one datagram per message.

PC -> robot, at the link profile's command rate::

    {"type": "cmd", "session": "<random id>", "seq": 41, "t": <PC monotonic time, s>,
     "vx": 0.2, "vy": 0.0, "wz": 0.1, "mode": "policy"}

``mode`` is the mode the operator wants (``passive``, ``stand``, ``policy``, ``damping``); the runner moves
toward it through its own allowed transitions. The robot answers to the sender's address with telemetry::

    {"type": "telemetry", "seq": ..., "t": <robot monotonic time>, "mode": "policy", "faults": [...],
     "ack_seq": 41, "command_age_s": 0.03, ...}

Robustness on a lossy link:

- **Order.** A command whose ``seq`` is not above the last accepted one is dropped (duplicate or out of
  order). A new ``session`` id (client restart) resets the sequence.
- **Age.** PC and robot clocks are not synchronised. The server keeps ``offset = min(t_rx - t_pc)`` over the
  session, which is the clock offset plus the smallest one-way latency seen, and drops a command arriving
  more than ``max_age_s`` later than that best case. The minimum leaks upward by ``drift_ppm`` to follow
  clock drift between the two machines.
- **Deadman.** The runner reads the age of the last accepted command and stops in place when it exceeds the
  link profile's deadman time. This module only reports the age.
"""

from __future__ import annotations

import contextlib
import json
import socket
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any

# UDP port of the command channel, on the robot. Not 43900: the vendor motion controller (mc_ctrl) binds it.
DEFAULT_PORT = 43910
MODES = ("passive", "stand", "policy", "damping")


@dataclass(frozen=True)
class OnboardCommand:
    vx: float
    vy: float
    wz: float
    mode: str | None
    seq: int
    session: str


class CommandFilter:
    """Accept or drop incoming commands by session, sequence number and age (no I/O; see module doc)."""

    def __init__(self, max_age_s: float = 0.2, drift_ppm: float = 100.0) -> None:
        self.max_age_s = max_age_s
        self.drift = drift_ppm * 1e-6
        self.session: str | None = None
        self.last_seq = -1
        self._offset: float | None = None
        self._last_rx = 0.0
        self.accepted = self.dropped_order = self.dropped_stale = self.dropped_invalid = 0

    def accept(self, msg: dict[str, Any], t_rx: float) -> OnboardCommand | None:
        try:
            cmd = OnboardCommand(
                vx=float(msg.get("vx", 0.0)),
                vy=float(msg.get("vy", 0.0)),
                wz=float(msg.get("wz", 0.0)),
                mode=msg.get("mode"),
                seq=int(msg["seq"]),
                session=str(msg["session"]),
            )
            t_pc = float(msg["t"])
        except (KeyError, TypeError, ValueError):
            self.dropped_invalid += 1
            return None
        if cmd.mode is not None and cmd.mode not in MODES:
            self.dropped_invalid += 1
            return None
        if cmd.session != self.session:
            self.session, self.last_seq, self._offset = cmd.session, -1, None
        if cmd.seq <= self.last_seq:
            self.dropped_order += 1
            return None
        delay = t_rx - t_pc
        if self._offset is None:
            self._offset = delay
        else:
            self._offset = min(self._offset + self.drift * (t_rx - self._last_rx), delay)
        self._last_rx = t_rx
        if delay - self._offset > self.max_age_s:
            self.dropped_stale += 1
            return None
        self.last_seq = cmd.seq
        self.accepted += 1
        return cmd


@dataclass
class OnboardServerConfig:
    bind_ip: str = "0.0.0.0"
    port: int = DEFAULT_PORT
    max_age_s: float = 0.2  # commands later than this (beyond the best one-way latency seen) are dropped


class OnboardServer:
    """Robot side: receives commands in a background thread, sends telemetry to the last sender."""

    def __init__(self, config: OnboardServerConfig | None = None) -> None:
        self.config = c = config or OnboardServerConfig()
        self.filter = CommandFilter(max_age_s=c.max_age_s)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((c.bind_ip, c.port))
        self._sock.settimeout(0.05)
        self._lock = threading.Lock()
        self._latest: OnboardCommand | None = None
        self._latest_t = 0.0
        self._peer: tuple[str, int] | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._rx, name="onboard-rx", daemon=True)
        self._tx_seq = 0

    def start(self) -> OnboardServer:
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._sock.close()

    def __enter__(self) -> OnboardServer:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()

    def latest(self) -> tuple[OnboardCommand | None, float]:
        """Last accepted command and its age in seconds (``inf`` before the first one)."""
        with self._lock:
            if self._latest is None:
                return None, float("inf")
            return self._latest, time.monotonic() - self._latest_t

    def send_telemetry(self, payload: dict[str, Any]) -> None:
        with self._lock:
            peer = self._peer
            last = self._latest
        if peer is None:
            return
        self._tx_seq += 1
        msg = {"type": "telemetry", "seq": self._tx_seq, "t": time.monotonic(), **payload}
        msg["ack_seq"] = last.seq if last else -1
        with contextlib.suppress(OSError):
            self._sock.sendto(json.dumps(msg).encode(), peer)

    def _rx(self) -> None:
        while not self._stop.is_set():
            try:
                data, addr = self._sock.recvfrom(65536)
            except (TimeoutError, OSError):
                continue
            t_rx = time.monotonic()
            try:
                msg = json.loads(data)
            except (UnicodeDecodeError, json.JSONDecodeError):
                self.filter.dropped_invalid += 1
                continue
            if not isinstance(msg, dict) or msg.get("type") != "cmd":
                continue
            cmd = self.filter.accept(msg, t_rx)
            if cmd is None:
                continue
            with self._lock:
                self._latest, self._latest_t, self._peer = cmd, t_rx, addr


@dataclass
class OnboardClientConfig:
    robot_ip: str = "192.168.234.1"  # the robot's Wi-Fi access point; over Ethernet use 192.168.168.168
    port: int = DEFAULT_PORT
    bind_ip: str = "0.0.0.0"
    recv_port: int = 0  # 0: any free port; telemetry comes back to the sending socket


class OnboardClient:
    """PC side: sends twist and mode commands, keeps the latest telemetry."""

    def __init__(self, config: OnboardClientConfig | None = None) -> None:
        self.config = c = config or OnboardClientConfig()
        self.session = uuid.uuid4().hex[:12]
        self._seq = 0
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((c.bind_ip, c.recv_port))
        self._sock.settimeout(0.05)
        self._lock = threading.Lock()
        self._telemetry: dict[str, Any] | None = None
        self._telemetry_t = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._rx, name="onboard-client-rx", daemon=True)
        self._thread.start()

    def send(self, vx: float = 0.0, vy: float = 0.0, wz: float = 0.0, mode: str | None = None) -> int:
        if mode is not None and mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; choose one of {MODES}")
        self._seq += 1
        msg: dict[str, Any] = {
            "type": "cmd",
            "session": self.session,
            "seq": self._seq,
            "t": time.monotonic(),
            "vx": vx,
            "vy": vy,
            "wz": wz,
        }
        if mode is not None:
            msg["mode"] = mode
        self._sock.sendto(json.dumps(msg).encode(), (self.config.robot_ip, self.config.port))
        return self._seq

    def telemetry(self) -> tuple[dict[str, Any] | None, float]:
        """Latest telemetry and its age in seconds (``inf`` before the first one)."""
        with self._lock:
            if self._telemetry is None:
                return None, float("inf")
            return self._telemetry, time.monotonic() - self._telemetry_t

    def wait_for_telemetry(self, timeout: float = 5.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self._telemetry is not None:
                return True
            time.sleep(0.01)
        return False

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._sock.close()

    def __enter__(self) -> OnboardClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _rx(self) -> None:
        last_seq = -1
        while not self._stop.is_set():
            try:
                data, _ = self._sock.recvfrom(65536)
            except (TimeoutError, OSError):
                continue
            try:
                msg = json.loads(data)
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(msg, dict) or msg.get("type") != "telemetry" or msg.get("seq", 0) <= last_seq:
                continue
            last_seq = msg["seq"]
            with self._lock:
                self._telemetry, self._telemetry_t = msg, time.monotonic()
