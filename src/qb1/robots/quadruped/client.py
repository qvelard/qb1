"""UDP client for the onboard high-level controller."""

from __future__ import annotations

import copy
import json
import logging
import socket
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from qb1.robots.quadruped import protocol
from qb1.robots.quadruped.protocol import Command, RobotState

logger = logging.getLogger(__name__)


@dataclass
class ClientConfig:
    robot_ip: str = "192.168.234.1"  # the robot's Wi-Fi access point; over Ethernet use 192.168.168.168
    send_port: int = 8081
    recv_port: int = 8080
    bind_ip: str = "0.0.0.0"
    # The robot must run the QB1 dev profile. Its vendor controller sends the state only to the Stalium
    # gateway on the robot itself; on a dev robot the gateway relays it to the PCs that subscribe on this
    # port, and the client subscribes by sending every heartbeat there too, from its receive socket.
    # None: no subscription (a robot that sends the state to the PC directly, or the mock robot).
    relay_port: int | None = 8082
    role: str = "sdk"
    # Speeds reached at full joystick deflection. Calibrate on hardware for each speed level. The robot's
    # speed_set message reports x / y / yaw maxima of 1.0 / 0.5 / 1.0 (low), 2.0 / 0.8 / 2.0 (mid) and
    # 3.0 / 1.0 / 3.0 (high) in m/s and rad/s (RobotState.speed_limits).
    max_forward_speed: float = 1.0  # m/s
    max_lateral_speed: float = 0.5  # m/s
    max_yaw_rate: float = 1.5  # rad/s
    # Append every received payload to this file (one JSON object per line, prefixed by the receive time),
    # to check the message keys against protocol.decode on hardware.
    raw_log: Path | None = None


GATEWAY_PORT = 8090


def robot_software(robot_ip: str, port: int = GATEWAY_PORT, timeout: float = 1.0) -> dict | None:
    """The robot's QB1 release and profile, from its Stalium gateway (``GET /version``).

    ``{"version": "1.0.0-dev.12+abc1234", "profile": "dev", ...}``, or None when no gateway answers
    (not a QB1 robot, or one that predates the profiles).
    """
    try:
        with urllib.request.urlopen(f"http://{robot_ip}:{port}/version", timeout=timeout) as r:
            data = json.loads(r.read())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


class HighLevelClient:
    """Sends heartbeats, commands and velocity set-points; keeps the latest robot state.

    Velocity set-points are not latched by the robot: call :meth:`set_velocity` at 20-50 Hz.
    """

    def __init__(self, config: ClientConfig | None = None) -> None:
        self.config = config or ClientConfig()
        self._sock: socket.socket | None = None
        self._state = RobotState()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._last_rx = 0.0
        self._listeners: list[Callable[[str | None, bytes, float], None]] = []
        self._raw_log: IO[str] | None = None

    # -- lifecycle

    def start(self) -> None:
        if self._sock is not None:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.config.bind_ip, self.config.recv_port))
        sock.settimeout(0.1)
        self._sock = sock
        if self.config.raw_log is not None:
            Path(self.config.raw_log).parent.mkdir(parents=True, exist_ok=True)
            self._raw_log = open(self.config.raw_log, "a")  # noqa: SIM115 - closed in stop()
        self._stop.clear()
        self._threads = [
            threading.Thread(target=self._rx_loop, name="qb1-rx", daemon=True),
            threading.Thread(target=self._heartbeat_loop, name="qb1-heartbeat", daemon=True),
        ]
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=1.0)
        self._threads = []
        if self._sock is not None:
            self._sock.close()
            self._sock = None
        if self._raw_log is not None:
            self._raw_log.close()
            self._raw_log = None

    def add_listener(self, fn: Callable[[str | None, bytes, float], None]) -> None:
        """Call ``fn(kind, payload, monotonic_time)`` for every received datagram.

        ``kind`` is the decoded message type, or None if the payload could not be parsed.
        """
        self._listeners.append(fn)

    def wait_for_connection(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.is_connected:
                return True
            time.sleep(0.02)
        return False

    @property
    def is_connected(self) -> bool:
        return self._sock is not None and time.monotonic() - self._last_rx < protocol.CONNECTION_TIMEOUT_S

    # -- commands

    def send_command(self, cmd: Command) -> None:
        self._send(protocol.command(self.config.role, cmd))

    def request_control(self) -> None:
        self.send_command(Command.REQUEST_SDK_CONTROL)

    def stand_up(self) -> None:
        self.send_command(Command.STAND_UP)

    def sit_down(self) -> None:
        self.send_command(Command.SIT_DOWN)

    def emergency_stop(self) -> None:
        self.send_command(Command.EMERGENCY_STOP)

    def set_velocity(self, vx: float, vy: float, wz: float) -> None:
        """Body-frame velocity set-point (m/s, m/s, rad/s), clipped to the configured maxima.

        REP-103 signs: ``vx`` positive forward, ``vy`` positive to the left, ``wz`` positive counter-clockwise
        (turning left). :func:`protocol.remote` converts to the firmware's joystick slots.
        """
        c = self.config
        self._send(
            protocol.remote(c.role, vx / c.max_forward_speed, wz / c.max_yaw_rate, vy / c.max_lateral_speed)
        )

    def state(self) -> RobotState:
        with self._lock:
            return copy.deepcopy(self._state)

    # -- internals

    def _send(self, payload: bytes) -> None:
        if self._sock is None:
            raise RuntimeError("client is not started")
        self._sock.sendto(payload, (self.config.robot_ip, self.config.send_port))

    def _heartbeat_loop(self) -> None:
        beat = protocol.heartbeat(self.config.role)
        relay = self.config.relay_port
        while not self._stop.is_set():
            try:
                self._send(beat)
                if relay is not None and self._sock is not None:
                    self._sock.sendto(beat, (self.config.robot_ip, relay))  # renews the subscription
            except OSError as exc:
                logger.warning("heartbeat failed: %s", exc)
            self._stop.wait(protocol.HEARTBEAT_PERIOD_S)

    def _rx_loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                raw, _ = self._sock.recvfrom(65536)
            except TimeoutError:
                continue
            except OSError:
                break
            now = time.monotonic()
            with self._lock:
                kind = protocol.decode(raw, self._state)
            if kind is not None:
                self._last_rx = now
            if self._raw_log is not None:
                self._raw_log.write(f"{time.time():.6f} {raw.decode(errors='replace').strip()}\n")
            for fn in self._listeners:
                fn(kind, raw, now)
