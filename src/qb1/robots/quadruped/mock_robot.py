"""A fake onboard controller speaking the UDP protocol, for tests and offline development.

It integrates the commanded body velocity kinematically and streams ``imu_info``, ``odom_info`` and
``feedback`` messages back to the client.
"""

from __future__ import annotations

import json
import math
import socket
import threading
import time

from qb1.robots.quadruped.protocol import Command


class MockRobot:
    def __init__(
        self,
        listen_port: int = 8081,
        client_port: int = 8080,
        host: str = "127.0.0.1",
        max_forward_speed: float = 1.0,
        max_lateral_speed: float = 0.5,
        max_yaw_rate: float = 1.5,
        rate_hz: float = 50.0,
    ) -> None:
        self.listen_port = listen_port
        self.client_port = client_port
        self.host = host
        self.scale = (max_forward_speed, max_yaw_rate, max_lateral_speed)
        self.period = 1.0 / rate_hz
        self.x = self.y = self.yaw = 0.0
        self.cmd = (0.0, 0.0, 0.0)  # vx, vy, wz
        self.standing = False
        self.controller_role: str | None = None
        self.received: list[dict] = []
        self._client_addr: tuple[str, int] | None = None
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, listen_port))
        self._sock.settimeout(0.01)
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self) -> MockRobot:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._sock.close()

    def _handle(self, msg: dict, addr: tuple[str, int]) -> None:
        self.received.append(msg)
        self._client_addr = (addr[0], self.client_port)
        if msg.get("type") == "cmd":
            cmd = msg.get("cmd")
            if cmd == Command.STAND_UP:
                self.standing = True
            elif cmd in (Command.SIT_DOWN, Command.EMERGENCY_STOP):
                self.standing = False
                self.cmd = (0.0, 0.0, 0.0)
            elif cmd == Command.REQUEST_SDK_CONTROL:
                self.controller_role = msg.get("role")
        elif msg.get("type") == "remote" and self.standing:
            fwd, yaw, lat, _ = msg["joystick"]
            self.cmd = (fwd * self.scale[0], lat * self.scale[2], yaw * self.scale[1])

    def _publish(self) -> None:
        if self._client_addr is None:
            return
        vx, vy, wz = self.cmd
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        half = self.yaw / 2
        messages = [
            {
                "type": "imu_info",
                "quat": [math.cos(half), 0, 0, math.sin(half)],
                "rpy": [0, 0, self.yaw],
                "gyro": [0, 0, wz],
                "acc": [0, 0, 9.81],
            },
            {
                "type": "odom_info",
                "position": [self.x, self.y, 0.3],
                "v_body": [vx, vy, 0],
                "omega_body": [0, 0, wz],
                "v_world": [c * vx - s * vy, s * vx + c * vy, 0],
                "omega_world": [0, 0, wz],
            },
            {
                "type": "feedback",
                "function": 1 if self.controller_role == "sdk" else 0,
                "control_mode": 0,
                "motion_mode": 1 if self.standing else 0,
                "motion_type": 0,
            },
        ]
        for m in messages:
            self._sock.sendto(json.dumps(m).encode(), self._client_addr)

    def _loop(self) -> None:
        last = time.monotonic()
        next_pub = last
        while not self._stop.is_set():
            try:
                raw, addr = self._sock.recvfrom(65536)
                self._handle(json.loads(raw), addr)
            except TimeoutError:
                pass
            now = time.monotonic()
            dt, last = now - last, now
            vx, vy, wz = self.cmd
            self.x += (math.cos(self.yaw) * vx - math.sin(self.yaw) * vy) * dt
            self.y += (math.sin(self.yaw) * vx + math.cos(self.yaw) * vy) * dt
            self.yaw += wz * dt
            if now >= next_pub:
                self._publish()
                next_pub = now + self.period
