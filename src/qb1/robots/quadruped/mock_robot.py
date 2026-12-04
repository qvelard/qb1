"""A fake onboard controller speaking the UDP protocol, for tests and offline development.

It reads the ``remote`` joystick in the firmware's slot order and signs, integrates the commanded body
velocity kinematically and streams ``imu_info``, ``odom_info``, ``leg_joint_info``, ``feedback``,
``dog_state`` and ``speed_set`` back to the client, in the shapes the real robot sends (captured on
2026-12-04).
"""

from __future__ import annotations

import json
import math
import socket
import threading
import time

from qb1.robots.quadruped.protocol import Command, wire_to_joystick

# Joint angles (abad, hip, knee) per leg, not measured: only there to give leg_joint_info non-zero values.
_LYING = (0.17, 1.2, -2.6)
_STANDING = (0.0, 0.7, -1.4)
_SPEED_SET = {
    "low": {"x": 1.0, "y": 0.5, "yaw": 1.0},
    "mid": {"x": 2.0, "y": 0.8, "yaw": 2.0},
    "high": {"x": 3.0, "y": 1.0, "yaw": 3.0},
}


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
            fwd, yaw, lat, _ = wire_to_joystick(msg["joystick"])
            self.cmd = (fwd * self.scale[0], lat * self.scale[2], yaw * self.scale[1])

    def _publish(self) -> None:
        if self._client_addr is None:
            return
        vx, vy, wz = self.cmd
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        half = self.yaw / 2
        abad, hip, knee = _STANDING if self.standing else _LYING
        sides = (1, -1, 1, -1)
        joints = {
            "leg_abad_joint": [side * abad for side in sides],
            "leg_hip_joint": [hip] * 4,
            "leg_knee_joint": [knee] * 4,
            "leg_foot_joint": [0.0] * 4,
        }
        for name in list(joints):
            joints[f"{name}_vel"] = [0.0] * 4
            joints[f"{name}_torque"] = [0.0] * 4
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
            {"type": "leg_joint_info", "leg_joint_info": joints},
            {
                "type": "feedback",
                "function": "sdk" if self.controller_role == "sdk" else "remote",
                "control_mode": "rl" if self.standing else "init",
                "motion_mode": "rest",
                "motion_type": "unknown",
                "motor_temp": [31, 30, 29, 0] * 4,
                "target_id": -1,
                "temp_flag": 0,
            },
            {"type": "dog_state", "model": "XG", "power": 73, "temp": 47.0},
            {"type": "speed_set", "level": "low", **_SPEED_SET},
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
