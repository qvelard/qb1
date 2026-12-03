"""Wire protocol of the onboard high-level controller: JSON messages over UDP.

Outgoing messages are documented by the vendor. Incoming field names were recovered for interoperability and
must be confirmed with a packet capture on hardware; the decoder is tolerant to missing fields and to payloads
nested under a ``"data"`` key.

Leg arrays on the wire use the order [FL, FR, RL, RR], which matches :data:`qb1.description.LEGS`.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np

HEARTBEAT_PERIOD_S = 0.05
CONNECTION_TIMEOUT_S = 5.0
NUM_BUTTONS = 14


class Command(IntEnum):
    """Discrete commands accepted by the high-level controller."""

    NONE = 0x00
    EMERGENCY_STOP = 0x5A
    STAND_UP = 0x7A
    SIT_DOWN = 0x6A
    MOVE_MODE = 0x8A
    BALANCE_STAND = 0x9A
    LOCK = 0x9B
    SPEED_SLOW = 0xAE
    SPEED_NORMAL = 0xAF
    SPEED_FAST = 0xB0
    JUMP = 0x01
    FORWARD_JUMP = 0x02
    BACK_FLIP = 0x03
    GREET = 0x04
    TWO_LEG_STAND = 0x05
    CRAWL_FORWARD = 0x09
    CLIMB_PLATFORM = 0x0A
    HAND_STAND = 0x0B
    UNLOAD_SQUAT = 0x0C
    ENTER_LAB_MODE = 0xC1
    EXIT_LAB_MODE = 0xC2
    ENTER_ENTERTAINMENT_MODE = 0xC3
    EXIT_ENTERTAINMENT_MODE = 0xC4
    REQUEST_REMOTE_CONTROL = 0xAA
    REQUEST_SDK_CONTROL = 0xB3
    REQUEST_NAVIGATION_CONTROL = 0xB4
    REQUEST_GENERAL_SDK_CONTROL = 0xB5


def encode(message: dict[str, Any]) -> bytes:
    return json.dumps(message, separators=(",", ":")).encode()


def heartbeat(role: str) -> bytes:
    return encode({"type": "heartbeat", "role": role})


def command(role: str, cmd: Command) -> bytes:
    return encode({"type": "cmd", "role": role, "cmd": int(cmd)})


def remote(
    role: str,
    forward: float,
    yaw: float,
    lateral: float,
    head: float = 0.0,
    buttons: list[float] | None = None,
) -> bytes:
    """Joystick message. Axes are normalised to [-1, 1]: [forward, yaw, lateral, head]."""
    axes = [float(np.clip(v, -1.0, 1.0)) for v in (forward, yaw, lateral, head)]
    btn = list(buttons) if buttons is not None else [0.0] * NUM_BUTTONS
    if len(btn) != NUM_BUTTONS:
        raise ValueError(f"expected {NUM_BUTTONS} buttons, got {len(btn)}")
    return encode({"type": "remote", "role": role, "joystick": axes, "button": btn})


@dataclass
class RobotState:
    """Latest state reported by the robot. Arrays use the canonical leg order."""

    quat_wxyz: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    rpy: np.ndarray = field(default_factory=lambda: np.zeros(3))
    gyro: np.ndarray = field(default_factory=lambda: np.zeros(3))
    acc: np.ndarray = field(default_factory=lambda: np.zeros(3))
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    lin_vel_body: np.ndarray = field(default_factory=lambda: np.zeros(3))
    ang_vel_body: np.ndarray = field(default_factory=lambda: np.zeros(3))
    lin_vel_world: np.ndarray = field(default_factory=lambda: np.zeros(3))
    joint_pos: np.ndarray = field(default_factory=lambda: np.zeros((4, 4)))  # [leg, (abad, hip, knee, foot)]
    joint_vel: np.ndarray = field(default_factory=lambda: np.zeros((4, 4)))
    joint_torque: np.ndarray = field(default_factory=lambda: np.zeros((4, 4)))
    control_mode: int | None = None
    motion_mode: int | None = None
    motion_type: int | None = None
    function_mode: int | None = None
    battery_percent: float | None = None
    model: str | None = None
    faults: list[dict] = field(default_factory=list)
    stamp: dict[str, float] = field(default_factory=dict)


_JOINT_KEYS = ("abad", "hip", "knee", "foot")


def _vec(payload: dict, key: str, size: int) -> np.ndarray | None:
    value = payload.get(key)
    if value is None:
        return None
    arr = np.asarray(value, dtype=float).reshape(-1)
    return arr if arr.size == size else None


def decode(raw: bytes, state: RobotState) -> str | None:
    """Update ``state`` in place from one datagram. Returns the message type, or None if unparseable."""
    try:
        msg = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(msg, dict) or "type" not in msg:
        return None
    kind = str(msg["type"])
    payload = msg.get("data", msg)
    if not isinstance(payload, dict):
        return kind

    if kind == "imu_info":
        for key, attr, size in (
            ("quat", "quat_wxyz", 4),
            ("rpy", "rpy", 3),
            ("gyro", "gyro", 3),
            ("acc", "acc", 3),
        ):
            v = _vec(payload, key, size)
            if v is not None:
                setattr(state, attr, v)
    elif kind == "odom_info":
        for key, attr in (
            ("position", "position"),
            ("v_body", "lin_vel_body"),
            ("omega_body", "ang_vel_body"),
            ("v_world", "lin_vel_world"),
        ):
            v = _vec(payload, key, 3)
            if v is not None:
                setattr(state, attr, v)
    elif kind == "leg_joint_info":
        for j, name in enumerate(_JOINT_KEYS):
            for suffix, target in (
                ("", state.joint_pos),
                ("_vel", state.joint_vel),
                ("_torque", state.joint_torque),
            ):
                v = _vec(payload, f"leg_{name}_joint{suffix}", 4)
                if v is not None:
                    target[:, j] = v
    elif kind == "feedback":
        for key in ("control_mode", "motion_mode", "motion_type"):
            if key in payload:
                setattr(state, key, int(payload[key]))
        if "function" in payload:
            state.function_mode = int(payload["function"])
    elif kind == "dev_info":
        battery = payload.get("battery", {})
        if isinstance(battery, dict) and "power" in battery:
            state.battery_percent = float(battery["power"])
    elif kind == "dog_state":
        if "model" in payload:
            state.model = str(payload["model"])
        if "power" in payload and state.battery_percent is None:
            state.battery_percent = float(payload["power"])
    elif kind == "fault_info":
        faults = payload.get("faults", [payload])
        state.faults = [f for f in faults if isinstance(f, dict)]

    state.stamp[kind] = time.monotonic()
    return kind
