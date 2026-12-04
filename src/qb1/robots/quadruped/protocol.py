"""Wire protocol of the onboard high-level controller: JSON messages over UDP.

Outgoing messages are documented by the vendor. The incoming message shapes decoded here were checked
against a capture of the robot's state stream on 2026-12-04
(``tests/fixtures/robot_state_2026-12-04.json``): the status fields of ``feedback`` are strings, and
``leg_joint_info`` nests its arrays under a ``"leg_joint_info"`` key. The decoder is tolerant to missing
fields and to payloads nested under a ``"data"`` key, and drops (returns None for) a message whose fields
have an unexpected type instead of raising.

Leg arrays in ``leg_joint_info`` are documented in the order [FL, FR, RL, RR], which matches
:data:`qb1.description.LEGS`. That order is not yet checked on hardware (see ``docs/source/hardware.mdx``).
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


def joystick_to_wire(forward: float, yaw: float, lateral: float, head: float = 0.0) -> list[float]:
    """Map semantic joystick axes onto the slots and signs the robot's firmware reads.

    The arguments follow ROS REP-103 and are normalised to [-1, 1] (values outside are clipped): ``forward``
    positive forward, ``yaw`` positive to the left (counter-clockwise seen from above), ``lateral`` positive
    to the left. The vendor document gives the ``joystick`` array as ``[forward, rotation, lateral, head]``,
    but the firmware reads ``[lateral (+right), forward (+backward), yaw (+right), head]``: this was measured
    on the robot by pulsing each slot and reading odometry and the gyro.
    """
    fwd, wz, lat, hd = (float(np.clip(v, -1.0, 1.0)) for v in (forward, yaw, lateral, head))
    return [0.0 - lat, 0.0 - fwd, 0.0 - wz, hd]  # 0.0 - x: no -0.0 on the wire


def wire_to_joystick(axes: list[float]) -> tuple[float, float, float, float]:
    """Inverse of :func:`joystick_to_wire`: ``(forward, yaw, lateral, head)`` from a wire joystick array."""
    lat, fwd, wz, head = (float(v) for v in axes)
    return 0.0 - fwd, 0.0 - wz, 0.0 - lat, head


def remote(
    role: str,
    forward: float,
    yaw: float,
    lateral: float,
    head: float = 0.0,
    buttons: list[float] | None = None,
) -> bytes:
    """Joystick message from semantic axes in [-1, 1] (REP-103: forward, yaw left, lateral left, head).

    The axes are reordered and sign-flipped for the firmware by :func:`joystick_to_wire`.
    """
    btn = list(buttons) if buttons is not None else [0.0] * NUM_BUTTONS
    if len(btn) != NUM_BUTTONS:
        raise ValueError(f"expected {NUM_BUTTONS} buttons, got {len(btn)}")
    axes = joystick_to_wire(forward, yaw, lateral, head)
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
    # feedback: the robot sends names, e.g. control_mode "init", motion_mode "rest", motion_type "unknown",
    # function "remote". Integer values (vendor document) are kept as their decimal string.
    control_mode: str | None = None
    motion_mode: str | None = None
    motion_type: str | None = None
    function_mode: str | None = None
    # 16 motor temperatures (deg C) in the robot's motor order, not reordered: four per leg (abad, hip, knee,
    # foot), 0 for absent motors. The first four matched dev_info's right_front motors in the 2026-12-04
    # capture.
    motor_temp: np.ndarray | None = None
    temp_flag: int | None = None
    battery_percent: float | None = None
    model: str | None = None
    # speed_set: the active level ("low", "mid", "high") and the maximum [x, y, yaw] (m/s, m/s, rad/s) of each
    speed_level: str | None = None
    speed_limits: dict[str, np.ndarray] = field(default_factory=dict)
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
    """Update ``state`` in place from one datagram.

    Returns the message type, or None if the datagram is not a JSON message or a known message has a field of
    an unexpected type (``state`` may then be partly updated). Never raises on robot input.
    """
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
    try:
        _apply(kind, payload, state)
    except (TypeError, ValueError, AttributeError):
        return None
    state.stamp[kind] = time.monotonic()
    return kind


def _apply(kind: str, payload: dict[str, Any], state: RobotState) -> None:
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
        # The robot nests the arrays: {"type": "leg_joint_info", "leg_joint_info": {"leg_abad_joint": [...]}}
        nested = payload.get("leg_joint_info")
        if isinstance(nested, dict):
            payload = nested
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
        for key, attr in (
            ("control_mode", "control_mode"),
            ("motion_mode", "motion_mode"),
            ("motion_type", "motion_type"),
            ("function", "function_mode"),
        ):
            if key in payload:
                setattr(state, attr, str(payload[key]))
        temps = _vec(payload, "motor_temp", 16)
        if temps is not None:
            state.motor_temp = temps
        if "temp_flag" in payload:
            state.temp_flag = int(payload["temp_flag"])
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
    elif kind == "speed_set":
        if "level" in payload:
            state.speed_level = str(payload["level"])
        for level, limits in payload.items():
            if isinstance(limits, dict) and {"x", "y", "yaw"} <= limits.keys():
                state.speed_limits[level] = np.array([limits["x"], limits["y"], limits["yaw"]], dtype=float)
