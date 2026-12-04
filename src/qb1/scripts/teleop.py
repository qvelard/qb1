"""Keyboard teleoperation of the real robot.

Two targets:

- ``highlevel`` (default): the robot's own walking controller, through the high-level UDP client.
  Keys: w/s forward/backward, a/d strafe, q/e turn, space stop, u stand up, j sit down, x emergency stop.
- ``onboard``: our policy run by ``qb1-deploy-locomotion`` on the robot (qb1.robots.quadruped.onboard).
  Keys: w/s, a/d, q/e, space as above; u stand, p policy, x damping, o passive (from damping only).
  Quitting leaves the robot standing in place: the onboard deadman zeroes the twist.

Esc or Ctrl-C quits. Each key press steps the velocity set-point; set-points decay toward zero when no key
is pressed.

Examples:
    qb1-teleop --client.robot_ip=192.168.234.1 --step=0.1
    qb1-teleop --target=onboard --link=wifi
    qb1-teleop --target=onboard --link=ethernet --onboard.robot_ip=192.168.168.168
"""

import select
import sys
import termios
import time
import tty
from dataclasses import dataclass, field

import draccus

from qb1.robots.quadruped.client import ClientConfig, HighLevelClient
from qb1.robots.quadruped.link import link_profile
from qb1.robots.quadruped.onboard import OnboardClient, OnboardClientConfig

_AXES = {"w": (0, 1), "s": (0, -1), "a": (1, 1), "d": (1, -1), "q": (2, 1), "e": (2, -1)}


@dataclass
class TeleopConfig:
    target: str = "highlevel"  # highlevel | onboard
    client: ClientConfig = field(default_factory=ClientConfig)
    onboard: OnboardClientConfig = field(default_factory=OnboardClientConfig)
    link: str = "ethernet"  # onboard target: sets the command rate
    max_speed: float = 0.3  # onboard target, m/s (the runner applies its own caps as well)
    max_yaw_rate: float = 0.5  # onboard target, rad/s
    rate_hz: float = 20.0
    step: float = 0.1  # set-point increment per key press, m/s or rad/s
    decay: float = 0.9  # per-cycle decay when no key is pressed
    no_control_request: bool = False


def _read_key(timeout: float) -> str | None:
    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    return sys.stdin.read(1) if ready else None


_MODE_KEYS = {"u": "stand", "p": "policy", "x": "damping", "o": "passive"}


def _onboard(cfg: TeleopConfig) -> None:
    client = OnboardClient(cfg.onboard)
    period = 1.0 / link_profile(cfg.link).command_rate_hz
    limits = (cfg.max_speed, cfg.max_speed, cfg.max_yaw_rate)
    cmd = [0.0, 0.0, 0.0]
    mode: str | None = None  # None: keep the robot's current mode
    old = termios.tcgetattr(sys.stdin)
    print(__doc__.split("Esc or Ctrl-C")[0])
    try:
        tty.setcbreak(sys.stdin.fileno())
        while True:
            t0 = time.monotonic()
            key = _read_key(period)
            if key in ("\x1b", "\x03"):
                break
            if key in _AXES:
                axis, sign = _AXES[key]
                cmd[axis] = max(-limits[axis], min(limits[axis], cmd[axis] + sign * cfg.step))
            elif key == " ":
                cmd = [0.0, 0.0, 0.0]
            elif key in _MODE_KEYS:
                mode = _MODE_KEYS[key]
                if mode == "damping":
                    cmd = [0.0, 0.0, 0.0]
            elif key is None:
                cmd = [v * cfg.decay for v in cmd]
            client.send(cmd[0], cmd[1], cmd[2], mode=mode)
            tele, age = client.telemetry()
            state = "no telemetry" if tele is None else f"{tele['mode']:<8} faults={tele['faults']}"
            if tele is not None and tele.get("deadman"):
                state += " DEADMAN"
            print(
                f"\rvx={cmd[0]:+.2f} vy={cmd[1]:+.2f} wz={cmd[2]:+.2f}  {state}  ({age:.2f} s)   ",
                end="",
                flush=True,
            )
            time.sleep(max(0.0, period - (time.monotonic() - t0)))
    finally:
        client.send(0.0, 0.0, 0.0, mode=mode)
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
        client.close()
        print()


@draccus.wrap()
def main(cfg: TeleopConfig) -> None:
    if cfg.target == "onboard":
        _onboard(cfg)
        return
    if cfg.target != "highlevel":
        raise SystemExit(f"unknown target {cfg.target!r}; choose highlevel or onboard")
    client = HighLevelClient(cfg.client)
    client.start()
    if not client.wait_for_connection(timeout=5.0):
        client.stop()
        raise SystemExit(f"no state received from {cfg.client.robot_ip}")
    if not cfg.no_control_request:
        client.request_control()
    limits = (cfg.client.max_forward_speed, cfg.client.max_lateral_speed, cfg.client.max_yaw_rate)
    cmd = [0.0, 0.0, 0.0]
    period = 1.0 / cfg.rate_hz
    old = termios.tcgetattr(sys.stdin)
    print(__doc__.split("- ``onboard``")[0])
    try:
        tty.setcbreak(sys.stdin.fileno())
        while True:
            t0 = time.monotonic()
            key = _read_key(period)
            if key in ("\x1b", "\x03"):
                break
            if key in _AXES:
                axis, sign = _AXES[key]
                cmd[axis] = max(-limits[axis], min(limits[axis], cmd[axis] + sign * cfg.step))
            elif key == " ":
                cmd = [0.0, 0.0, 0.0]
            elif key == "u":
                client.stand_up()
            elif key == "j":
                client.sit_down()
            elif key == "x":
                client.emergency_stop()
                cmd = [0.0, 0.0, 0.0]
            elif key is None:
                cmd = [v * cfg.decay for v in cmd]
            client.set_velocity(*cmd)
            print(f"\rvx={cmd[0]:+.2f} vy={cmd[1]:+.2f} wz={cmd[2]:+.2f}  ", end="", flush=True)
            time.sleep(max(0.0, period - (time.monotonic() - t0)))
    finally:
        client.set_velocity(0.0, 0.0, 0.0)
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
        client.stop()
        print()


if __name__ == "__main__":
    main()
