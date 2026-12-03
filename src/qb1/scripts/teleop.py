"""Keyboard teleoperation of the real robot through the high-level UDP client.

Keys: w/s forward/backward, a/d strafe, q/e turn, space stop, u stand up, j sit down, x emergency stop,
Esc or Ctrl-C quit. Each key press steps the velocity set-point; set-points decay toward zero when no key
is pressed.

Example:
    qb1-teleop --client.robot_ip=192.168.234.1 --step=0.1
"""

import select
import sys
import termios
import time
import tty
from dataclasses import dataclass, field

import draccus

from qb1.robots.quadruped.client import ClientConfig, HighLevelClient

_AXES = {"w": (0, 1), "s": (0, -1), "a": (1, 1), "d": (1, -1), "q": (2, 1), "e": (2, -1)}


@dataclass
class TeleopConfig:
    client: ClientConfig = field(default_factory=ClientConfig)
    rate_hz: float = 20.0
    step: float = 0.1  # set-point increment per key press, m/s or rad/s
    decay: float = 0.9  # per-cycle decay when no key is pressed
    no_control_request: bool = False


def _read_key(timeout: float) -> str | None:
    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    return sys.stdin.read(1) if ready else None


@draccus.wrap()
def main(cfg: TeleopConfig) -> None:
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
    print(__doc__.split("Example:")[0])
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
