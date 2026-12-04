"""Check the PC <-> robot link before a hardware-in-the-loop run, over Ethernet or Wi-Fi.

Measures ICMP round trips (RTT percentiles, loss, jitter) and the arrival rate of every state message type,
lists state fields that never changed from their defaults (a hint that protocol keys are wrong), and prints
GO / NO-GO against the link profile's thresholds. Optionally logs every raw payload.

The robot must be powered and on a stand, and run the QB1 dev profile: on a prod robot the state never
reaches the PC. Only ``--command_test=true`` moves it: 0.1 m/s forward for 1 s.

Examples:
    qb1-hil-check --link=ethernet
    qb1-hil-check --link=wifi --raw_log=logs/raw.jsonl    # robot at 192.168.234.1, its access point
"""

import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import draccus
import numpy as np

from qb1.robots.quadruped.client import GATEWAY_PORT, ClientConfig, HighLevelClient, robot_software
from qb1.robots.quadruped.link import LinkStats, assess, link_profile, ping, stream_stats
from qb1.robots.quadruped.protocol import RobotState


@dataclass
class HilCheckConfig:
    link: str = "ethernet"  # ethernet | wifi
    robot_ip: str | None = None  # None: the profile's default
    client: ClientConfig = field(default_factory=ClientConfig)
    listen_s: float = 10.0
    ping_count: int = 50
    ping_interval_s: float = 0.2
    raw_log: Path | None = None
    command_test: bool = False  # moves the robot: stand only
    output: Path | None = None
    gateway_port: int = GATEWAY_PORT  # the Stalium gateway, for the robot's release and profile


# Fields that cannot keep their default value on a powered robot: gravity shows in the accelerometer, the
# legs are never all exactly at zero, and the status fields are always reported. Velocities and the pose
# may legitimately stay at zero while the robot stands still, so they are not checked.
_MUST_CHANGE = ("acc", "joint_pos", "motion_mode", "control_mode", "battery_percent")


def _unchanged_fields(state: RobotState) -> list[str]:
    default = RobotState()
    names = []
    for name in _MUST_CHANGE:
        value, ref = getattr(state, name), getattr(default, name)
        same = np.array_equal(value, ref) if isinstance(value, np.ndarray) else value == ref
        if same:
            names.append(name)
    return names


@draccus.wrap()
def main(cfg: HilCheckConfig) -> None:
    profile = link_profile(cfg.link)
    robot_ip = cfg.robot_ip or profile.robot_ip
    if robot_ip is None:
        raise SystemExit(f"the {cfg.link} profile has no default robot address: pass --robot_ip")
    cfg.client.robot_ip = robot_ip
    cfg.client.raw_log = cfg.raw_log

    problems: list[str] = []
    software = robot_software(robot_ip, cfg.gateway_port)
    if software is None:
        print(f"[0/3] robot software: no QB1 gateway at {robot_ip}:{cfg.gateway_port}")
    else:
        print(f"[0/3] robot software: QB1 {software.get('version')}, profile {software.get('profile')}")
        if software.get("profile") != "dev":
            problems.append(
                f"the robot runs the {software.get('profile')} profile: qb1 needs a QB1 dev robot, "
                "the only one that relays the state to a PC"
            )

    print(f"[1/3] ping {robot_ip} ({cfg.ping_count} probes)")
    link: LinkStats | None = None
    try:
        link = ping(robot_ip, cfg.ping_count, cfg.ping_interval_s)
    except RuntimeError as e:
        problems.append(f"round trips not measured: {e}")
    else:
        print(
            f"      RTT p50 {link.rtt_p50_ms:.2f} / p95 {link.rtt_p95_ms:.2f} "
            f"/ p99 {link.rtt_p99_ms:.2f} ms, loss {100 * link.loss:.1f} %, jitter {link.jitter_ms:.2f} ms"
        )
        problems += assess(link, profile)

    print(f"[2/3] listen to the state stream for {cfg.listen_s:.0f} s")
    arrivals: dict[str, list[float]] = defaultdict(list)
    client = HighLevelClient(cfg.client)
    client.add_listener(lambda kind, _raw, t: arrivals[kind or "<unparsed>"].append(t))
    client.start()
    try:
        if not client.wait_for_connection(timeout=5.0):
            problems.append("no state message within 5 s")
        time.sleep(cfg.listen_s)
        streams = {k: stream_stats(v) for k, v in sorted(arrivals.items())}
        for kind, s in streams.items():
            print(
                f"      {kind:>16}: {s.rate_hz:6.1f} Hz, interval p95 {s.interval_p95_ms:6.1f} ms, "
                f"max gap {s.max_gap_ms:6.1f} ms"
            )
            if kind != "<unparsed>" and s.max_gap_ms > 1e3 * profile.deadman_s:
                problems.append(
                    f"{kind}: gap {s.max_gap_ms:.0f} ms > deadman {1e3 * profile.deadman_s:.0f} ms"
                )
        if "<unparsed>" in streams:
            problems.append("unparsed payloads: check protocol.decode against the raw log")
        unchanged = _unchanged_fields(client.state())
        if unchanged:
            print(f"      never reported: {', '.join(unchanged)} (check the message keys in protocol.py)")

        if cfg.command_test:
            print("[3/3] command test: 0.1 m/s forward for 1 s (robot on a stand)")
            client.request_control()
            client.stand_up()
            time.sleep(3.0)
            p0 = client.state().position.copy()
            end = time.monotonic() + 1.0
            while time.monotonic() < end:
                client.set_velocity(0.1, 0.0, 0.0)
                time.sleep(1.0 / profile.command_rate_hz)
            client.set_velocity(0.0, 0.0, 0.0)
            time.sleep(0.5)
            print(
                f"      odometry moved {np.linalg.norm(client.state().position - p0):.3f} m (expect ~0.1 m)"
            )
        else:
            print("[3/3] command test skipped (--command_test=true to run it)")
    finally:
        client.set_velocity(0.0, 0.0, 0.0)
        client.stop()

    verdict = "GO" if not problems else "NO-GO"
    print(f"\n{verdict} for the floor test over {profile.name}")
    for p in problems:
        print(f"  - {p}")
    if cfg.output is not None:
        cfg.output.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "verdict": verdict,
            "problems": problems,
            "robot_software": software,
            "link": asdict(link) if link else None,
            "streams": {k: asdict(v) for k, v in streams.items()},
        }
        cfg.output.write_text(json.dumps(report, indent=2))
    raise SystemExit(0 if not problems else 1)


if __name__ == "__main__":
    main()
