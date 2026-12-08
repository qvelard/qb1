"""Network link between the PC and the robot: Ethernet or Wi-Fi profiles, and link-quality checks.

Only the PC <-> robot transport depends on the link. Joint control (1 kHz) and any onboard policy run on the
robot and never wait on the network. A profile sets the rates and timeouts suited to the link, and the
thresholds ``qb1-hil-check`` uses to decide whether the robot may walk on the floor.

Values are starting points, to be confirmed with ``qb1-hil-check`` on the actual network.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LinkProfile:
    name: str
    robot_ip: str | None  # None: no known default, pass --client.robot_ip
    command_rate_hz: float  # body-twist stream rate
    deadman_s: float  # longest acceptable gap without a fresh command or state message
    image_max_width: int  # frames wider than this are downscaled before use
    jpeg_quality: int  # for camera streams compressed on the robot side
    stop_repeats: int  # zero commands sent per stop, spaced by stop_spacing_s, so one lost packet is harmless
    stop_spacing_s: float
    # GO / NO-GO thresholds for the floor test
    rtt_p95_max_ms: float
    loss_max: float  # fraction of lost probes
    jitter_max_ms: float


PROFILES: dict[str, LinkProfile] = {
    "ethernet": LinkProfile(
        name="ethernet",
        robot_ip="192.168.168.168",  # static address of the robot's eth0; give the PC one in 192.168.168.0/24
        command_rate_hz=50.0,
        deadman_s=0.2,
        image_max_width=640,
        jpeg_quality=95,
        stop_repeats=2,
        stop_spacing_s=0.002,
        rtt_p95_max_ms=10.0,
        loss_max=0.001,
        jitter_max_ms=5.0,
    ),
    "wifi": LinkProfile(
        name="wifi",
        robot_ip="192.168.234.1",  # the robot is the access point (ap0)
        command_rate_hz=20.0,
        deadman_s=0.5,
        image_max_width=320,
        jpeg_quality=80,
        stop_repeats=4,
        stop_spacing_s=0.005,
        rtt_p95_max_ms=100.0,
        loss_max=0.02,
        jitter_max_ms=30.0,
    ),
}


def link_profile(name: str) -> LinkProfile:
    try:
        return PROFILES[name]
    except KeyError:
        raise ValueError(f"unknown link {name!r}; choose one of {sorted(PROFILES)}") from None


@dataclass
class LinkStats:
    sent: int
    received: int
    rtt_p50_ms: float
    rtt_p95_ms: float
    rtt_p99_ms: float
    jitter_ms: float  # mean absolute difference between consecutive round-trip times

    @property
    def loss(self) -> float:
        return 1.0 - self.received / self.sent if self.sent else 1.0


def link_stats(rtts_ms: list[float], sent: int) -> LinkStats:
    r = np.asarray(rtts_ms, dtype=float)
    if r.size == 0:
        nan = float("nan")
        return LinkStats(sent, 0, nan, nan, nan, nan)
    p50, p95, p99 = (float(v) for v in np.percentile(r, [50, 95, 99]))
    jitter = float(np.abs(np.diff(r)).mean()) if r.size > 1 else 0.0
    return LinkStats(sent, int(r.size), p50, p95, p99, jitter)


def assess(stats: LinkStats, profile: LinkProfile) -> list[str]:
    """Reasons for NO-GO; an empty list means GO."""
    problems = []
    if stats.received == 0:
        return ["no reply"]
    if stats.rtt_p95_ms > profile.rtt_p95_max_ms:
        problems.append(f"RTT p95 {stats.rtt_p95_ms:.1f} ms > {profile.rtt_p95_max_ms:.0f} ms")
    if stats.loss > profile.loss_max:
        problems.append(f"loss {100 * stats.loss:.1f} % > {100 * profile.loss_max:.1f} %")
    if stats.jitter_ms > profile.jitter_max_ms:
        problems.append(f"jitter {stats.jitter_ms:.1f} ms > {profile.jitter_max_ms:.0f} ms")
    return problems


_PING_TIME = re.compile(r"time[=<]([\d.]+)\s*ms")
_PING_SUMMARY = re.compile(r"(\d+) packets transmitted, (\d+) (?:packets )?received")


def parse_ping(output: str) -> tuple[list[float], int]:
    """Round-trip times (ms) and the number of probes sent, from iputils ``ping`` output."""
    rtts = [float(m) for m in _PING_TIME.findall(output)]
    summary = _PING_SUMMARY.search(output)
    sent = int(summary.group(1)) if summary else len(rtts)
    return rtts, sent


def ping(host: str, count: int = 50, interval_s: float = 0.2, timeout_s: float = 1.0) -> LinkStats:
    """ICMP round trips to ``host`` with the system ``ping`` (intervals below 0.2 s need root)."""
    if shutil.which("ping") is None:
        raise RuntimeError("`ping` not found; install iputils-ping")
    cmd = ["ping", "-n", "-c", str(count), "-i", str(interval_s), "-W", str(max(1, round(timeout_s))), host]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=count * interval_s + 10).stdout
    return link_stats(*parse_ping(out))


@dataclass
class StreamStats:
    """Arrival statistics of one message type."""

    count: int
    rate_hz: float
    interval_p95_ms: float
    max_gap_ms: float


# The state the controller runs on, sent at ~200 Hz: a gap longer than the deadman here is a real problem.
# The other messages (dev_info, fault_info, version, resources, speed_set...) are periodic reports at ~2 Hz
# by design, so the deadman does not apply to them.
CONTROL_STREAMS = ("feedback", "imu_info", "leg_joint_info", "odom_info")


def stream_problems(streams: dict[str, StreamStats], profile: LinkProfile) -> list[str]:
    """Reasons for NO-GO from the arrival statistics of each message type; empty means GO."""
    problems = []
    for kind in CONTROL_STREAMS:
        s = streams.get(kind)
        if s is None or s.count < 2:
            problems.append(f"{kind}: not received")
        elif s.max_gap_ms > 1e3 * profile.deadman_s:
            problems.append(f"{kind}: gap {s.max_gap_ms:.0f} ms > deadman {1e3 * profile.deadman_s:.0f} ms")
    if "<unparsed>" in streams:
        problems.append("unparsed payloads: check protocol.decode against the raw log")
    return problems


def stream_stats(arrivals_s: list[float]) -> StreamStats:
    t = np.asarray(arrivals_s, dtype=float)
    if t.size < 2:
        return StreamStats(int(t.size), 0.0, float("nan"), float("nan"))
    dt = np.diff(t) * 1e3
    return StreamStats(
        int(t.size), float((t.size - 1) / (t[-1] - t[0])), float(np.percentile(dt, 95)), float(dt.max())
    )
