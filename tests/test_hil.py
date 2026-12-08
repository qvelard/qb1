"""Hardware-in-the-loop, high level: link profiles, link checks and RealNavEnv against the mock robot,
directly and through a lossy relay that emulates Wi-Fi."""

from __future__ import annotations

import contextlib
import json
import math
import socket
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from net_emulator import LossyRelay

from qb1.envs.nav_env import NavAction, Twist
from qb1.envs.real_nav_env import RealNavEnv, RealNavEnvConfig, clip_twist
from qb1.robots.quadruped import ClientConfig
from qb1.robots.quadruped.link import (
    CONTROL_STREAMS,
    PROFILES,
    assess,
    link_stats,
    parse_ping,
    stream_problems,
    stream_stats,
)
from qb1.robots.quadruped.mock_robot import MockRobot

PING_OUTPUT = """PING 192.168.234.1 (192.168.234.1) 56(84) bytes of data.
64 bytes from 192.168.234.1: icmp_seq=1 ttl=64 time=0.412 ms
64 bytes from 192.168.234.1: icmp_seq=2 ttl=64 time=0.388 ms
64 bytes from 192.168.234.1: icmp_seq=4 ttl=64 time=1.20 ms

--- 192.168.234.1 ping statistics ---
4 packets transmitted, 3 received, 25% packet loss, time 603ms
rtt min/avg/max/mdev = 0.388/0.666/1.200/0.377 ms
"""


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_parse_ping_and_assess() -> None:
    rtts, sent = parse_ping(PING_OUTPUT)
    assert rtts == [0.412, 0.388, 1.20] and sent == 4
    stats = link_stats(rtts, sent)
    assert stats.loss == pytest.approx(0.25)
    assert stats.jitter_ms == pytest.approx((0.024 + 0.812) / 2)
    assert any("loss" in p for p in assess(stats, PROFILES["ethernet"]))
    good = link_stats([0.4] * 100, 100)
    assert assess(good, PROFILES["ethernet"]) == []
    slow = link_stats([150.0] * 100, 100)
    assert any("RTT" in p for p in assess(slow, PROFILES["wifi"]))
    assert assess(link_stats([], 10), PROFILES["wifi"]) == ["no reply"]


def test_stream_stats() -> None:
    s = stream_stats([0.0, 0.02, 0.04, 0.10])
    assert s.count == 4 and s.rate_hz == pytest.approx(30.0)
    assert s.max_gap_ms == pytest.approx(60.0)


def test_stream_problems_deadman_on_control_streams_only() -> None:
    eth = PROFILES["ethernet"]
    fast = stream_stats([i * 0.005 for i in range(400)])  # 200 Hz
    slow = stream_stats([i * 0.5 for i in range(5)])  # 2 Hz: a report, not control state
    streams = {kind: fast for kind in CONTROL_STREAMS} | {"version": slow, "fault_info": slow}
    assert stream_problems(streams, eth) == []
    gappy = stream_stats([0.0, 0.005, 0.5])
    problems = stream_problems({**streams, "imu_info": gappy}, eth)
    assert problems == ["imu_info: gap 495 ms > deadman 200 ms"]
    del streams["odom_info"]
    assert stream_problems({**streams, "<unparsed>": fast}, eth) == [
        "odom_info: not received",
        "unparsed payloads: check protocol.decode against the raw log",
    ]


def test_profiles_and_clip() -> None:
    eth, wifi = PROFILES["ethernet"], PROFILES["wifi"]
    assert eth.command_rate_hz > wifi.command_rate_hz and eth.deadman_s < wifi.deadman_s
    # robot eth0 static address; robot is the Wi-Fi access point (measured 2026-12-04)
    assert (eth.robot_ip, wifi.robot_ip) == ("192.168.168.168", "192.168.234.1")
    assert wifi.stop_repeats > eth.stop_repeats >= 1
    t = clip_twist(Twist(vx=2.0, vy=-1.0, wz=3.0, duration_s=-1.0), 0.3, 0.5)
    assert (t.vx, t.vy, t.wz, t.duration_s) == (0.3, -0.3, 0.5, 0.0)


def _wait_for_zero(mock: MockRobot, timeout: float = 0.5) -> None:
    end = time.monotonic() + timeout
    while mock.cmd != (0.0, 0.0, 0.0) and time.monotonic() < end:
        time.sleep(0.005)


@contextlib.contextmanager
def _setup(
    link: str, *, relay: dict | None = None, raw_log: Path | None = None
) -> Iterator[tuple[RealNavEnv, MockRobot]]:
    robot_port, client_port = _free_port(), _free_port()
    stack = contextlib.ExitStack()
    with stack:
        if relay is None:
            mock = stack.enter_context(MockRobot(listen_port=robot_port, client_port=client_port))
            send_port = robot_port
        else:
            client_side, robot_side = _free_port(), _free_port()
            mock = stack.enter_context(MockRobot(listen_port=robot_port, client_port=robot_side))
            stack.enter_context(
                LossyRelay(
                    client_side_port=client_side,
                    robot_side_port=robot_side,
                    robot_port=robot_port,
                    client_port=client_port,
                    **relay,
                )
            )
            send_port = client_side
        cfg = RealNavEnvConfig(
            link=link,
            robot_ip="127.0.0.1",
            client=ClientConfig(
                send_port=send_port, recv_port=client_port, bind_ip="127.0.0.1", raw_log=raw_log
            ),
        )
        env = RealNavEnv(cfg)
        try:
            yield env, mock
        finally:
            env.close()


@pytest.mark.parametrize(
    ("link", "relay"),
    [
        ("ethernet", None),
        ("wifi", {"latency_ms": 20.0, "jitter_ms": 10.0, "loss": 0.1}),
    ],
)
def test_real_nav_env_step(link: str, relay: dict | None) -> None:
    with _setup(link, relay=relay) as (env, mock):
        obs, info = env.reset()
        assert info["link"] == link
        np.testing.assert_allclose(obs.position[:2], 0.0, atol=1e-6)
        obs, done, truncated, info = env.step(Twist(vx=0.6, duration_s=1.0))  # capped to 0.3 m/s
        time.sleep(0.3)  # let the last messages through the relay
        obs, *_ = env.step(Twist(duration_s=0.0))
        assert not done and not truncated
        assert info["twist"].vx == pytest.approx(0.3)
        assert 0.15 < obs.position[0] < 0.45, obs.position
        _wait_for_zero(mock)  # the relay delays packets by up to 30 ms
        assert mock.cmd == (0.0, 0.0, 0.0), "the step must end with a zero command"
        assert obs.rgb.shape[1] <= env.profile.image_max_width
        assert obs.camera_pose[:3, 2] == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)  # camera looks forward


def test_turn_and_stop() -> None:
    with _setup("ethernet") as (env, mock):
        env.reset()
        obs, *_ = env.step(Twist(wz=0.5, duration_s=1.0))
        time.sleep(0.1)
        obs, *_ = env.step(Twist(duration_s=0.0))
        assert obs.yaw == pytest.approx(0.5, abs=0.15)
        _, done, *_ = env.step(NavAction.STOP)
        assert done and mock.cmd == (0.0, 0.0, 0.0)


def test_zero_command_on_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    with _setup("ethernet") as (env, mock):
        env.reset()
        calls = {"n": 0}
        original = env.robot.send_action

        def flaky(action: dict) -> dict:
            calls["n"] += 1
            if calls["n"] == 5 and action["vx"] != 0.0:
                raise OSError("network unreachable")
            return original(action)

        monkeypatch.setattr(env.robot, "send_action", flaky)
        with pytest.raises(OSError):
            env.step(Twist(vx=0.3, duration_s=1.0))
        time.sleep(0.05)
        assert mock.cmd == (0.0, 0.0, 0.0)


def test_raw_log(tmp_path: Path) -> None:
    log = tmp_path / "raw.jsonl"
    with _setup("ethernet", raw_log=log) as (env, _):
        env.reset()
        time.sleep(0.2)
    lines = log.read_text().splitlines()
    assert lines
    t, payload = lines[0].split(" ", 1)
    assert float(t) > 0 and json.loads(payload)["type"] in {"imu_info", "odom_info", "feedback"}
    assert not math.isnan(float(t))
