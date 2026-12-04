import ctypes
import json
import math
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

from qb1.robots.quadruped import ClientConfig, Command, Quadruped, QuadrupedConfig, lowlevel, protocol
from qb1.robots.quadruped.client import HighLevelClient, robot_software
from qb1.robots.quadruped.mock_robot import MockRobot


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


FIXTURE = Path(__file__).parent / "fixtures" / "robot_state_2026-12-04.json"


def _real_samples() -> dict[str, dict]:
    return {m["type"]: m for m in json.loads(FIXTURE.read_text())["messages"]}


def test_remote_message_is_normalised():
    # semantic forward 2.0 (clipped to 1), yaw -0.5 (right), lateral 0.25 (left)
    msg = json.loads(protocol.remote("sdk", 2.0, -0.5, 0.25))
    assert msg["joystick"] == [-0.25, -1.0, 0.5, 0.0]
    assert len(msg["button"]) == protocol.NUM_BUTTONS


def test_joystick_uses_the_firmware_slots_and_signs():
    # The firmware reads [lateral (+right), forward (+backward), yaw (+right), head], measured on the robot.
    wire = protocol.joystick_to_wire
    assert wire(1, 0, 0) == [0.0, -1.0, 0.0, 0.0]  # forward: slot 1, negated
    assert wire(0, 1, 0) == [0.0, 0.0, -1.0, 0.0]  # turn left (REP-103 +): slot 2, negated
    assert wire(0, 0, 1) == [-1.0, 0.0, 0.0, 0.0]  # strafe left (REP-103 +): slot 0, negated
    assert wire(0, 0, 0, 0.5) == [0.0, 0.0, 0.0, 0.5]  # head untouched
    assert all(math.copysign(1.0, v) == 1.0 for v in wire(0, 0, 0))  # no -0.0 on the wire
    assert protocol.wire_to_joystick(wire(0.3, -0.2, 0.1, 0.4)) == pytest.approx((0.3, -0.2, 0.1, 0.4))


def test_decode_real_robot_samples():
    samples = _real_samples()
    state = protocol.RobotState()
    for kind, msg in samples.items():
        assert protocol.decode(json.dumps(msg).encode(), state) == kind

    assert (state.control_mode, state.motion_mode, state.motion_type, state.function_mode) == (
        "init",
        "rest",
        "unknown",
        "remote",
    )
    assert state.motor_temp is not None and state.motor_temp.shape == (16,)
    np.testing.assert_array_equal(state.motor_temp[:4], [31, 30, 29, 0])
    assert state.temp_flag == 0

    # quat is w, x, y, z: its yaw equals rpy[2]
    w, x, y, z = state.quat_wxyz
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    assert yaw == pytest.approx(state.rpy[2], abs=1e-3)
    assert state.acc[2] == pytest.approx(9.54, abs=0.01)

    # leg_joint_info nests its 12 arrays: (abad, hip, knee, foot) x (position, _vel, _torque)
    leg = samples["leg_joint_info"]["leg_joint_info"]
    assert len(leg) == 12
    for j, name in enumerate(("abad", "hip", "knee", "foot")):
        np.testing.assert_array_equal(state.joint_pos[:, j], leg[f"leg_{name}_joint"])
        np.testing.assert_array_equal(state.joint_vel[:, j], leg[f"leg_{name}_joint_vel"])
        np.testing.assert_array_equal(state.joint_torque[:, j], leg[f"leg_{name}_joint_torque"])

    np.testing.assert_allclose(state.position, samples["odom_info"]["position"])
    np.testing.assert_allclose(state.lin_vel_body, samples["odom_info"]["v_body"])
    assert state.battery_percent == 73.0
    assert state.model == "XG"
    assert state.faults[0]["submodule"] == "logitech_connect"
    assert state.speed_level == "low"
    np.testing.assert_allclose(state.speed_limits["low"], [1.0, 0.5, 1.0])
    np.testing.assert_allclose(state.speed_limits["mid"], [2.0, 0.8, 2.0])
    np.testing.assert_allclose(state.speed_limits["high"], [3.0, 1.0, 3.0])


def test_decode_reads_every_joint_of_the_nested_layout():
    names = ("abad", "hip", "knee", "foot")
    inner = {f"leg_{n}_joint": [10 * j + i for i in range(4)] for j, n in enumerate(names)}
    raw = json.dumps({"type": "leg_joint_info", "leg_joint_info": inner}).encode()
    state = protocol.RobotState()
    assert protocol.decode(raw, state) == "leg_joint_info"
    expected = [[0, 10, 20, 30], [1, 11, 21, 31], [2, 12, 22, 32], [3, 13, 23, 33]]
    np.testing.assert_array_equal(state.joint_pos, expected)


def test_decode_drops_malformed_fields_without_raising():
    state = protocol.RobotState()
    bad = {"type": "feedback", "control_mode": "rl", "motor_temp": ["hot"] * 16}
    assert protocol.decode(json.dumps(bad).encode(), state) is None
    assert protocol.decode(json.dumps({"type": "imu_info", "quat": "w"}).encode(), state) is None
    no_power = {"type": "dev_info", "battery": {"power": None}}
    assert protocol.decode(json.dumps(no_power).encode(), state) is None


def test_decode_tolerates_nesting_and_garbage():
    state = protocol.RobotState()
    assert protocol.decode(b"not json", state) is None
    raw = json.dumps({"type": "leg_joint_info", "data": {"leg_knee_joint": [1, 2, 3, 4]}}).encode()
    assert protocol.decode(raw, state) == "leg_joint_info"
    np.testing.assert_array_equal(state.joint_pos[:, 2], [1, 2, 3, 4])


def test_lowlevel_struct_sizes_match_abi():
    assert ctypes.sizeof(lowlevel.CommandBlock) == 344
    assert ctypes.sizeof(lowlevel.StateBlock) == 264
    assert ctypes.sizeof(lowlevel.ImuSegment) == 48


def test_lowlevel_maps_leg_order(tmp_path):
    for name, size in lowlevel._SIZES.items():
        (tmp_path / name).write_bytes(b"\0" * size)
    iface = lowlevel.LowLevelInterface(shm_dir=tmp_path)
    q = np.arange(16, dtype=np.float32).reshape(4, 4)
    iface.write(q, kp=np.full((4, 4), 20.0), kd=np.ones((4, 4)))
    # canonical FL (index 0) is stored at shared-memory index 1
    assert iface._spline.cmd.legs[1].abad.p_des == pytest.approx(0.0)
    assert iface._spline.cmd.legs[0].abad.p_des == pytest.approx(4.0)
    assert iface._spline.cmd.consumer_flags[lowlevel.CONSUMER_CONTROL] == 1
    iface.close()


def test_client_drives_mock_robot():
    robot_port, client_port = _free_port(), _free_port()
    with MockRobot(listen_port=robot_port, client_port=client_port) as mock:
        cfg = QuadrupedConfig(
            client=ClientConfig(
                robot_ip="127.0.0.1", send_port=robot_port, recv_port=client_port, bind_ip="127.0.0.1"
            )
        )
        with Quadruped(cfg) as robot:
            assert mock.controller_role == "sdk"
            assert mock.standing
            for _ in range(25):
                robot.send_action({"vx": 0.5, "vy": 0.0, "wz": 0.0})
                time.sleep(0.02)
            obs = robot.get_observation()
        state = robot.client.state()
        assert obs["base.position"][0] > 0.1
        assert abs(obs["base.position"][1]) < 1e-6
        assert obs["base.lin_vel"][0] == pytest.approx(0.5, abs=1e-3)
        assert obs["joints.pos"].reshape(4, 4)[:, 1] == pytest.approx([0.7] * 4)
        assert state.control_mode == "rl" and state.function_mode == "sdk"
        np.testing.assert_allclose(state.speed_limits["high"], [3.0, 1.0, 3.0])
        # forward rides wire slot 1, negated
        remotes = [m["joystick"] for m in mock.received if m["type"] == "remote"]
        assert remotes[0][1] < 0 and remotes[0][0] == 0.0 and remotes[0][2] == 0.0
        kinds = {m["type"] for m in mock.received}
        assert {"heartbeat", "cmd", "remote"} <= kinds
        assert any(m.get("cmd") == Command.STAND_UP for m in mock.received)


def test_client_reads_a_dev_robot_through_the_gateway_relay():
    """On a QB1 dev robot the state reaches the PC only through the gateway's relay (UDP 8082 there)."""
    robot_port, client_port, relay_port = _free_port(), _free_port(), _free_port()
    with MockRobot(listen_port=robot_port, client_port=_free_port(), relay_port=relay_port) as mock:
        cfg = ClientConfig(
            robot_ip="127.0.0.1",
            send_port=robot_port,
            recv_port=client_port,
            bind_ip="127.0.0.1",
            relay_port=relay_port,
        )
        client = HighLevelClient(cfg)
        client.start()
        try:
            assert client.wait_for_connection(timeout=2.0)
            assert ("127.0.0.1", client_port) in mock.subscribers
            assert client.state().battery_percent == 73
        finally:
            client.stop()

        cfg.relay_port = None  # no subscription: nothing comes back from a dev robot
        cfg.recv_port = _free_port()
        client = HighLevelClient(cfg)
        client.start()
        try:
            assert not client.wait_for_connection(timeout=0.5)
        finally:
            client.stop()


def test_robot_software_reads_the_gateway_version():
    class Gateway(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"version": "1.0.0-dev.3+abc1234", "profile": "dev"}).encode()
            self.send_response(200 if self.path == "/version" else 404)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Gateway)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        got = robot_software("127.0.0.1", server.server_address[1])
        assert got == {"version": "1.0.0-dev.3+abc1234", "profile": "dev"}
    finally:
        server.shutdown()
        server.server_close()
    assert robot_software("127.0.0.1", server.server_address[1], timeout=0.2) is None
