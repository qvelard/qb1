import ctypes
import json
import socket
import time

import numpy as np
import pytest

from qb1.robots.quadruped import ClientConfig, Command, Quadruped, QuadrupedConfig, lowlevel, protocol
from qb1.robots.quadruped.mock_robot import MockRobot


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_remote_message_is_normalised():
    msg = json.loads(protocol.remote("sdk", 2.0, -0.5, 0.25))
    assert msg["joystick"] == [1.0, -0.5, 0.25, 0.0]
    assert len(msg["button"]) == protocol.NUM_BUTTONS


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
        assert obs["base.position"][0] > 0.1
        assert obs["base.lin_vel"][0] == pytest.approx(0.5, abs=1e-3)
        kinds = {m["type"] for m in mock.received}
        assert {"heartbeat", "cmd", "remote"} <= kinds
        assert any(m.get("cmd") == Command.STAND_UP for m in mock.received)
