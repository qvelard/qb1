"""Onboard locomotion: rotations, joint layout, the PC -> robot command channel, the runner's state machine
(fake joint interface) and the full chain against the shared-memory simulator."""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from net_emulator import LossyRelay

from qb1.deploy.joints import JointCalibration, JointMap
from qb1.deploy.locomotion_runner import LocomotionRunner, Mode, RunnerConfig
from qb1.description import load_description
from qb1.robots.quadruped.lowlevel import LowLevelState
from qb1.robots.quadruped.onboard import (
    CommandFilter,
    OnboardClient,
    OnboardClientConfig,
    OnboardCommand,
    OnboardServer,
    OnboardServerConfig,
)
from qb1.utils.rotations import projected_gravity, quat_rotate_inverse, tilt


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _roll(deg: float) -> np.ndarray:
    a = np.radians(deg) / 2
    return np.array([np.cos(a), np.sin(a), 0.0, 0.0])


# -- rotations and joint layout


def test_rotations() -> None:
    np.testing.assert_allclose(projected_gravity(np.array([1.0, 0, 0, 0])), [0, 0, -1], atol=1e-12)
    assert tilt(_roll(30.0)) == pytest.approx(np.radians(30.0))
    # the simulator module re-exports the same functions
    pytest.importorskip("mujoco")
    from qb1.sim import mujoco_robot

    assert mujoco_robot.quat_rotate_inverse is quat_rotate_inverse


@pytest.mark.parametrize("n", [12, 16])
def test_joint_map_round_trip(n: int) -> None:
    jm = JointMap(n)
    q = np.arange(n, dtype=float)
    slots = jm.q_to_motor(q)
    assert slots.shape == (4, 4)
    np.testing.assert_allclose(jm.q_from_motor(slots), q)
    assert slots[1, 0] == 3.0  # FR abad
    assert jm.used[:, 3].all() == (n == 16)  # wheel in the foot slot
    if n == 16:
        assert slots[2, 3] == 14.0  # RL wheel


def test_joint_calibration(tmp_path: Path) -> None:
    sign = [1.0] * 12
    sign[2] = -1.0
    path = tmp_path / "cal.yaml"
    path.write_text(f"sign: {sign}\noffset: {[0.1] * 12}\n")
    jm = JointMap(12, JointCalibration.load(path, 12))
    q = np.linspace(-1, 1, 12)
    motor = jm.q_to_motor(q)
    assert motor[0, 2] == pytest.approx(-q[2] + 0.1)
    np.testing.assert_allclose(jm.q_from_motor(motor), q, atol=1e-6)
    path.write_text("sign: [2.0]\n")
    with pytest.raises(ValueError):
        JointCalibration.load(path, 12)


# -- command channel


def _msg(seq: int, t: float, session: str = "a", **kw: object) -> dict:
    return {"type": "cmd", "session": session, "seq": seq, "t": t, "vx": 0.1, **kw}


def test_command_filter_order_and_age() -> None:
    f = CommandFilter(max_age_s=0.1)
    clock_offset = 1000.0  # robot clock ahead of the PC clock
    assert f.accept(_msg(1, 0.00), 0.010 + clock_offset)
    assert f.accept(_msg(3, 0.02), 0.030 + clock_offset)
    assert f.accept(_msg(2, 0.01), 0.031 + clock_offset) is None  # out of order
    assert f.accept(_msg(3, 0.02), 0.032 + clock_offset) is None  # duplicate
    assert f.accept(_msg(4, 0.03), 0.300 + clock_offset) is None  # 0.26 s late: stale
    assert f.accept(_msg(5, 0.31), 0.320 + clock_offset)
    assert f.accept(_msg(1, 5.0, session="b"), 5.01 + clock_offset)  # client restart
    assert f.accept(_msg(6, 0.4, mode="fly"), 0.41 + clock_offset) is None
    assert f.accept({"type": "cmd", "seq": "x"}, 1.0) is None
    assert (f.dropped_order, f.dropped_stale, f.dropped_invalid) == (2, 1, 2)


def test_onboard_channel_over_lossy_wifi() -> None:
    server_port, client_port = _free_port(), _free_port()
    client_side, robot_side = _free_port(), _free_port()
    relay = LossyRelay(
        client_side_port=client_side,
        robot_side_port=robot_side,
        robot_port=server_port,
        client_port=client_port,
        latency_ms=20.0,
        jitter_ms=10.0,
        loss=0.1,
    )
    server = OnboardServer(OnboardServerConfig(bind_ip="127.0.0.1", port=server_port, max_age_s=0.2))
    client = OnboardClient(
        OnboardClientConfig(
            robot_ip="127.0.0.1", port=client_side, bind_ip="127.0.0.1", recv_port=client_port
        )
    )
    accepted: list[int] = []
    with relay, server, client:
        for i in range(150):
            client.send(vx=0.01 * i, mode="policy")
            cmd, _ = server.latest()
            if cmd is not None and (not accepted or cmd.seq != accepted[-1]):
                accepted.append(cmd.seq)
                server.send_telemetry({"mode": "policy"})
            time.sleep(0.004)
        time.sleep(0.1)
        telemetry, _ = client.telemetry()
    f = server.filter
    assert accepted == sorted(accepted) and len(set(accepted)) == len(accepted)
    assert f.accepted > 80 and f.dropped_order > 0, (f.accepted, f.dropped_order)  # jitter reorders packets
    assert telemetry is not None and telemetry["mode"] == "policy" and telemetry["ack_seq"] > 0


# -- runner state machine, fake joint interface


class FakeJoints:
    def __init__(self, q: np.ndarray) -> None:
        self.jm = JointMap(len(q))
        self.q = np.asarray(q, dtype=float)
        self.quat = np.array([1.0, 0.0, 0.0, 0.0])
        self.stamp = 0
        self.freeze = False
        self.writes = 0

    def read(self) -> LowLevelState:
        if not self.freeze:
            self.stamp += 1_000_000
        z = np.zeros((4, 4), dtype=np.float32)
        return LowLevelState(
            self.jm.q_to_motor(self.q), z, z, self.quat.copy(), np.zeros(3), np.zeros(3), self.stamp
        )

    def write(self, q_des, kp, kd, dq_des=None) -> None:  # type: ignore[no-untyped-def]
        self.writes += 1

    def close(self) -> None:
        pass


class RecordingPolicy:
    def __init__(self, n: int) -> None:
        self.n, self.commands, self.resets, self.nan = n, [], 0, False

    def reset(self) -> None:
        self.resets += 1

    def observation(self, quat, ang_vel, q, dq, command):  # type: ignore[no-untyped-def]
        self.commands.append(np.asarray(command).copy())
        return np.zeros(4, dtype=np.float32)

    def act(self, obs):  # type: ignore[no-untyped-def]
        return np.full(self.n, np.nan if self.nan else 0.0, dtype=np.float32)

    def targets(self, action):  # type: ignore[no-untyped-def]
        return np.zeros(12) + action[:12], np.zeros(self.n - 12)


class Commands:
    def __init__(self) -> None:
        self.cmd: OnboardCommand | None = None
        self.age = 0.0

    def set(self, mode: str | None, vx: float = 0.0, age: float = 0.0) -> None:
        self.cmd, self.age = OnboardCommand(vx, 0.0, 0.0, mode, 1, "s"), age

    def latest(self) -> tuple[OnboardCommand | None, float]:
        return self.cmd, self.age


def _runner(**overrides: object) -> tuple[LocomotionRunner, FakeJoints, RecordingPolicy, Commands]:
    desc = load_description("point_foot")
    q0 = np.asarray(desc.default_pose())
    joints, policy, commands = FakeJoints(q0), RecordingPolicy(12), Commands()
    cfg = RunnerConfig(stand_duration_s=0.0, realtime=False, **overrides)  # type: ignore[arg-type]
    runner = LocomotionRunner(
        cfg,
        joints,
        policy,
        commands,
        control_dt=0.02,
        num_joints=12,
        default_q=q0,
        kp=40.0,
        kd=1.0,
        wheel_kd=0.5,
    )
    return runner, joints, policy, commands


def _to_policy(runner: LocomotionRunner, commands: Commands) -> None:
    commands.set("policy")
    for _ in range(3):
        runner.step()
    assert runner.mode == Mode.POLICY


def test_runner_modes_and_speed_caps() -> None:
    runner, _, policy, commands = _runner(max_speed=0.3)
    runner.step()
    assert runner.mode == Mode.PASSIVE
    commands.set("stand")
    runner.step()
    assert runner.mode == Mode.STAND
    _to_policy(runner, commands)
    assert policy.resets == 1
    commands.set("policy", vx=2.0)
    runner.step()
    assert policy.commands[-1][0] == pytest.approx(0.3)
    # passive while standing would drop the robot: damping instead, then passive
    commands.set("passive")
    runner.step()
    assert runner.mode == Mode.DAMPING
    runner.step()
    assert runner.mode == Mode.PASSIVE and runner.faults == []


def test_deadman_stops_in_place() -> None:
    runner, _, policy, commands = _runner(link="wifi")
    _to_policy(runner, commands)
    commands.set("policy", vx=0.2, age=0.1)
    info = runner.step()
    assert policy.commands[-1][0] == pytest.approx(0.2) and not info["deadman"]
    commands.set("policy", vx=0.2, age=0.6)  # beyond the 0.5 s Wi-Fi deadman
    info = runner.step()
    assert runner.mode == Mode.POLICY, "a link drop must not drop the robot"
    assert info["deadman"] and not policy.commands[-1].any()
    commands.set("policy", vx=0.2, age=0.0)  # link back
    runner.step()
    assert policy.commands[-1][0] == pytest.approx(0.2)


@pytest.mark.parametrize("fault", ["tilt", "joint", "imu", "nan", "writer"])
def test_faults_latch_damping(fault: str) -> None:
    runner, joints, policy, commands = _runner()
    _to_policy(runner, commands)
    if fault == "tilt":
        joints.quat = _roll(60.0)
    elif fault == "joint":
        joints.q[2] = 0.5  # knee beyond its upper limit
    elif fault == "imu":
        joints.freeze = True
        runner.step()
        time.sleep(0.06)
    elif fault == "nan":
        policy.nan = True
    else:
        runner.writer._max_gap = 0.05  # one 50 ms gap between two 1 kHz writes
    runner.step()
    assert runner.mode == Mode.DAMPING and runner.faults, fault
    for _ in range(3):  # still requesting policy: stays damped
        runner.step()
    assert runner.mode == Mode.DAMPING


# -- full chain: UDP client -> server -> runner -> shared memory -> MuJoCo


def _zero_policy(out: Path, variant: str) -> Path:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    from qb1.locomotion.spec import LocomotionSpec

    spec = LocomotionSpec.from_description(load_description(variant))
    w = numpy_helper.from_array(np.zeros((spec.num_obs, spec.num_joints), np.float32), "w")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["obs", "w"], ["actions"])],
        "zero_policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, spec.num_obs])],
        [helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, spec.num_joints])],
        [w],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, out / "policy.onnx")
    spec.save(out / "policy.json")
    return out / "policy.onnx"


def test_stand_and_hold_through_shared_memory(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    pytest.importorskip("onnxruntime")
    from qb1.sim.shm_sim import ShmSim, ShmSimConfig

    policy = _zero_policy(tmp_path, "point_foot")
    port = _free_port()
    with ShmSim(ShmSimConfig(variant="point_foot", start="lying")) as sim:
        cfg = RunnerConfig(
            policy=str(policy),
            variant="point_foot",
            shm_dir=sim.shm_dir,
            realtime=False,
            max_writer_gap_s=0.05,  # shared CI machines; the robot keeps the 8 ms default
            server=OnboardServerConfig(bind_ip="127.0.0.1", port=port),
        )
        server = OnboardServer(cfg.server).start()
        runner = LocomotionRunner.from_config(cfg, commands=server)
        client = OnboardClient(OnboardClientConfig(robot_ip="127.0.0.1", port=port, bind_ip="127.0.0.1"))
        stop = threading.Event()

        def pc() -> None:
            while not stop.is_set():
                client.send(mode="policy")
                time.sleep(0.02)

        sender = threading.Thread(target=pc, daemon=True)
        try:
            runner.start()
            sender.start()
            runner.run(3.0, telemetry=server)  # 2 s stand-up, then the policy
            assert runner.mode == Mode.POLICY, runner.last_info
            dropped_before = sim.ground_truth["dropped"]
            runner.run(5.0, telemetry=server)
            gt = sim.ground_truth
            assert runner.mode == Mode.POLICY and not runner.faults, runner.last_info
            assert gt["height"] > 0.2 and np.degrees(gt["tilt"]) < 30.0, gt
            # Shared CI machines can deschedule the writer briefly: allow 0.1 % of the 5000 cycles.
            # On the robot, the runner's own check (max_writer_gap_s, 8 ms) turns a long gap into DAMPING.
            assert gt["dropped"] - dropped_before <= 5, "the 1 kHz writer let the motor watchdog fire"
            telemetry, age = client.telemetry()
            assert telemetry is not None and telemetry["mode"] == "policy" and age < 0.5

            sim.inject("freeze_imu")
            runner.run(0.3, telemetry=server)
            assert runner.mode == Mode.DAMPING and any("IMU" in f for f in runner.faults)
        finally:
            stop.set()
            runner.close()
            client.close()
            server.close()
