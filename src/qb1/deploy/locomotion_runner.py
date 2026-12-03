"""Onboard locomotion runner: the exported policy on the real joints, supervised from the PC.

Runs on the robot's onboard computer, the only machine with the joint-level shared memory, with the vendor
walking controller stopped. Needs only numpy, onnxruntime and pyyaml (the ``deploy`` extra).

Two loops:

- **Writer thread, 1 kHz.** Repeats the current joint command through :class:`LowLevelInterface`. The motor
  process drops the command when no fresh one arrives for about 10 cycles, so this thread never waits on
  the policy or the network. It reports gaps between writes.
- **Control loop, at ``spec.control_dt``.** Reads the joint and IMU state, checks faults, runs the state
  machine and the policy, and hands the new command to the writer.

State machine (``mode`` requested by the PC through :mod:`qb1.robots.quadruped.onboard`)::

    PASSIVE --stand--> STAND --(pose reached)--> POLICY
       ^                 ^  <------policy off------ |
       |                 |                          |
       +--passive-- DAMPING <--- any fault, or operator request

- ``PASSIVE``: zero gains (motors free).
- ``STAND``: joint PD from the measured pose to the default pose over ``stand_duration_s``, then hold.
- ``POLICY``: the policy tracks the PC's body twist, clipped to the speed caps.
- ``DAMPING``: zero stiffness, joint damping only; the robot sinks slowly. Latched: leaving it needs an
  explicit ``passive`` request.

Faults (checked in STAND and POLICY) switch to DAMPING: base tilt, joint outside its limits, IMU sample not
updated, gap in the 1 kHz writes, non-finite policy output.

**Link loss is not a fault.** When no fresh command has arrived for the link profile's deadman time, the
policy keeps running with a zero twist: the robot stops in place and stays standing, which is the right
reaction to a Wi-Fi drop. It walks again when commands come back.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from qb1.deploy.joints import JointCalibration, JointMap
from qb1.description import LEG_JOINTS, load_description
from qb1.robots.quadruped.link import link_profile
from qb1.robots.quadruped.lowlevel import SHM_DIR, LowLevelState
from qb1.robots.quadruped.onboard import OnboardCommand, OnboardServerConfig
from qb1.utils.rotations import tilt

log = logging.getLogger(__name__)


class Mode(str, Enum):
    PASSIVE = "passive"
    STAND = "stand"
    POLICY = "policy"
    DAMPING = "damping"


class JointInterface(Protocol):
    def read(self) -> LowLevelState: ...
    def write(
        self, q_des: np.ndarray, kp: np.ndarray, kd: np.ndarray, dq_des: np.ndarray | None = None
    ) -> None: ...
    def close(self) -> None: ...


class CommandSource(Protocol):
    def latest(self) -> tuple[OnboardCommand | None, float]: ...


class Policy(Protocol):
    def reset(self) -> None: ...
    def observation(
        self,
        quat_wxyz: np.ndarray,
        ang_vel_body: np.ndarray,
        q: np.ndarray,
        dq: np.ndarray,
        command: np.ndarray,
    ) -> np.ndarray: ...
    def act(self, obs: np.ndarray) -> np.ndarray: ...
    def targets(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass
class RunnerConfig:
    policy: str = "outputs/locomotion/policy.onnx"  # path or Hugging Face repo id (policy.onnx + policy.json)
    variant: str = "point_foot"
    shm_dir: Path = SHM_DIR
    calibration: Path | None = None  # YAML with per-joint sign and offset (qb1.deploy.joints)
    link: str = "ethernet"  # sets the deadman time
    deadman_s: float | None = None  # None: the link profile's value
    max_speed: float = 0.3  # cap on the PC's vx and vy, m/s
    max_yaw_rate: float = 0.5  # cap on the PC's wz, rad/s
    initial_mode: str = "passive"  # mode requested until the PC sends one
    stand_duration_s: float = 2.0  # interpolation from the measured pose to the default pose
    stand_kp: float = 80.0  # N*m/rad; STAND holds the pose without a policy: stiffer than the policy's gains
    stand_kd: float = 2.0  # N*m*s/rad
    damping_kd: float = 2.0  # N*m*s/rad, DAMPING mode
    exit_damping_s: float = 1.0  # damping held on exit before the writer stops
    max_tilt_deg: float = 40.0  # fault: base tilt
    joint_limit_margin: float = 0.1  # fault: rad beyond the description limits
    imu_timeout_s: float = 0.05  # fault: IMU sample not updated
    max_writer_gap_s: float = 0.008  # the motor process gives up after about 10 ms
    writer_hz: float = 1000.0  # joint command rate expected by the motor process
    realtime: bool = True  # SCHED_FIFO for the writer thread when permitted
    gil_switch_interval_s: float = 0.0005  # CPython's 5 ms default is too long for a 1 kHz writer
    telemetry_hz: float = 10.0  # robot -> PC
    dry_run: bool = False  # read and compute, never write: for checks on a stand
    server: OnboardServerConfig = field(default_factory=OnboardServerConfig)


class JointWriter:
    """Repeats the latest joint command at ``rate_hz`` in a background thread."""

    def __init__(self, iface: JointInterface, rate_hz: float, *, dry_run: bool, realtime: bool) -> None:
        self.iface, self.period, self.dry_run, self.realtime = iface, 1.0 / rate_hz, dry_run, realtime
        zeros = np.zeros((4, 4), dtype=np.float32)
        self._cmd = (zeros, zeros, zeros, zeros)  # q_des, kp, kd, dq_des
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._max_gap = 0.0
        self._writes = 0
        self._late = 0
        self._thread = threading.Thread(target=self._run, name="joint-writer", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def set(self, q_des: np.ndarray, kp: np.ndarray, kd: np.ndarray, dq_des: np.ndarray) -> None:
        with self._lock:
            self._cmd = (q_des, kp, kd, dq_des)

    @property
    def command(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        with self._lock:
            return self._cmd

    def stats(self, reset: bool = True) -> dict[str, float]:
        """Largest gap between two writes (s), writes and late cycles since the last call."""
        with self._lock:
            out = {"max_gap_s": self._max_gap, "writes": float(self._writes), "late": float(self._late)}
            if reset:
                self._max_gap, self._writes, self._late = 0.0, 0, 0
        return out

    def _run(self) -> None:
        if self.realtime and hasattr(os, "sched_setscheduler"):
            try:  # pid 0: the calling thread on Linux
                os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(80))
            except (PermissionError, OSError):
                log.info("SCHED_FIFO not permitted; the writer runs with normal priority")
        next_t = time.perf_counter()
        last = next_t
        while not self._stop.is_set():
            q, kp, kd, dq = self.command
            if not self.dry_run:
                self.iface.write(q, kp, kd, dq)
            now = time.perf_counter()
            with self._lock:
                self._max_gap = max(self._max_gap, now - last)
                self._writes += 1
            last = now
            next_t += self.period
            if now > next_t + self.period:  # more than one cycle behind: do not burst to catch up
                with self._lock:
                    self._late += 1
                next_t = now
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)


class LocomotionRunner:
    def __init__(
        self,
        config: RunnerConfig,
        iface: JointInterface,
        policy: Policy,
        commands: CommandSource | None = None,
        *,
        control_dt: float,
        num_joints: int,
        default_q: np.ndarray,
        kp: float,
        kd: float,
        wheel_kd: float,
        num_leg_joints: int = 12,
    ) -> None:
        self.config = c = config
        self.iface, self.policy, self.commands = iface, policy, commands
        self.control_dt, self.nl = control_dt, num_leg_joints
        self.default_q = np.asarray(default_q, dtype=np.float64)
        cal = JointCalibration.load(c.calibration, num_joints) if c.calibration else None
        self.jmap = JointMap(num_joints, cal)
        nw = num_joints - num_leg_joints
        self.kp = np.r_[np.full(num_leg_joints, kp), np.zeros(nw)]
        self.kd = np.r_[np.full(num_leg_joints, kd), np.full(nw, wheel_kd)]
        desc = load_description(c.variant)
        lim = np.array([desc.legs.limits[j] for _ in range(4) for j in LEG_JOINTS])
        self.q_low = lim[:, 0] - c.joint_limit_margin
        self.q_high = lim[:, 1] + c.joint_limit_margin
        self.deadman_s = c.deadman_s if c.deadman_s is not None else link_profile(c.link).deadman_s
        self.writer = JointWriter(iface, c.writer_hz, dry_run=c.dry_run, realtime=c.realtime)

        self.mode = Mode.PASSIVE
        self.requested = Mode(c.initial_mode)
        self.faults: list[str] = []
        self.deadman = False
        self._stand_from = self.default_q.copy()
        self._stand_t0 = 0.0
        self._stand_alpha = 0.0
        self._imu_stamp = -1
        self._imu_changed_t = time.monotonic()
        self._last_telemetry = 0.0
        self._last: dict[str, Any] = {}
        self._writer_gap = 0.0

    @classmethod
    def from_config(
        cls, config: RunnerConfig, iface: JointInterface | None = None, commands: CommandSource | None = None
    ) -> LocomotionRunner:
        from qb1.locomotion.policy import LocomotionPolicy
        from qb1.robots.quadruped.lowlevel import LowLevelInterface

        policy = LocomotionPolicy(config.policy)
        s = policy.spec
        desc = load_description(config.variant)
        if s.num_joints != desc.num_joints:
            raise ValueError(
                f"policy has {s.num_joints} joints, the {config.variant} variant {desc.num_joints}"
            )
        return cls(
            config,
            iface or LowLevelInterface(config.shm_dir),
            policy,
            commands,
            control_dt=s.control_dt,
            num_joints=s.num_joints,
            num_leg_joints=s.num_leg_joints,
            default_q=np.asarray(s.default_joint_pos),
            kp=s.kp,
            kd=s.kd,
            wheel_kd=s.wheel_kd,
        )

    # -- lifecycle

    def start(self) -> None:
        sys.setswitchinterval(self.config.gil_switch_interval_s)
        self.writer.start()

    def close(self) -> None:
        """Damp for ``exit_damping_s`` (so the robot does not drop), then stop writing."""
        try:
            if self.mode in (Mode.STAND, Mode.POLICY):
                self._enter(Mode.DAMPING, ["shutdown"])
                self._apply(self._damping_targets())
                time.sleep(self.config.exit_damping_s)
        finally:
            self.writer.stop()

    def __enter__(self) -> LocomotionRunner:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def run(self, duration_s: float | None = None, telemetry: Any | None = None) -> None:
        """Control loop at ``control_dt`` until ``duration_s`` (forever when None)."""
        end = math.inf if duration_s is None else time.monotonic() + duration_s
        next_t = time.monotonic()
        while (now := time.monotonic()) < end:
            info = self.step()
            if telemetry is not None and now - self._last_telemetry >= 1.0 / self.config.telemetry_hz:
                self._last_telemetry = now
                telemetry.send_telemetry(info)
            next_t += self.control_dt
            if next_t < now:  # overrun: skip ahead rather than run several steps back to back
                next_t = now
            time.sleep(max(0.0, next_t - time.monotonic()))

    # -- one control step

    def step(self) -> dict[str, Any]:
        t0 = time.monotonic()
        s = self.iface.read()
        q = self.jmap.q_from_motor(s.q)
        dq = self.jmap.dq_from_motor(s.dq)
        if s.imu_timestamp_ns != self._imu_stamp:
            self._imu_stamp, self._imu_changed_t = s.imu_timestamp_ns, t0
        self._writer_gap = self.writer.stats()["max_gap_s"]

        cmd, age = self.commands.latest() if self.commands is not None else (None, math.inf)
        if cmd is not None and cmd.mode is not None:
            self.requested = Mode(cmd.mode)
        self.deadman = self.commands is not None and age > self.deadman_s

        if self.mode in (Mode.STAND, Mode.POLICY):
            faults = self.check_faults(s, q, t0)
            if faults:
                self._enter(Mode.DAMPING, faults)
        self._transition(q, t0)

        if self.mode == Mode.PASSIVE:
            targets = self._passive_targets()
        elif self.mode == Mode.DAMPING:
            targets = self._damping_targets()
        elif self.mode == Mode.STAND:
            targets = self._stand_targets(t0)
        else:
            twist = np.zeros(3) if self.deadman or cmd is None else self._clip(cmd)
            policy_targets = self._policy_targets(s, q, dq, twist)
            if policy_targets is None:
                self._enter(Mode.DAMPING, ["policy output not finite"])
                targets = self._damping_targets()
            else:
                targets = policy_targets
        self._apply(targets)
        q_des = targets[0]
        self._last = {
            "mode": self.mode.value,
            "requested": self.requested.value,
            "faults": list(self.faults),
            "deadman": self.deadman,
            "command_age_s": None if math.isinf(age) else round(age, 4),
            "tilt_deg": round(math.degrees(tilt(s.imu_quat_wxyz)), 2),
            "writer_max_gap_ms": round(1e3 * self._writer_gap, 3),
            "loop_ms": round(1e3 * (time.monotonic() - t0), 3),
            "q": np.round(q, 4).tolist(),
            "q_target": np.round(q_des, 4).tolist(),
            "dry_run": self.config.dry_run,
        }
        return self._last

    def check_faults(self, s: LowLevelState, q: np.ndarray, now: float) -> list[str]:
        c = self.config
        faults = []
        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(s.imu_quat_wxyz)):
            faults.append("non-finite state")
            return faults
        angle = math.degrees(tilt(s.imu_quat_wxyz))
        if angle > c.max_tilt_deg:
            faults.append(f"tilt {angle:.0f} deg > {c.max_tilt_deg:.0f}")
        legs = q[: self.nl]
        bad = np.flatnonzero((legs < self.q_low) | (legs > self.q_high))
        if bad.size:
            faults.append(f"joint limit: joints {bad.tolist()}")
        if now - self._imu_changed_t > c.imu_timeout_s:
            faults.append(f"IMU not updated for {1e3 * (now - self._imu_changed_t):.0f} ms")
        if not c.dry_run and self._writer_gap > c.max_writer_gap_s:
            faults.append(f"writer gap {1e3 * self._writer_gap:.1f} ms")
        return faults

    # -- state machine

    def _enter(self, mode: Mode, faults: list[str] | None = None) -> None:
        if mode == self.mode:
            return
        level = logging.WARNING if mode == Mode.DAMPING else logging.INFO
        log.log(level, "mode %s -> %s %s", self.mode.value, mode.value, faults or "")
        if mode == Mode.DAMPING:
            self.faults = faults or ["operator request"]
        elif mode == Mode.PASSIVE:
            self.faults = []
        elif mode == Mode.POLICY:
            self.policy.reset()
        self.mode = mode

    def _transition(self, q: np.ndarray, now: float) -> None:
        req, mode = self.requested, self.mode
        if req == Mode.DAMPING:
            self._enter(Mode.DAMPING)
        elif mode == Mode.DAMPING:  # latched until the operator asks for passive
            if req == Mode.PASSIVE:
                self._enter(Mode.PASSIVE)
        elif mode == Mode.PASSIVE and req in (Mode.STAND, Mode.POLICY):
            self._stand_from, self._stand_t0, self._stand_alpha = q.copy(), now, 0.0
            self._enter(Mode.STAND)
        elif mode == Mode.STAND and req == Mode.POLICY and self._stand_alpha >= 1.0:
            self._enter(Mode.POLICY)
        elif mode == Mode.POLICY and req == Mode.STAND:
            self._stand_from, self._stand_t0, self._stand_alpha = q.copy(), now, 0.0
            self._enter(Mode.STAND)
        elif mode in (Mode.STAND, Mode.POLICY) and req == Mode.PASSIVE:
            # dropping a standing robot: damp instead, then passive once requested again from damping
            self._enter(Mode.DAMPING, ["passive requested while standing"])

    # -- targets: (q_des, kp, kd, dq_des) in canonical order

    def _passive_targets(self) -> tuple[np.ndarray, ...]:
        z = np.zeros_like(self.default_q)
        return z, z, z, z

    def _damping_targets(self) -> tuple[np.ndarray, ...]:
        z = np.zeros_like(self.default_q)
        return z, z, np.full_like(self.default_q, self.config.damping_kd), z

    def _stand_targets(self, now: float) -> tuple[np.ndarray, ...]:
        a = min(1.0, (now - self._stand_t0) / max(self.config.stand_duration_s, 1e-6))
        self._stand_alpha = a
        a = 0.5 - 0.5 * math.cos(math.pi * a)  # smooth start and end
        q_des = (1 - a) * self._stand_from + a * self.default_q
        q_des[self.nl :] = 0.0  # wheels: velocity control only
        c = self.config
        kp = np.where(self.kp > 0, c.stand_kp, 0.0)
        kd = np.r_[np.full(self.nl, c.stand_kd), self.kd[self.nl :]]
        return q_des, kp, kd, np.zeros_like(q_des)

    def _policy_targets(
        self, s: LowLevelState, q: np.ndarray, dq: np.ndarray, twist: np.ndarray
    ) -> tuple[np.ndarray, ...] | None:
        obs = self.policy.observation(s.imu_quat_wxyz, s.imu_gyro, q, dq, twist)
        action = self.policy.act(obs)
        if not np.all(np.isfinite(action)):
            return None
        q_leg, wheel_vel = self.policy.targets(action)
        q_des = np.r_[q_leg, np.zeros(len(wheel_vel))]
        dq_des = np.r_[np.zeros(self.nl), wheel_vel]
        return q_des, self.kp, self.kd, dq_des

    def _apply(self, targets: tuple[np.ndarray, ...]) -> None:
        q_des, kp, kd, dq_des = targets
        j = self.jmap
        self.writer.set(
            j.q_to_motor(q_des), j.gains_to_motor(kp), j.gains_to_motor(kd), j.dq_to_motor(dq_des)
        )

    def _clip(self, cmd: OnboardCommand) -> np.ndarray:
        c = self.config
        return np.array(
            [
                np.clip(cmd.vx, -c.max_speed, c.max_speed),
                np.clip(cmd.vy, -c.max_speed, c.max_speed),
                np.clip(cmd.wz, -c.max_yaw_rate, c.max_yaw_rate),
            ]
        )

    @property
    def last_info(self) -> dict[str, Any]:
        return dict(self._last)


def run_onboard(
    config: RunnerConfig, iface: JointInterface | None = None, duration_s: float | None = None
) -> None:
    """Runner + command server: the ``qb1-deploy-locomotion`` entry point."""
    from qb1.robots.quadruped.onboard import OnboardServer

    with OnboardServer(config.server) as server:
        runner = LocomotionRunner.from_config(config, iface, server)
        with runner, contextlib.suppress(KeyboardInterrupt):
            runner.run(duration_s, telemetry=server)
