"""Shared-memory robot simulator: the onboard code, unchanged, against MuJoCo on a PC.

Creates ``spline_shm`` and ``imu_shm`` in a directory with the same layout as the motor-control process
(:mod:`qb1.robots.quadruped.lowlevel`), and steps MuJoCo at 1 kHz in a separate process:

1. read the joint command (p_des, v_des, kp, kd, t_ff) from shared memory;
2. apply ``tau = kp (p_des - q) + kd (v_des - dq) + t_ff``, clipped to the motor limits;
3. step, then publish joint states and the IMU sample (quaternion, gyro, accelerometer from MuJoCo sensors).

Like the motor process, it drops the command (zero torque) when the writer has not refreshed it for
``watchdog_cycles`` cycles. ``LowLevelInterface(shm_dir=sim.shm_dir)`` then runs the same code as on the
robot. Faults can be injected for tests: ``freeze_imu``, ``push`` (lateral impulse on the base), ``unfreeze``.
"""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from qb1.robots.quadruped.lowlevel import _SHM_TO_CANONICAL, _SIZES, CONSUMER_CONTROL

_JOINT_SLOTS = ("abad", "hip", "knee", "foot")
# ground-truth slots shared with the parent process
GT_TIME, GT_HEIGHT, GT_X, GT_Y, GT_TILT, GT_STEPS, GT_DROPPED = range(7)


@dataclass
class ShmSimConfig:
    variant: str = "point_foot"
    timestep: float = 0.001
    realtime: bool = True
    watchdog_cycles: int = 10
    start: str = "lying"  # lying: base on the ground, legs folded | standing: default pose


def _create_segments(shm_dir: Path) -> None:
    for name, size in _SIZES.items():
        with open(shm_dir / name, "wb") as f:
            f.write(b"\0" * size)


def _sim_main(cfg: ShmSimConfig, shm_dir: str, ready, stop, inbox, gt) -> None:
    import mmap

    import mujoco
    import numpy as np

    from qb1.description import load_description
    from qb1.robots.quadruped.lowlevel import ImuSegment, SplineSegment
    from qb1.sim.mujoco_robot import build_model, joint_index
    from qb1.utils.rotations import tilt

    desc = load_description(cfg.variant)
    model = build_model(desc, timestep=cfg.timestep)
    data = mujoco.MjData(model)
    idx = joint_index(model, desc)
    q0 = np.asarray(desc.default_pose())
    if cfg.start == "lying":
        q0[: 3 * 4] = np.tile([0.0, 1.1, -2.6], 4)
    data.qpos[idx.qpos] = q0
    if cfg.start == "lying":
        data.qpos[2] = 0.15
    # settle with zero torque before publishing anything
    for _ in range(int(1.0 / cfg.timestep)):
        mujoco.mj_step(model, data)
    data.time = 0.0

    maps = {}
    for name in _SIZES:
        fd = os.open(Path(shm_dir) / name, os.O_RDWR)
        maps[name] = mmap.mmap(fd, _SIZES[name])
        os.close(fd)
    seg = SplineSegment.from_buffer(maps["spline_shm"])
    imu = ImuSegment.from_buffer(maps["imu_shm"])

    nl = 12
    n = desc.num_joints
    # canonical joint i -> (shm leg, slot name)
    where = [(int(_SHM_TO_CANONICAL[i // 3]), _JOINT_SLOTS[i % 3]) for i in range(nl)]
    where += [(int(_SHM_TO_CANONICAL[i]), "foot") for i in range(n - nl)]
    lim = model.actuator_ctrlrange[idx.ctrl]
    base_id = model.body("base").id
    s_quat, s_gyro, s_acc = (model.sensor(k).adr[0] for k in ("imu_quat", "imu_gyro", "imu_acc"))

    p_des, v_des, kp, kd, t_ff = (np.zeros(n) for _ in range(5))
    missed = cfg.watchdog_cycles + 1
    freeze_imu = False
    push_steps = 0
    steps = dropped = 0
    t_wall0 = time.perf_counter()
    ready.set()
    while not stop.is_set():
        while not inbox.empty():
            msg = inbox.get_nowait()
            if msg == "freeze_imu":
                freeze_imu = True
            elif msg == "unfreeze":
                freeze_imu = False
            elif msg == "push":
                push_steps = 100  # 0.1 s
        if seg.cmd.consumer_flags[CONSUMER_CONTROL]:
            seg.cmd.consumer_flags[CONSUMER_CONTROL] = 0
            missed = 0
            for i, (leg, slot) in enumerate(where):
                jc = getattr(seg.cmd.legs[leg], slot)
                p_des[i], v_des[i], kp[i], kd[i], t_ff[i] = jc.p_des, jc.v_des, jc.kp, jc.kd, jc.t_ff
        else:
            missed += 1
        q, dq = data.qpos[idx.qpos], data.qvel[idx.qvel]
        if missed > cfg.watchdog_cycles:
            tau = np.zeros(n)
            dropped += 1
        else:
            tau = np.clip(kp * (p_des - q) + kd * (v_des - dq) + t_ff, lim[:, 0], lim[:, 1])
        data.ctrl[idx.ctrl] = tau
        data.xfrc_applied[base_id, :3] = (0.0, 120.0, 0.0) if push_steps > 0 else (0.0, 0.0, 0.0)
        push_steps = max(0, push_steps - 1)
        mujoco.mj_step(model, data)
        steps += 1

        q, dq = data.qpos[idx.qpos], data.qvel[idx.qvel]
        for i, (leg, slot) in enumerate(where):
            js = getattr(seg.state.legs[leg], slot)
            js.p, js.v, js.t = float(q[i]), float(dq[i]), float(tau[i])
        if not freeze_imu:
            sd = data.sensordata
            imu.quat_wxyz[:] = [float(v) for v in sd[s_quat : s_quat + 4]]
            imu.gyro[:] = [float(v) for v in sd[s_gyro : s_gyro + 3]]
            imu.acc[:] = [float(v) for v in sd[s_acc : s_acc + 3]]
            imu.timestamp_ns = round(data.time * 1e9)
        gt[GT_TIME], gt[GT_HEIGHT] = data.time, data.qpos[2]
        gt[GT_X], gt[GT_Y] = data.qpos[0], data.qpos[1]
        gt[GT_TILT] = tilt(data.qpos[3:7])
        gt[GT_STEPS], gt[GT_DROPPED] = steps, dropped
        if cfg.realtime:
            delay = t_wall0 + data.time - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
    del seg, imu
    for m in maps.values():
        with contextlib.suppress(BufferError):  # the process exits right after
            m.close()


class ShmSim:
    """Runs the simulator in a child process; use as a context manager."""

    def __init__(self, config: ShmSimConfig | None = None, shm_dir: Path | None = None) -> None:
        self.config = config or ShmSimConfig()
        self._tmp = None if shm_dir else tempfile.TemporaryDirectory(prefix="qb1_shm_")
        self.shm_dir = Path(shm_dir or self._tmp.name)  # type: ignore[union-attr]
        ctx = mp.get_context("spawn")
        self._ready, self._stop = ctx.Event(), ctx.Event()
        self._inbox = ctx.Queue()
        self._gt = ctx.Array("d", 7, lock=False)
        self._proc = ctx.Process(
            target=_sim_main,
            args=(self.config, str(self.shm_dir), self._ready, self._stop, self._inbox, self._gt),
            daemon=True,
        )

    def start(self, timeout: float = 60.0) -> ShmSim:
        _create_segments(self.shm_dir)
        self._proc.start()
        if not self._ready.wait(timeout):
            self.close()
            raise RuntimeError("shared-memory simulator did not start")
        return self

    def inject(self, fault: str) -> None:
        if fault not in ("freeze_imu", "unfreeze", "push"):
            raise ValueError(f"unknown fault {fault!r}")
        self._inbox.put(fault)

    @property
    def ground_truth(self) -> dict[str, float]:
        g = self._gt
        return {
            "time": g[GT_TIME],
            "height": g[GT_HEIGHT],
            "x": g[GT_X],
            "y": g[GT_Y],
            "tilt": g[GT_TILT],
            "steps": g[GT_STEPS],
            "dropped": g[GT_DROPPED],
        }

    def close(self) -> None:
        self._stop.set()
        if self._proc.is_alive():
            self._proc.join(timeout=5.0)
        if self._proc.is_alive():
            self._proc.kill()
        if self._tmp is not None:
            self._tmp.cleanup()

    def __enter__(self) -> ShmSim:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()
