"""Joint-level interface through POSIX shared memory on the onboard computer.

The motor-control process exposes three segments:

* ``/spline_shm``: per-joint commands (p_des, v_des, kp, kd, tau_ff) and joint states, 1 kHz.
* ``/imu_shm``: IMU sample (timestamp ns, acc, gyro, quaternion wxyz).
* ``/bms_shm``: battery state.

The controller zeroes the motor command when no fresh command arrives for about 10 cycles, so :meth:`write`
must run at the control rate. The high-level controller and this interface must not run at the same time.

Shared-memory leg order is [FR, FL, RR, RL]; this module converts to the canonical [FL, FR, RL, RR].
"""

from __future__ import annotations

import ctypes
import mmap
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SHM_DIR = Path("/dev/shm")
_SHM_TO_CANONICAL = np.array([1, 0, 3, 2])  # canonical leg i lives at shm index _SHM_TO_CANONICAL[i]
CONSUMER_CONTROL = 0
CONSUMER_MAX = 2
NUM_LEGS = 4


class JointCommand(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("p_des", ctypes.c_float),
        ("v_des", ctypes.c_float),
        ("kp", ctypes.c_float),
        ("kd", ctypes.c_float),
        ("t_ff", ctypes.c_float),
    ]


class LegCommand(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("abad", JointCommand),
        ("hip", JointCommand),
        ("knee", JointCommand),
        ("foot", JointCommand),
        ("flags", ctypes.c_int32),
    ]


class CommandBlock(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("legs", LegCommand * NUM_LEGS), ("consumer_flags", ctypes.c_uint32 * CONSUMER_MAX)]


class JointState(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("flags", ctypes.c_int32),
        ("p", ctypes.c_float),
        ("v", ctypes.c_float),
        ("t", ctypes.c_float),
    ]


class LegState(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("abad", JointState), ("hip", JointState), ("knee", JointState), ("foot", JointState)]


class StateBlock(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("legs", LegState * NUM_LEGS), ("consumer_flags", ctypes.c_uint32 * CONSUMER_MAX)]


class SplineSegment(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("cmd", CommandBlock), ("state", StateBlock)]


class ImuSegment(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("timestamp_ns", ctypes.c_uint64),
        ("acc", ctypes.c_float * 3),
        ("gyro", ctypes.c_float * 3),
        ("quat_wxyz", ctypes.c_float * 4),
    ]


_JOINTS = ("abad", "hip", "knee", "foot")
_SIZES = {"spline_shm": 10 * 1024, "imu_shm": 1024}


@dataclass
class LowLevelState:
    q: np.ndarray  # (4 legs, 4 joints), canonical leg order
    dq: np.ndarray
    tau: np.ndarray
    imu_quat_wxyz: np.ndarray
    imu_gyro: np.ndarray
    imu_acc: np.ndarray
    imu_timestamp_ns: int


def _map(name: str, shm_dir: Path) -> mmap.mmap:
    fd = os.open(shm_dir / name, os.O_RDWR)
    try:
        return mmap.mmap(fd, _SIZES[name])
    finally:
        os.close(fd)


class LowLevelInterface:
    def __init__(self, shm_dir: Path = SHM_DIR) -> None:
        self._spline_map = _map("spline_shm", shm_dir)
        self._imu_map = _map("imu_shm", shm_dir)
        self._spline = SplineSegment.from_buffer(self._spline_map)
        self._imu = ImuSegment.from_buffer(self._imu_map)

    def close(self) -> None:
        del self._spline, self._imu
        self._spline_map.close()
        self._imu_map.close()

    def read(self) -> LowLevelState:
        q, dq, tau = (np.zeros((NUM_LEGS, 4), dtype=np.float32) for _ in range(3))
        for leg, shm_leg in enumerate(_SHM_TO_CANONICAL):
            src = self._spline.state.legs[shm_leg]
            for j, name in enumerate(_JOINTS):
                js = getattr(src, name)
                q[leg, j], dq[leg, j], tau[leg, j] = js.p, js.v, js.t
        imu = self._imu
        return LowLevelState(
            q,
            dq,
            tau,
            np.array(imu.quat_wxyz[:]),
            np.array(imu.gyro[:]),
            np.array(imu.acc[:]),
            int(imu.timestamp_ns),
        )

    def write(
        self,
        q_des: np.ndarray,
        kp: np.ndarray,
        kd: np.ndarray,
        dq_des: np.ndarray | None = None,
        tau_ff: np.ndarray | None = None,
    ) -> None:
        """Write a joint command. All arrays have shape (4 legs, 4 joints) in canonical leg order."""
        dq_des = np.zeros_like(q_des) if dq_des is None else dq_des
        tau_ff = np.zeros_like(q_des) if tau_ff is None else tau_ff
        for leg, shm_leg in enumerate(_SHM_TO_CANONICAL):
            dst = self._spline.cmd.legs[shm_leg]
            for j, name in enumerate(_JOINTS):
                jc = getattr(dst, name)
                jc.p_des, jc.v_des = float(q_des[leg, j]), float(dq_des[leg, j])
                jc.kp, jc.kd, jc.t_ff = float(kp[leg, j]), float(kd[leg, j]), float(tau_ff[leg, j])
            dst.flags = 1
        self._spline.cmd.consumer_flags[CONSUMER_CONTROL] = 1
