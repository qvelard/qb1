"""Joint layout between the policy (canonical vector) and the joint-level interface ((4 legs, 4 slots)).

Canonical order (``RobotDescription.joint_names``): the 12 leg joints leg by leg (abad, hip, knee) in
[FL, FR, RL, RR], then the 4 wheels in the same leg order (wheel-leg only). The joint-level interface uses
one row per leg (already in canonical leg order, see ``lowlevel.py``) and four slots (abad, hip, knee,
foot); the wheel motor sits in the foot slot, which is unused on the point-foot variant.

Signs and zero offsets between the model and the motors are hardware facts to measure with
``qb1-deploy-locomotion --dry_run`` (move each joint by hand, compare). Until then they default to identity:
``q_motor = sign * q_model + offset``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

NUM_LEGS = 4
LEG_SLOTS = 3


@dataclass
class JointCalibration:
    sign: np.ndarray  # (num_joints,), +1 or -1, canonical order
    offset: np.ndarray  # (num_joints,), rad

    @classmethod
    def identity(cls, num_joints: int) -> JointCalibration:
        return cls(np.ones(num_joints), np.zeros(num_joints))

    @classmethod
    def load(cls, path: str | Path, num_joints: int) -> JointCalibration:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        sign = np.asarray(raw.get("sign", [1.0] * num_joints), dtype=float)
        offset = np.asarray(raw.get("offset", [0.0] * num_joints), dtype=float)
        if sign.shape != (num_joints,) or offset.shape != (num_joints,):
            raise ValueError(f"{path}: sign and offset need {num_joints} values each")
        if not np.all(np.abs(sign) == 1.0):
            raise ValueError(f"{path}: sign values must be +1 or -1")
        return cls(sign, offset)


class JointMap:
    def __init__(self, num_joints: int, calibration: JointCalibration | None = None) -> None:
        if num_joints not in (12, 16):
            raise ValueError(f"expected 12 or 16 joints, got {num_joints}")
        self.num_joints = num_joints
        self.has_wheels = num_joints == 16
        self.cal = calibration or JointCalibration.identity(num_joints)
        # (leg, slot) of each canonical joint
        legs = [i // LEG_SLOTS for i in range(NUM_LEGS * LEG_SLOTS)]
        slots = [i % LEG_SLOTS for i in range(NUM_LEGS * LEG_SLOTS)]
        if self.has_wheels:
            legs += list(range(NUM_LEGS))
            slots += [LEG_SLOTS] * NUM_LEGS
        self._legs, self._slots = np.array(legs), np.array(slots)
        self.used = np.zeros((NUM_LEGS, LEG_SLOTS + 1), dtype=bool)
        self.used[self._legs, self._slots] = True

    def to_slots(self, values: np.ndarray, fill: float = 0.0) -> np.ndarray:
        """(num_joints,) canonical values -> (4, 4) slots; unused slots get ``fill``. No calibration."""
        out = np.full((NUM_LEGS, LEG_SLOTS + 1), fill, dtype=np.float32)
        out[self._legs, self._slots] = values
        return out

    def from_slots(self, slots: np.ndarray) -> np.ndarray:
        return np.asarray(slots, dtype=np.float64)[self._legs, self._slots]

    # positions and velocities with calibration
    def q_to_motor(self, q: np.ndarray) -> np.ndarray:
        return self.to_slots(self.cal.sign * q + self.cal.offset)

    def q_from_motor(self, slots: np.ndarray) -> np.ndarray:
        return self.cal.sign * (self.from_slots(slots) - self.cal.offset)

    def dq_to_motor(self, dq: np.ndarray) -> np.ndarray:
        return self.to_slots(self.cal.sign * dq)

    def dq_from_motor(self, slots: np.ndarray) -> np.ndarray:
        return self.cal.sign * self.from_slots(slots)

    def gains_to_motor(self, gains: np.ndarray) -> np.ndarray:
        return self.to_slots(gains)
