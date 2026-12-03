"""Run an exported locomotion policy (ONNX + spec) in simulation or on hardware."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from qb1.locomotion.spec import LocomotionSpec
from qb1.utils.rotations import projected_gravity


class LocomotionPolicy:
    """Builds the policy observation from raw state and returns joint set-points.

    The caller runs the policy at ``spec.control_dt`` and applies the returned targets with joint PD gains
    ``spec.kp``/``spec.kd`` (wheels: velocity targets with ``spec.wheel_kd``).
    """

    def __init__(self, onnx_path: str | Path, spec: LocomotionSpec | None = None) -> None:
        import onnxruntime as ort

        from qb1.hub import is_repo_id

        if is_repo_id(onnx_path):  # Hugging Face repo id: download policy.onnx + policy.json
            from qb1.hub.models import resolve_locomotion_policy

            onnx_path = resolve_locomotion_policy(onnx_path)
        onnx_path = Path(onnx_path)
        self.spec = spec or LocomotionSpec.load(onnx_path.with_suffix(".json"))
        options = ort.SessionOptions()
        # A small MLP: one thread is as fast and leaves the other cores to the 1 kHz joint writer.
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.default_q = np.asarray(self.spec.default_joint_pos, dtype=np.float32)
        self.last_action = np.zeros(self.spec.num_joints, dtype=np.float32)

    def reset(self) -> None:
        self.last_action[:] = 0.0

    def observation(
        self,
        quat_wxyz: np.ndarray,
        ang_vel_body: np.ndarray,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        command: np.ndarray,
    ) -> np.ndarray:
        s = self.spec
        nl = s.num_leg_joints
        gravity = projected_gravity(quat_wxyz)
        return np.concatenate(
            [
                np.asarray(ang_vel_body) * s.ang_vel_scale,
                gravity,
                np.asarray(command) * np.asarray(s.command_scale),
                np.asarray(joint_pos)[:nl] - self.default_q[:nl],
                np.asarray(joint_vel) * s.joint_vel_scale,
                self.last_action,
            ]
        ).astype(np.float32)

    def act(self, obs: np.ndarray) -> np.ndarray:
        """Return raw actions and remember them for the next observation."""
        action = self.session.run(None, {self.input_name: obs[None, :]})[0][0]
        action = np.clip(action, -self.spec.clip_actions, self.spec.clip_actions).astype(np.float32)
        self.last_action = action
        return action

    def targets(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map an action to (leg joint position targets, wheel velocity targets)."""
        s = self.spec
        nl = s.num_leg_joints
        q_target = self.default_q[:nl] + s.action_scale * action[:nl]
        wheel_vel = s.wheel_action_scale * action[nl:]
        return q_target, wheel_vel
