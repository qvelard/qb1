"""Articulation configs built from the generated URDF and the shared locomotion spec."""

from __future__ import annotations

import tempfile
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.assets import ArticulationCfg

from qb1.description import build_urdf, load_description
from qb1.locomotion.spec import LocomotionSpec

_URDF_DIR = Path(tempfile.gettempdir()) / "qb1_urdf"


def articulation_cfg(variant: str) -> tuple[ArticulationCfg, LocomotionSpec]:
    desc = load_description(variant)
    spec = LocomotionSpec.from_description(desc)
    _URDF_DIR.mkdir(parents=True, exist_ok=True)
    urdf_path = _URDF_DIR / f"{desc.name}.urdf"
    urdf_path.write_text(build_urdf(desc))

    legs = IdealPDActuatorCfg(
        joint_names_expr=[".*_abad_joint", ".*_hip_joint", ".*_knee_joint"],
        actuator_effort_limit=desc.legs.effort_limit,
        actuator_velocity_limit=desc.legs.velocity_limit,
        stiffness=spec.kp,
        damping=spec.kd,
        armature=desc.legs.armature,
        friction=desc.legs.frictionloss,
    )
    actuators = {"legs": legs}
    if desc.wheel is not None:
        actuators["wheels"] = IdealPDActuatorCfg(
            joint_names_expr=[".*_wheel_joint"],
            actuator_effort_limit=desc.wheel.effort_limit,
            actuator_velocity_limit=desc.wheel.velocity_limit,
            stiffness=0.0,
            damping=spec.wheel_kd,
        )

    cfg = ArticulationCfg(
        spawn=sim_utils.UrdfFileCfg(
            asset_path=str(urdf_path),
            fix_base=False,
            merge_fixed_joints=False,
            activate_contact_sensors=True,
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, desc.standing_height() + 0.03),
            joint_pos=dict(zip(spec.joint_names, spec.default_joint_pos, strict=True)),
        ),
        soft_joint_pos_limit_factor=0.9,
        actuators=actuators,
    )
    return cfg, spec
