"""Velocity-tracking tasks derived from the Isaac Lab locomotion template.

Differences from the template, all chosen to match :class:`qb1.locomotion.spec.LocomotionSpec` and the MuJoCo
task in ``qb1.locomotion.mujoco_env``:

* joints are addressed in the canonical order (``preserve_order=True``) for actions and observations;
* the actor does not observe base linear velocity; the critic gets it with base height (``privileged`` group);
* commands are yaw-rate commands (no heading controller), lateral range +-0.5 m/s;
* wheel joints (wheel-leg variant) take velocity actions and are excluded from joint-position observations.
"""

from __future__ import annotations

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

from qb1_isaaclab.assets import articulation_cfg


@configclass
class PrivilegedCfg(ObsGroup):
    base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
    base_height = ObsTerm(func=mdp.base_pos_z)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


def _configure(cfg: LocomotionVelocityRoughEnvCfg, variant: str) -> None:
    robot, spec = articulation_cfg(variant)
    cfg.scene.robot = replace(robot, prim_path="{ENV_REGEX_NS}/Robot")
    leg_joints = spec.joint_names[: spec.num_leg_joints]
    wheel_joints = spec.joint_names[spec.num_leg_joints :]

    # actions
    cfg.actions.joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=leg_joints,
        scale=spec.action_scale,
        use_default_offset=True,
        preserve_order=True,
    )
    if wheel_joints:
        cfg.actions.wheel_vel = mdp.JointVelocityActionCfg(
            asset_name="robot",
            joint_names=wheel_joints,
            scale=spec.wheel_action_scale,
            use_default_offset=False,
            preserve_order=True,
        )

    # observations
    policy = cfg.observations.policy
    policy.base_lin_vel = None
    policy.joint_pos.params = {
        "asset_cfg": SceneEntityCfg("robot", joint_names=leg_joints, preserve_order=True)
    }
    policy.joint_vel.params = {
        "asset_cfg": SceneEntityCfg("robot", joint_names=spec.joint_names, preserve_order=True)
    }
    policy.joint_vel.noise = Unoise(n_min=-1.5, n_max=1.5)
    cfg.observations.privileged = PrivilegedCfg()

    # commands
    cmd = cfg.commands.base_velocity
    cmd.heading_command = False
    cmd.rel_heading_envs = 0.0
    cmd.ranges.lin_vel_x = (-1.0, 1.0)
    cmd.ranges.lin_vel_y = (-0.5, 0.5)
    cmd.ranges.ang_vel_z = (-1.0, 1.0)

    # bodies
    foot_bodies = ".*_wheel" if wheel_joints else ".*_foot"
    cfg.rewards.feet_air_time.params["sensor_cfg"].body_names = foot_bodies
    cfg.rewards.undesired_contacts.params["sensor_cfg"].body_names = ".*_thigh"
    cfg.terminations.base_contact.params["sensor_cfg"].body_names = "base"
    for term in (cfg.events.add_base_mass, cfg.events.base_external_force_torque, cfg.events.base_com):
        term.params["asset_cfg"].body_names = "base"
    cfg.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/base"

    # rewards, as in the MuJoCo task
    cfg.rewards.track_lin_vel_xy_exp.weight = 1.5
    cfg.rewards.track_ang_vel_z_exp.weight = 0.75
    cfg.rewards.dof_torques_l2.weight = -2.0e-4
    cfg.rewards.dof_acc_l2.weight = -2.5e-7
    if wheel_joints:
        cfg.rewards.feet_air_time = None


def _flatten(cfg: LocomotionVelocityRoughEnvCfg) -> None:
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.scene.height_scanner = None
    cfg.observations.policy.height_scan = None
    cfg.curriculum.terrain_levels = None
    cfg.rewards.flat_orientation_l2.weight = -2.5
    if cfg.rewards.feet_air_time is not None:
        cfg.rewards.feet_air_time.weight = 0.25


@configclass
class PointFootRoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure(self, "point_foot")
        terrain = self.scene.terrain.terrain_generator
        terrain.sub_terrains["boxes"].grid_height_range = (0.025, 0.1)
        terrain.sub_terrains["random_rough"].noise_range = (0.01, 0.06)
        terrain.sub_terrains["random_rough"].noise_step = 0.01


@configclass
class PointFootFlatEnvCfg(LocomotionVelocityRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure(self, "point_foot")
        _flatten(self)


@configclass
class WheelLegFlatEnvCfg(LocomotionVelocityRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _configure(self, "wheel_leg")
        _flatten(self)
