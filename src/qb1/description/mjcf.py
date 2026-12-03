"""Generate an MJCF model from a :class:`RobotDescription`.

Collision geometry uses primitives only (box, capsules, spheres, cylinders): it is fast, deterministic and
does not depend on vendor meshes. Only the ground collides with the robot; self-collisions are disabled.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

from qb1.description.model import LEGS, RobotDescription

_LEG_SIGNS = {"FL": (1, 1), "FR": (1, -1), "RL": (-1, 1), "RR": (-1, -1)}
_LINK_RADIUS = {"thigh": 0.022, "calf": 0.016}


def _fmt(*values: float) -> str:
    return " ".join(f"{v:.6g}" for v in values)


def _cylinder_inertia(mass: float, radius: float, length: float) -> tuple[float, float, float]:
    """Diagonal inertia of a solid cylinder aligned with z."""
    ixx = mass * (3 * radius**2 + length**2) / 12
    return ixx, ixx, mass * radius**2 / 2


def _box_inertia(mass: float, size: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z = size
    return mass * (y**2 + z**2) / 12, mass * (x**2 + z**2) / 12, mass * (x**2 + y**2) / 12


def _sub(parent: ET.Element, tag: str, **attrs: str) -> ET.Element:
    return ET.SubElement(parent, tag, {k.rstrip("_"): v for k, v in attrs.items()})


def _robot_geom(parent: ET.Element, **attrs: str) -> ET.Element:
    return _sub(parent, "geom", contype="0", conaffinity="1", **attrs)


def _add_leg(base: ET.Element, leg: str, desc: RobotDescription) -> None:
    p = desc.legs
    sx, sy = _LEG_SIGNS[leg]
    lim = p.limits

    abad = _sub(base, "body", name=f"{leg}_abad", pos=_fmt(sx * p.hip_offset[0], sy * p.hip_offset[1], 0))
    _sub(abad, "inertial", pos="0 0 0", mass=_fmt(p.abad_mass), diaginertia=_fmt(4e-4, 6e-4, 4e-4))
    _sub(abad, "joint", name=f"{leg}_abad_joint", axis="1 0 0", range=_fmt(*lim["abad"]))
    _robot_geom(abad, type="cylinder", size=_fmt(0.035, 0.025), euler="0 1.5708 0", rgba="0.3 0.3 0.3 1")

    thigh = _sub(abad, "body", name=f"{leg}_thigh", pos=_fmt(0, sy * p.thigh_offset_y, 0))
    r = _LINK_RADIUS["thigh"]
    _sub(
        thigh,
        "inertial",
        pos=_fmt(0, 0, -p.thigh_length / 2),
        mass=_fmt(p.thigh_mass),
        diaginertia=_fmt(*_cylinder_inertia(p.thigh_mass, r, p.thigh_length)),
    )
    _sub(thigh, "joint", name=f"{leg}_hip_joint", axis="0 1 0", range=_fmt(*lim["hip"]))
    _robot_geom(thigh, type="capsule", fromto=_fmt(0, 0, 0, 0, 0, -p.thigh_length), size=_fmt(r))

    calf = _sub(thigh, "body", name=f"{leg}_calf", pos=_fmt(0, 0, -p.thigh_length))
    r = _LINK_RADIUS["calf"]
    calf_mass = p.calf_mass + p.foot_mass
    _sub(
        calf,
        "inertial",
        pos=_fmt(0, 0, -p.calf_length / 2),
        mass=_fmt(calf_mass),
        diaginertia=_fmt(*_cylinder_inertia(calf_mass, r, p.calf_length)),
    )
    _sub(calf, "joint", name=f"{leg}_knee_joint", axis="0 1 0", range=_fmt(*lim["knee"]))
    _robot_geom(calf, type="capsule", fromto=_fmt(0, 0, 0, 0, 0, -p.calf_length), size=_fmt(r))

    if desc.wheel is None:
        foot_pos = _fmt(0, 0, -p.calf_length)
        _robot_geom(
            calf,
            name=f"{leg}_foot_geom",
            type="sphere",
            pos=foot_pos,
            size=_fmt(p.foot_radius),
            friction="1.0 0.02 0.01",
        )
        _sub(calf, "site", name=f"{leg}_foot_site", pos=foot_pos, size="0.01")
    else:
        w = desc.wheel
        wheel = _sub(calf, "body", name=f"{leg}_wheel", pos=_fmt(0, sy * w.lateral_offset, -p.calf_length))
        iyy = w.mass * w.radius**2 / 2
        ixx = w.mass * (3 * w.radius**2 + w.width**2) / 12
        _sub(wheel, "inertial", pos="0 0 0", mass=_fmt(w.mass), diaginertia=_fmt(ixx, iyy, ixx))
        _sub(wheel, "joint", name=f"{leg}_wheel_joint", axis="0 1 0", limited="false")
        _robot_geom(
            wheel,
            name=f"{leg}_wheel_geom",
            type="cylinder",
            size=_fmt(w.radius, w.width / 2),
            euler="1.5708 0 0",
            friction="1.0 0.02 0.01",
            rgba="0.15 0.15 0.15 1",
        )
        _sub(wheel, "site", name=f"{leg}_foot_site", size="0.01")


def _camera_xyaxes(pitch_deg: float) -> str:
    p = math.radians(pitch_deg)
    # MuJoCo cameras look along their local -z. x = right, y = up; pitch > 0 tilts the view down.
    return _fmt(0, -1, 0, math.sin(p), 0, math.cos(p))


def build_mjcf(desc: RobotDescription, *, with_floor: bool = True, timestep: float = 0.005) -> str:
    """Return the MJCF XML string for the robot, optionally inside a flat scene."""
    root = ET.Element("mujoco", model=f"qb1_{desc.name}")
    _sub(root, "compiler", angle="radian", autolimits="true")
    _sub(root, "option", timestep=_fmt(timestep), integrator="implicitfast")

    default = _sub(root, "default")
    _sub(
        default,
        "joint",
        armature=_fmt(desc.legs.armature),
        damping=_fmt(desc.legs.damping),
        frictionloss=_fmt(desc.legs.frictionloss),
    )
    _sub(default, "geom", rgba="0.7 0.7 0.72 1")

    if with_floor:
        asset = _sub(root, "asset")
        _sub(
            asset,
            "texture",
            name="grid",
            type="2d",
            builtin="checker",
            width="512",
            height="512",
            rgb1="0.2 0.3 0.4",
            rgb2="0.1 0.2 0.3",
        )
        _sub(asset, "material", name="grid", texture="grid", texrepeat="8 8", reflectance="0.1")

    world = _sub(root, "worldbody")
    if with_floor:
        _sub(world, "light", pos="0 0 4", dir="0 0 -1", directional="true")
        _sub(
            world,
            "geom",
            name="floor",
            type="plane",
            size="0 0 0.05",
            material="grid",
            contype="1",
            conaffinity="1",
            friction="1.0 0.02 0.01",
        )

    b = desc.base
    base = _sub(world, "body", name="base", pos=_fmt(0, 0, desc.standing_height() + 0.02))
    _sub(base, "freejoint", name="root")
    _sub(
        base, "inertial", pos=_fmt(*b.com), mass=_fmt(b.mass), diaginertia=_fmt(*_box_inertia(b.mass, b.size))
    )
    _robot_geom(
        base, name="base_geom", type="box", size=_fmt(*(s / 2 for s in b.size)), rgba="0.85 0.85 0.88 1"
    )
    _sub(base, "site", name="imu", pos="0 0 0", size="0.01")
    cam = desc.camera
    _sub(
        base,
        "camera",
        name="front",
        pos=_fmt(*cam.pos),
        xyaxes=_camera_xyaxes(cam.pitch_deg),
        fovy=_fmt(cam.fovy_deg),
    )
    for leg in LEGS:
        _add_leg(base, leg, desc)

    actuator = _sub(root, "actuator")
    for name in desc.joint_names:
        is_wheel = name.endswith("wheel_joint")
        effort = desc.wheel.effort_limit if (is_wheel and desc.wheel) else desc.legs.effort_limit
        _sub(actuator, "motor", name=name.replace("_joint", ""), joint=name, ctrlrange=_fmt(-effort, effort))

    sensor = _sub(root, "sensor")
    _sub(sensor, "framequat", name="imu_quat", objtype="site", objname="imu")
    _sub(sensor, "gyro", name="imu_gyro", site="imu")
    _sub(sensor, "accelerometer", name="imu_acc", site="imu")
    _sub(sensor, "velocimeter", name="base_linvel", site="imu")

    ET.indent(root)
    return ET.tostring(root, encoding="unicode")
