"""Generate a URDF from a :class:`RobotDescription` (used by the Isaac Lab URDF importer and ROS 2)."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from qb1.description.mjcf import _LEG_SIGNS, _LINK_RADIUS, _box_inertia, _cylinder_inertia, _fmt
from qb1.description.model import LEGS, RobotDescription


def _link(
    robot: ET.Element,
    name: str,
    mass: float,
    com: tuple[float, float, float],
    inertia: tuple[float, float, float],
) -> ET.Element:
    link = ET.SubElement(robot, "link", name=name)
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz=_fmt(*com), rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=_fmt(mass))
    ixx, iyy, izz = inertia
    ET.SubElement(inertial, "inertia", ixx=_fmt(ixx), ixy="0", ixz="0", iyy=_fmt(iyy), iyz="0", izz=_fmt(izz))
    return link


def _shape(
    link: ET.Element,
    geometry: ET.Element,
    xyz: tuple[float, float, float] = (0, 0, 0),
    rpy: tuple[float, float, float] = (0, 0, 0),
) -> None:
    for tag in ("visual", "collision"):
        el = ET.SubElement(link, tag)
        ET.SubElement(el, "origin", xyz=_fmt(*xyz), rpy=_fmt(*rpy))
        el.append(geometry)


def _geom(kind: str, **attrs: str) -> ET.Element:
    g = ET.Element("geometry")
    ET.SubElement(g, kind, attrs)
    return g


def _joint(
    robot: ET.Element,
    name: str,
    kind: str,
    parent: str,
    child: str,
    xyz: tuple[float, float, float],
    axis: tuple[float, float, float] | None = None,
    limit: tuple[float, float] | None = None,
    effort: float = 0.0,
    velocity: float = 0.0,
) -> None:
    j = ET.SubElement(robot, "joint", name=name, type=kind)
    ET.SubElement(j, "origin", xyz=_fmt(*xyz), rpy="0 0 0")
    ET.SubElement(j, "parent", link=parent)
    ET.SubElement(j, "child", link=child)
    if axis is not None:
        ET.SubElement(j, "axis", xyz=_fmt(*axis))
    if kind in ("revolute", "continuous"):
        attrs = {"effort": _fmt(effort), "velocity": _fmt(velocity)}
        if limit is not None:
            attrs |= {"lower": _fmt(limit[0]), "upper": _fmt(limit[1])}
        ET.SubElement(j, "limit", attrs)


def build_urdf(desc: RobotDescription) -> str:
    p = desc.legs
    robot = ET.Element("robot", name=f"qb1_{desc.name}")
    b = desc.base
    base = _link(robot, "base", b.mass, b.com, _box_inertia(b.mass, b.size))
    _shape(base, _geom("box", size=_fmt(*b.size)))

    for leg in LEGS:
        sx, sy = _LEG_SIGNS[leg]
        abad = _link(robot, f"{leg}_abad", p.abad_mass, (0, 0, 0), (4e-4, 6e-4, 4e-4))
        _shape(abad, _geom("cylinder", radius="0.035", length="0.05"), rpy=(0, 1.5708, 0))
        _joint(
            robot,
            f"{leg}_abad_joint",
            "revolute",
            "base",
            f"{leg}_abad",
            (sx * p.hip_offset[0], sy * p.hip_offset[1], 0),
            (1, 0, 0),
            p.limits["abad"],
            p.effort_limit,
            p.velocity_limit,
        )

        r = _LINK_RADIUS["thigh"]
        thigh = _link(
            robot,
            f"{leg}_thigh",
            p.thigh_mass,
            (0, 0, -p.thigh_length / 2),
            _cylinder_inertia(p.thigh_mass, r, p.thigh_length),
        )
        _shape(
            thigh, _geom("cylinder", radius=_fmt(r), length=_fmt(p.thigh_length)), (0, 0, -p.thigh_length / 2)
        )
        _joint(
            robot,
            f"{leg}_hip_joint",
            "revolute",
            f"{leg}_abad",
            f"{leg}_thigh",
            (0, sy * p.thigh_offset_y, 0),
            (0, 1, 0),
            p.limits["hip"],
            p.effort_limit,
            p.velocity_limit,
        )

        r = _LINK_RADIUS["calf"]
        calf_mass = p.calf_mass + p.foot_mass
        calf = _link(
            robot,
            f"{leg}_calf",
            calf_mass,
            (0, 0, -p.calf_length / 2),
            _cylinder_inertia(calf_mass, r, p.calf_length),
        )
        _shape(
            calf, _geom("cylinder", radius=_fmt(r), length=_fmt(p.calf_length)), (0, 0, -p.calf_length / 2)
        )
        _joint(
            robot,
            f"{leg}_knee_joint",
            "revolute",
            f"{leg}_thigh",
            f"{leg}_calf",
            (0, 0, -p.thigh_length),
            (0, 1, 0),
            p.limits["knee"],
            p.effort_limit,
            p.velocity_limit,
        )

        if desc.wheel is None:
            foot = _link(robot, f"{leg}_foot", 1e-3, (0, 0, 0), (1e-7, 1e-7, 1e-7))
            _shape(foot, _geom("sphere", radius=_fmt(p.foot_radius)))
            _joint(robot, f"{leg}_foot_fixed", "fixed", f"{leg}_calf", f"{leg}_foot", (0, 0, -p.calf_length))
        else:
            w = desc.wheel
            iyy = w.mass * w.radius**2 / 2
            ixx = w.mass * (3 * w.radius**2 + w.width**2) / 12
            wheel = _link(robot, f"{leg}_wheel", w.mass, (0, 0, 0), (ixx, iyy, ixx))
            _shape(wheel, _geom("cylinder", radius=_fmt(w.radius), length=_fmt(w.width)), rpy=(1.5708, 0, 0))
            _joint(
                robot,
                f"{leg}_wheel_joint",
                "continuous",
                f"{leg}_calf",
                f"{leg}_wheel",
                (0, sy * w.lateral_offset, -p.calf_length),
                (0, 1, 0),
                None,
                w.effort_limit,
                w.velocity_limit,
            )

    ET.indent(robot)
    return '<?xml version="1.0"?>\n' + ET.tostring(robot, encoding="unicode")
