import mujoco
import numpy as np
import pytest

from qb1.description import build_mjcf, build_urdf, load_description

VARIANTS = ["point_foot", "wheel_leg"]


@pytest.mark.parametrize("variant", VARIANTS)
def test_mjcf_compiles_with_expected_actuators(variant):
    desc = load_description(variant)
    model = mujoco.MjModel.from_xml_string(build_mjcf(desc))
    assert model.nu == desc.num_joints
    for name in desc.joint_names:
        model.joint(name)


@pytest.mark.parametrize("variant", VARIANTS)
def test_urdf_and_mjcf_have_same_limb_mass(variant):
    # The MuJoCo URDF importer welds the root link to the world, so compare everything but the base.
    desc = load_description(variant)
    mjcf = mujoco.MjModel.from_xml_string(build_mjcf(desc, with_floor=False))
    urdf = mujoco.MjModel.from_xml_string(build_urdf(desc))
    limbs = mjcf.body_mass.sum() - mjcf.body("base").mass[0]
    assert np.isclose(limbs, urdf.body_mass.sum(), atol=1e-2)


@pytest.mark.parametrize("variant", VARIANTS)
def test_pd_stand_is_stable(variant):
    desc = load_description(variant)
    model = mujoco.MjModel.from_xml_string(build_mjcf(desc))
    data = mujoco.MjData(model)
    qadr = np.array([model.jnt_qposadr[model.joint(n).id] for n in desc.joint_names])
    vadr = np.array([model.jnt_dofadr[model.joint(n).id] for n in desc.joint_names])
    q0 = np.asarray(desc.default_pose())
    data.qpos[qadr] = q0
    for _ in range(1000):
        tau = 80.0 * (q0 - data.qpos[qadr]) - 2.0 * data.qvel[vadr]
        if desc.has_wheels:
            tau[12:] = -5.0 * data.qvel[vadr][12:]
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)
    upright = data.qpos[3] ** 2 - data.qpos[4] ** 2 - data.qpos[5] ** 2 + data.qpos[6] ** 2  # R[2,2]
    assert upright > 0.95
    assert data.qpos[2] > 0.6 * desc.standing_height()
