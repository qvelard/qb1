import numpy as np
import pytest
import torch

from qb1.locomotion.mujoco_env import LocomotionEnvConfig, MujocoLocomotionEnv
from qb1.locomotion.policy import LocomotionPolicy
from qb1.locomotion.spec import LocomotionSpec
from qb1.locomotion.train import PPOConfig, TrainLocomotionConfig, train


@pytest.mark.parametrize("variant", ["point_foot", "wheel_leg"])
def test_env_shapes_and_step(variant):
    env = MujocoLocomotionEnv(LocomotionEnvConfig(variant=variant, num_envs=4))
    obs = env.get_observations()
    assert obs["policy"].shape == (4, env.spec.num_obs)
    obs, rew, dones, extras = env.step(torch.zeros(4, env.num_actions))
    assert rew.shape == (4,) and dones.shape == (4,)
    assert torch.isfinite(obs["policy"]).all()
    assert "time_outs" in extras


def test_zero_action_keeps_robot_standing():
    cfg = LocomotionEnvConfig(num_envs=2, observation_noise=False, push_interval_s=(1e6, 1e6))
    env = MujocoLocomotionEnv(cfg)
    for _ in range(100):
        _, _, dones, _ = env.step(torch.zeros(2, env.num_actions))
        assert not dones.any()


def test_spec_roundtrip(tmp_path):
    spec = LocomotionSpec(joint_names=["a", "b"], default_joint_pos=[0.1, 0.2], num_leg_joints=2)
    spec.save(tmp_path / "s.json")
    assert LocomotionSpec.load(tmp_path / "s.json") == spec


@pytest.mark.slow
def test_train_export_and_onnx_matches_observation_layout(tmp_path):
    cfg = TrainLocomotionConfig(
        env=LocomotionEnvConfig(num_envs=4),
        ppo=PPOConfig(max_iterations=1, num_steps_per_env=4, hidden_dims=(32, 32)),
        output_dir=tmp_path,
    )
    run_dir = train(cfg)
    policy = LocomotionPolicy(run_dir / "policy.onnx")
    spec = policy.spec
    obs = policy.observation(
        np.array([1.0, 0, 0, 0]),
        np.zeros(3),
        np.asarray(spec.default_joint_pos),
        np.zeros(spec.num_joints),
        np.array([0.5, 0.0, 0.0]),
    )
    assert obs.shape == (spec.num_obs,)
    action = policy.act(obs)
    assert action.shape == (spec.num_joints,)
    # Gravity term of the policy input matches the simulator convention.
    np.testing.assert_allclose(obs[3:6], [0, 0, -1], atol=1e-6)
