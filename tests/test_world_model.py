import numpy as np
import pytest
import torch

from qb1.datasets.hdf5 import EpisodeReader, EpisodeWriter
from qb1.world_models.jepa import JEPA, WorldModelConfig, load_checkpoint
from qb1.world_models.modules import SIGReg
from qb1.world_models.planning import CEMConfig, GradientConfig, cem, gradient_descent


def tiny_config(**kw):
    base = dict(
        encoder="conv",
        image_size=32,
        embed_dim=32,
        projector_hidden_dim=64,
        history_size=3,
        frameskip=2,
        action_dim=3,
        predictor_depth=2,
        predictor_heads=2,
        predictor_dim_head=16,
        predictor_mlp_dim=64,
        sigreg_num_proj=64,
    )
    base.update(kw)
    return WorldModelConfig(**base)


def test_sigreg_separates_gaussian_from_collapsed():
    torch.manual_seed(0)
    reg = SIGReg(num_proj=256)
    gaussian = torch.randn(1, 512, 16)
    collapsed = torch.zeros(1, 512, 16) + 0.01 * torch.randn(1, 512, 16)
    assert reg(gaussian) < 0.1 * reg(collapsed)


def test_jepa_losses_and_rollout_shapes():
    cfg = tiny_config(state_dim=7, state_probe_weight=1.0, inverse_dynamics_weight=1.0)
    model = JEPA(cfg)
    b, t = 4, cfg.num_frames
    batch = {
        "pixels": torch.randn(b, t, 3, 32, 32),
        "action": torch.randn(b, t, cfg.model_action_dim),
        "state": torch.randn(b, t, 7),
    }
    losses = model.losses(batch)
    assert set(losses) == {"loss", "pred_loss", "sigreg_loss", "state_loss", "inverse_dynamics_loss"}
    losses["loss"].backward()

    model.eval()
    with torch.no_grad():
        ctx = model.encode(batch["pixels"][:, :1])
        plan = torch.randn(b, 5, cfg.model_action_dim)
        pred = model.rollout(ctx, plan[:, :0], plan)
        first = model.predict(ctx, model.action_encoder(plan[:, :1]))[:, -1]
    assert pred.shape == (b, 5, cfg.embed_dim)
    torch.testing.assert_close(pred[:, 0], first)


def test_vit_encoder_forward():
    pytest.importorskip("transformers")
    cfg = tiny_config(encoder="vit", image_size=28, embed_dim=192)
    model = JEPA(cfg).eval()
    with torch.no_grad():
        emb = model.encode(torch.randn(2, 1, 3, 28, 28))
    assert emb.shape == (2, 1, 192)


@pytest.mark.parametrize("solver", ["cem", "gradient"])
def test_solvers_minimise_quadratic(solver):
    target = torch.tensor([[[0.5, -1.0], [1.5, 0.0], [-0.5, 0.25]]])

    def cost(candidates):
        return (candidates - target[:, None]).pow(2).sum(dim=(-1, -2))

    kw = dict(batch=1, horizon=3, action_dim=2)
    if solver == "cem":
        result = cem(cost, config=CEMConfig(num_samples=200, num_iterations=20, topk=20), **kw)
    else:
        result = gradient_descent(
            cost, config=GradientConfig(num_samples=8, num_iterations=200, lr=0.05), **kw
        )
    torch.testing.assert_close(result.actions, target, atol=0.05, rtol=0)


def test_hdf5_roundtrip(tmp_path):
    path = tmp_path / "eps.h5"
    with EpisodeWriter(path, {"control_dt": 0.1}) as w:
        for n in (5, 7):
            w.write_episode(
                {"pixels": np.zeros((n, 8, 8, 3), np.uint8), "action": np.full((n, 3), n, np.float32)}
            )
    r = EpisodeReader(path)
    assert list(r.lengths) == [5, 7] and list(r.offsets) == [0, 5]
    assert r.episode(1)["action"][0, 0] == 7 and r.metadata["control_dt"] == 0.1


def test_record_train_plan_end_to_end(tmp_path):
    from qb1.datasets.navigation import ExplorationPolicy, record_episode
    from qb1.envs.mujoco_nav_env import MujocoNavEnv, MujocoNavEnvConfig
    from qb1.sim.scenes import SceneSpec
    from qb1.world_models.data import Normalizer, TrajectoryWindows
    from qb1.world_models.evaluation import run_goal_episode
    from qb1.world_models.planner import PlannerConfig, WorldModelPlanner
    from qb1.world_models.train import TrainWorldModelConfig, train

    env = MujocoNavEnv(
        MujocoNavEnvConfig(
            image_width=32, image_height=32, render_semantic=False, scene=SceneSpec(num_objects=3, seed=1)
        )
    )
    path = tmp_path / "nav.h5"
    with EpisodeWriter(path) as w:
        for ep in range(3):
            w.write_episode(record_episode(env, ExplorationPolicy(seed=ep), num_steps=30, control_dt=0.1))

    cfg = tiny_config()
    windows = TrajectoryWindows(path, num_frames=cfg.num_frames, frameskip=2, image_size=32)
    item = windows[0]
    assert item["pixels"].shape == (4, 3, 32, 32) and item["action"].shape == (4, 6)
    assert item["state"].shape == (4, 7)

    ckpt_path = train(
        TrainWorldModelConfig(
            dataset=path,
            output_dir=tmp_path / "wm",
            model=cfg,
            epochs=1,
            batch_size=8,
            num_workers=0,
            device="cpu",
        )
    )
    model, ckpt = load_checkpoint(ckpt_path)
    planner = WorldModelPlanner(
        model,
        Normalizer(ckpt["normalizer"]),
        PlannerConfig(horizon=3, receding_horizon=2, cem=CEMConfig(num_samples=16, num_iterations=2, topk=4)),
    )
    result = run_goal_episode(
        env, planner, ExplorationPolicy(seed=99), goal_offset=6, budget=8, control_dt=0.1
    )
    assert np.isfinite(result.final_distance_m) and result.steps == 8
    env.close()
