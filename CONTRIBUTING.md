# Contributing

- Python ≥ 3.10. Install with `uv pip install -e ".[locomotion,vln,wm,dev]"` and `pre-commit install`.
- `make lint` (ruff, mypy) and `make test` must pass. Tests run on CPU; mark slow tests with
  `@pytest.mark.slow`.
- Configuration goes in dataclasses consumed by draccus. Avoid `from __future__ import annotations` in
  modules that define draccus entry points.
- Map MuJoCo joints and actuators by name (`qb1.sim.mujoco_robot.joint_index`), never by position in
  `qpos`.
- Checkpoints are state dicts plus plain-data configs. Do not pickle modules.
- Code adapted from another project must keep its notice in `THIRD_PARTY_NOTICES.md` and be
  licence-compatible with the qb1 License (MIT, BSD, Apache-2.0; no copyleft).
