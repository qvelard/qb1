"""Train a velocity-tracking locomotion policy in MuJoCo.

Example:
    qb1-train-locomotion --env.variant=point_foot --env.num_envs=64 --ppo.max_iterations=1000
"""

import draccus

from qb1.locomotion.train import TrainLocomotionConfig, train


@draccus.wrap()
def main(cfg: TrainLocomotionConfig) -> None:
    run_dir = train(cfg)
    print(f"policy exported to {run_dir / 'policy.onnx'}")


if __name__ == "__main__":
    main()
