"""Run an exported locomotion policy on the robot's joints, on the onboard computer.

Stop the vendor walking controller first (see docs/source/hil.mdx), and read SAFETY.md. The robot starts
PASSIVE; drive it from the PC with ``qb1-teleop --target=onboard`` (stand, policy, twist, damping).

Examples:
    # on the robot, first on a stand: read and compute, never write
    qb1-deploy-locomotion --policy=outputs/locomotion/policy.onnx --dry_run=true
    # on the robot, over Wi-Fi (longer deadman)
    qb1-deploy-locomotion --policy=outputs/locomotion/policy.onnx --link=wifi
    # on a PC: the same code against the shared-memory simulator
    qb1-deploy-locomotion --policy=outputs/locomotion/policy.onnx --sim=true
"""

import logging
from dataclasses import dataclass

import draccus

from qb1.deploy.locomotion_runner import RunnerConfig, run_onboard


@dataclass
class DeployLocomotionConfig(RunnerConfig):
    sim: bool = False  # run against qb1.sim.shm_sim instead of /dev/shm (needs the mujoco extra)
    duration_s: float | None = None  # None: until Ctrl-C


@draccus.wrap()
def main(cfg: DeployLocomotionConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not cfg.sim:
        run_onboard(cfg, duration_s=cfg.duration_s)
        return
    from qb1.sim.shm_sim import ShmSim, ShmSimConfig

    with ShmSim(ShmSimConfig(variant=cfg.variant)) as sim:
        cfg.shm_dir = sim.shm_dir
        print(f"shared-memory simulator in {sim.shm_dir}; listening on UDP {cfg.server.port}")
        run_onboard(cfg, duration_s=cfg.duration_s)


if __name__ == "__main__":
    main()
