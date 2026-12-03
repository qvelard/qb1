"""Write the locomotion spec (observation/action contract) of a variant to JSON.

Example:
    qb1-locomotion-spec --variant=point_foot --output=logs/exported/policy.json
"""

from dataclasses import dataclass
from pathlib import Path

import draccus

from qb1.description import load_description
from qb1.locomotion.spec import LocomotionSpec


@dataclass
class LocomotionSpecConfig:
    variant: str = "point_foot"
    output: Path = Path("policy.json")


@draccus.wrap()
def main(cfg: LocomotionSpecConfig) -> None:
    LocomotionSpec.from_description(load_description(cfg.variant)).save(cfg.output)
    print(f"wrote {cfg.output}")


if __name__ == "__main__":
    main()
