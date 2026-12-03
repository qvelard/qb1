"""Write the MJCF and URDF files of a robot variant.

Example:
    qb1-build-description --variant=wheel_leg --output_dir=outputs/description
"""

from dataclasses import dataclass
from pathlib import Path

import draccus

from qb1.description import build_mjcf, build_urdf, load_description


@dataclass
class BuildDescriptionConfig:
    variant: str = "point_foot"
    output_dir: Path = Path("outputs/description")
    with_floor: bool = True


@draccus.wrap()
def main(cfg: BuildDescriptionConfig) -> None:
    desc = load_description(cfg.variant)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    mjcf_path = cfg.output_dir / f"{desc.name}.xml"
    urdf_path = cfg.output_dir / f"{desc.name}.urdf"
    mjcf_path.write_text(build_mjcf(desc, with_floor=cfg.with_floor))
    urdf_path.write_text(build_urdf(desc))
    print(f"wrote {mjcf_path} and {urdf_path}")


if __name__ == "__main__":
    main()
