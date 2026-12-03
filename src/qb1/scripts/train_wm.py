"""Train a latent world model on recorded episodes.

Examples:
    qb1-train-wm --dataset=data/nav.h5 --output_dir=outputs/wm
    # Small convolutional encoder on CPU:
    qb1-train-wm --dataset=data/nav.h5 --model.encoder=conv --model.image_size=64 --device=cpu
"""

import draccus

from qb1.world_models.train import TrainWorldModelConfig, train


@draccus.wrap()
def main(cfg: TrainWorldModelConfig) -> None:
    print(f"saved {train(cfg)}")


if __name__ == "__main__":
    main()
