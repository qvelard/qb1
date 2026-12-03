"""World-model training loop (plain PyTorch)."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

from qb1.world_models.data import TrajectoryWindows
from qb1.world_models.jepa import JEPA, WorldModelConfig, save_checkpoint


@dataclass
class OptimConfig:
    lr: float = 5e-5
    weight_decay: float = 1e-3
    warmup_fraction: float = 0.05
    grad_clip: float = 1.0


@dataclass
class TrainWorldModelConfig:
    # Local HDF5 file, or a Hugging Face dataset repo id (LeRobotDataset), converted once and cached.
    dataset: Path = Path("data/nav.h5")
    dataset_revision: str | None = None
    output_dir: Path = Path("outputs/world_model")
    model: WorldModelConfig = field(default_factory=WorldModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    epochs: int = 100
    batch_size: int = 128
    train_split: float = 0.9
    num_workers: int = 4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    bf16: bool = True  # autocast on CUDA
    seed: int = 3072
    log_every: int = 50
    save_every: int = 10  # epochs; the last epoch is always saved


def _lr_lambda(total: int, warmup: int) -> Callable[[int], float]:
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return f


def _resolve_dataset(spec: Path, revision: str | None) -> Path:
    from qb1.hub import is_repo_id

    if not is_repo_id(spec):
        return spec
    from qb1.hub.datasets import resolve_dataset

    return resolve_dataset(str(spec), revision=revision)


def train(cfg: TrainWorldModelConfig) -> Path:
    torch.manual_seed(cfg.seed)
    m = cfg.model
    dataset = TrajectoryWindows(
        _resolve_dataset(cfg.dataset, cfg.dataset_revision),
        num_frames=m.num_frames,
        frameskip=m.frameskip,
        image_size=m.image_size,
    )
    m.action_dim = dataset.action_dim
    m.state_dim = dataset.state_dim
    n_train = int(len(dataset) * cfg.train_split)
    gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = random_split(dataset, [n_train, len(dataset) - n_train], generator=gen)
    loader_kw = {"batch_size": cfg.batch_size, "num_workers": cfg.num_workers}
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, generator=gen, **loader_kw)  # type: ignore[arg-type]
    val_loader = DataLoader(val_set, shuffle=False, **loader_kw)  # type: ignore[arg-type]
    if len(train_loader) == 0:
        raise ValueError(f"dataset too small: {len(train_set)} training windows for batch {cfg.batch_size}")

    device = torch.device(cfg.device)
    model = JEPA(m).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay)
    total = cfg.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, _lr_lambda(total, max(1, int(cfg.optim.warmup_fraction * total)))
    )
    autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.bf16 and device.type == "cuda")

    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2, default=str))
    log = (out / "log.jsonl").open("a")
    step, t0 = 0, time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with autocast:
                losses = model.losses(batch)
            optim.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
            optim.step()
            sched.step()
            step += 1
            if step % cfg.log_every == 0:
                record = {
                    "step": step,
                    "epoch": epoch,
                    "lr": sched.get_last_lr()[0],
                    "time_s": time.time() - t0,
                }
                record.update({f"train/{k}": float(v) for k, v in losses.items()})
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(
                    " ".join(
                        f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()
                    )
                )
        val = evaluate(model, val_loader, device, autocast)
        log.write(
            json.dumps({"step": step, "epoch": epoch, **{f"val/{k}": v for k, v in val.items()}}) + "\n"
        )
        log.flush()
        print(f"epoch {epoch} " + " ".join(f"val/{k}={v:.4g}" for k, v in val.items()))
        if epoch % cfg.save_every == 0 or epoch == cfg.epochs:
            save_checkpoint(out / f"epoch_{epoch:04d}.pt", model, dataset.normalizer.stats, epoch=epoch)
    last = out / "last.pt"
    save_checkpoint(last, model, dataset.normalizer.stats, epoch=cfg.epochs)
    log.close()
    return last


@torch.no_grad()
def evaluate(
    model: JEPA, loader: DataLoader, device: torch.device, autocast: torch.autocast
) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    n = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with autocast:
            losses = model.losses(batch)
        for k, v in losses.items():
            sums[k] = sums.get(k, 0.0) + float(v) * len(batch["pixels"])
        n += len(batch["pixels"])
    return {k: v / max(1, n) for k, v in sums.items()}
