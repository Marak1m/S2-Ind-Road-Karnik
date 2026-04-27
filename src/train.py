"""PyTorch Lightning training module + driver for the Week 1 baseline.

Run:
    python -m src.train --data_root data --epochs 50

The decision gate is in `final_approach.md` §Week 1: reproduce
F1 ≈ 0.49 / IoU ≈ 0.32 on the test split. If this script doesn't
produce that on a clean Karnik download, the dataloader is wrong
(most likely band order or reflectance scaling).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from .data import (
    KarnikDataset,
    build_density_sampler,
    detect_reflectance_scale,
    list_pairs,
    persist_or_load_splits,
    road_density,
    split_pairs,
)
from .losses import BCEDiceLoss
from .metrics import confusion_counts, f1_from_counts, iou_from_counts
from .model import build_model


class RoadSegModule(pl.LightningModule):
    def __init__(
        self,
        arch: str = "Unet",
        encoder_name: str = "resnet34",
        in_channels: int = 4,
        lr: float = 3e-4,
        loss: str = "bce_dice",
        pos_weight: float | None = None,
        # Week-2 additions. Defaults preserve Week 1 behaviour, so loading
        # a Week-1 checkpoint via `load_from_checkpoint` still works -- the
        # missing hparams just fall back to these defaults.
        epochs: int = 50,
        scheduler: str = "plateau",
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.net = build_model(
            arch=arch, encoder_name=encoder_name, in_channels=in_channels, classes=1
        )
        if loss == "bce_dice":
            self.loss_fn = BCEDiceLoss(pos_weight=pos_weight)
        elif loss == "bce_lovasz":
            from .losses import BCELovaszLoss

            # BCELovaszLoss requires a numeric pos_weight; fall back to its
            # own default (20.0) when CLI didn't pass --pos_weight.
            kw = {} if pos_weight is None else {"pos_weight": pos_weight}
            self.loss_fn = BCELovaszLoss(**kw)
        else:
            raise ValueError(f"Unknown loss: {loss}")

        # Aggregated counts per validation epoch at threshold 0.5.
        # The Week 2 threshold sweep is run separately from a notebook
        # so we can pick the best-IoU threshold on val without coupling
        # it to the training loop.
        self._val_counts = [0, 0, 0]

    def forward(self, x):
        return self.net(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self.net(x)
        loss = self.loss_fn(logits, y)
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self.net(x)
        loss = self.loss_fn(logits, y)
        prob = torch.sigmoid(logits)
        tp, fp, fn = confusion_counts(prob.detach().cpu(), y.detach().cpu(), 0.5)
        self._val_counts[0] += tp
        self._val_counts[1] += fp
        self._val_counts[2] += fn
        self.log("val/loss", loss, on_epoch=True, prog_bar=True)
        return loss

    def on_validation_epoch_end(self):
        tp, fp, fn = self._val_counts
        iou = iou_from_counts(tp, fp, fn)
        f1 = f1_from_counts(tp, fp, fn)
        self.log("val/iou@0.5", iou, prog_bar=True)
        self.log("val/f1@0.5", f1, prog_bar=True)
        self._val_counts = [0, 0, 0]

    def configure_optimizers(self):
        sched_kind = getattr(self.hparams, "scheduler", "plateau")
        wd = getattr(self.hparams, "weight_decay", 0.0)
        if sched_kind == "cosine":
            opt = torch.optim.AdamW(
                self.parameters(), lr=self.hparams.lr, weight_decay=wd or 1e-4
            )
            epochs = getattr(self.hparams, "epochs", 50)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=epochs, eta_min=1e-6
            )
            return {
                "optimizer": opt,
                "lr_scheduler": {"scheduler": sched, "interval": "epoch"},
            }
        # plateau (Week 1-compatible default)
        opt = torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=0.5, patience=5
        )
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sched, "monitor": "val/loss"},
        }


def make_loaders(
    data_root: Path,
    batch_size: int,
    num_workers: int,
    seed: int,
    augment: str = "light",
    sampler: str = "uniform",
    sampler_alpha: float = 0.5, 
    dilate_px: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    pairs = list_pairs(data_root / "images_tif", data_root / "masks_tif")
    splits = split_pairs(pairs, seed=seed)
    persist_or_load_splits(splits, data_root / "splits.json")

    scale = detect_reflectance_scale(splits["train"])
    print(f"[train] reflectance scale (auto-detected): /{scale:g}")

    print(
        f"[train] split sizes - train: {len(splits['train'])}, "
        f"val: {len(splits['val'])}, test: {len(splits['test'])}"
    )
    for name in ("train", "val", "test"):
        d = road_density(splits[name])
        print(f"[train] {name:5s} road density (sampled): {d:.4%}")

    print(f"[train] augmentation: {augment}    sampler: {sampler} (alpha={sampler_alpha})")
    train_ds = KarnikDataset(splits["train"], augment=augment, reflectance_scale=scale)
    val_ds = KarnikDataset(splits["val"], augment="none", reflectance_scale=scale)
    test_ds = KarnikDataset(splits["test"], augment="none", reflectance_scale=scale)

    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    if sampler == "density":
        # WeightedRandomSampler is mutually exclusive with shuffle=True.
        train_sampler = build_density_sampler(splits["train"], alpha=sampler_alpha)
        train_dl = DataLoader(train_ds, sampler=train_sampler, **common)
    elif sampler == "uniform":
        train_dl = DataLoader(train_ds, shuffle=True, **common)
    else:
        raise ValueError(f"sampler must be 'uniform' or 'density', got {sampler!r}")

    return (
        train_dl,
        DataLoader(val_ds, shuffle=False, **common),
        DataLoader(test_ds, shuffle=False, **common),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=Path, default=Path("data"))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--arch", default="Unet")
    p.add_argument("--encoder", default="resnet34")
    p.add_argument("--in_channels", type=int, default=4)
    p.add_argument("--loss", default="bce_dice", choices=["bce_dice", "bce_lovasz"])
    p.add_argument("--pos_weight", type=float, default=None)
    p.add_argument("--scheduler", default="plateau", choices=["plateau", "cosine"])
    p.add_argument("--augment", default="light", choices=["none", "light", "strong"])
    p.add_argument("--sampler", default="uniform", choices=["uniform", "density"])
    p.add_argument("--sampler_alpha", type=float, default=0.5)
    p.add_argument("--dilate_px", type=int, default=0)
    p.add_argument(
        "--early_stopping_patience",
        type=int,
        default=0,
        help=(
            "If > 0, stop training when val/iou@0.5 hasn't improved for this "
            "many consecutive epochs. ModelCheckpoint already preserves the "
            "best epoch's weights, so this only saves wasted GPU time."
        ),
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("checkpoints"))
    args = p.parse_args()

    pl.seed_everything(args.seed, workers=True)

    train_dl, val_dl, _ = make_loaders(
        args.data_root,
        args.batch_size,
        args.num_workers,
        args.seed,
        augment=args.augment,
        sampler=args.sampler,
        sampler_alpha=args.sampler_alpha,
        dilate_px=args.dilate_px,   
    )

    model = RoadSegModule(
        arch=args.arch,
        encoder_name=args.encoder,
        in_channels=args.in_channels,
        lr=args.lr,
        loss=args.loss,
        pos_weight=args.pos_weight,
        epochs=args.epochs,
        scheduler=args.scheduler,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    # `best-` prefix lets the notebook glob `best-*.ckpt` and find exactly
    # one file (save_top_k=1 keeps it that way). Avoids the lexicographic-
    # sort trap where epoch=49 comes before epoch=5.
    ckpt_cb = pl.callbacks.ModelCheckpoint(
        dirpath=args.out,
        monitor="val/iou@0.5",
        mode="max",
        save_top_k=1,
        save_last=False,
        filename="best-epoch{epoch:02d}-iou{val/iou@0.5:.3f}",
        auto_insert_metric_name=False,
    )

    callbacks = [ckpt_cb, pl.callbacks.LearningRateMonitor()]
    if args.early_stopping_patience > 0:
        # Monitor val/iou@0.5 (max) rather than val/loss (min): the loss can
        # keep ticking down via easy-tile gains while IoU plateaus, which is
        # exactly the regime we want to cut off.
        callbacks.append(
            pl.callbacks.EarlyStopping(
                monitor="val/iou@0.5",
                mode="max",
                patience=args.early_stopping_patience,
                verbose=True,
            )
        )

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="auto",
        precision="16-mixed" if torch.cuda.is_available() else 32,
        callbacks=callbacks,
        log_every_n_steps=20,
    )
    trainer.fit(model, train_dl, val_dl)
    print(f"[train] best ckpt: {ckpt_cb.best_model_path}")


if __name__ == "__main__":
    main()
