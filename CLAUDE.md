# CLAUDE.md

Guidance for Claude Code when working in this repo.

## What this is

A from-scratch implementation of the 4-week, decision-gated road-extraction
plan in **`final_approach.md`** (canonical reference — read it before
making any architectural decision). Target: pixel-IoU on Indian Sentinel-2
imagery, fine-tuned on the Karnik *Sentinel-2 Roads Dataset* (India)
(Zenodo 15765738).

The previous incarnation (FastAPI service + SAMRoad++ + sen2sr) was wiped
on 2026-04-26. None of that code is here. If you're tempted to reintroduce
SAMRoad++, sen2sr, or a FastAPI server, **stop and re-read
`final_approach.md`** — those decisions were deliberate.

## Layout

```
road_pipeline/
├── CLAUDE.md                       this file
├── final_approach.md               canonical plan — source of truth
├── requirements.txt
├── .gitignore
├── data/                           gitignored; populated by scripts/download_karnik.py
│   ├── images_tif/                 *.tif  (4-band Sentinel-2)
│   └── masks_tif/                  *.tif  (binary road masks)
├── scripts/
│   ├── download_karnik.sh          Linux/macOS/RunPod
│   └── download_karnik.py          cross-platform (Windows-friendly)
├── src/
│   ├── data.py                     KarnikDataset + 80/10/10 split
│   ├── model.py                    SMP factory: arch + encoder + in_channels
│   ├── losses.py                   BCEDiceLoss (Wk1), BCELovaszLoss (Wk2)
│   ├── metrics.py                  IoU, F1, threshold_sweep
│   └── train.py                    Lightning module + CLI driver
└── notebooks/
    └── 01_week1_baseline.ipynb     decision-gate notebook
```

## Common commands

```bash
pip install -r requirements.txt

# One-time data fetch (~3.6 GB)
python scripts/download_karnik.py --data_dir data
# or, on Linux:  bash scripts/download_karnik.sh

# Week 1 baseline — vanilla U-Net + ResNet-34 (the decision-gate run)
python -m src.train --data_root data --epochs 50

# Week 2 swap-in: Lovász + class balancing
python -m src.train --loss bce_lovasz --pos_weight 10 --epochs 50

# Week 3 ablations: change arch/encoder/in_channels via CLI flags
python -m src.train --arch Unet --encoder convnext_tiny --in_channels 10 --epochs 50
```

There is no test suite. The only correctness signal in Week 1 is whether the
test-split IoU lands in **0.28–0.36** (≈ Karnik's reported F1 ≈ 0.49).

## Architecture notes

- **`src/data.py` is the highest-risk file.** Most failure modes in Week 1
  trace back to (a) wrong band order, (b) wrong reflectance scaling, or
  (c) wrong mask thresholding. Cell 2 of the notebook visualises one pair
  specifically to catch these. If IoU lands far from Karnik's number,
  re-run that cell before touching the model.
- **Loss separation matters.** `BCEDiceLoss` is the Week 1 baseline
  (matches Karnik's setup as closely as we can without their training
  code). `BCELovaszLoss` is the Week 2 IoU-optimising swap-in. Don't
  conflate.
- **The threshold sweep is in `metrics.threshold_sweep`** (not in the
  Lightning training loop). Week 1 reports IoU at 0.5; Week 2 onwards,
  pick the val-best threshold and freeze it for the test report.
- **All SMP models output raw logits.** Apply `torch.sigmoid` before
  thresholding. The losses take logits directly (`from_logits=True`).
- **80/10/10 split is deterministic** via numpy seeded shuffle on sorted
  filenames (`split_pairs(pairs, seed=42)`). Karnik's exact split isn't
  published, so this is the closest reproducible approximation.

## Decision gates (from `final_approach.md`)

After Week 1: if IoU is far below 0.28, the bug is in the dataloader.
After Week 2: if Lovász + threshold sweep + TTA + class balancing doesn't
add ≥0.05 IoU over Week 1, label noise is the ceiling — investigate
GT quality before more modelling. After Week 3: if best ablation is
below 0.50 IoU on val, OSM mask noise on Karnik itself is the ceiling.

## Conventions

- Heavy deps (`torch`, `segmentation_models_pytorch`, `albumentations`,
  `pytorch_lightning`) **may** be imported at module top — this is a
  GPU-training project, not a stripped-down inference service.
  `albumentations` is the one exception; `data.KarnikDataset` lazy-imports
  it only when augmentation is enabled.
- The user's own raw data lives at the repo root (`*.SAFE.zip`, `TIF/`)
  — do not delete or move those without explicit instruction.
- No emojis in code or docs unless the user explicitly asks.
