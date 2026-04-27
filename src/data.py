"""Karnik Sentinel-2 Roads Dataset (India) loader.

Zenodo 15765738 — 5,634 tiles across 7 Indian regions.
Bands B4/B3/B2/B8 at 10 m, OSM-derived polygon masks, CC BY 4.0.

Layout assumed after `scripts/download_karnik.py` runs:
    data/
        images_tif/   *.tif  (4-band, B4 B3 B2 B8 — verify on first run)
        masks_tif/    *.tif  (single-channel uint8, 0/1 or 0/255)

The 80/10/10 split here is deterministic by sorted filename + numpy
seeded shuffle so train/val/test are reproducible across runs and
machines. The Karnik paper's exact split isn't published as a list,
so this is the closest reproducible approximation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset


# Karnik tiles are stored as Sentinel-2 reflectance scaled to uint16.
# Dividing by 10_000 gives surface reflectance in [0, ~1.0]. Verify
# on first run; if your download was already 0–1 float, drop the divide.
# Use `detect_reflectance_scale` to pick this from the data instead of
# trusting the hardcoded default.
S2_REFLECTANCE_SCALE = 10_000.0


def detect_reflectance_scale(
    pairs: Sequence[tuple[Path, Path]],
    n: int = 5,
) -> float:
    """Probe up to `n` images and return the divisor that maps raw pixels
    to surface reflectance in roughly [0, 1].

    Decision table (matches what `Cell 2` of the notebook prints):
      uint16, max > 1000  -> 10000  (canonical S-2 SR_HARMONIZED)
      uint16, max <= 1000 -> 255    (8-bit packed into uint16)
      uint8               -> 255
      float, max <= 1.5   -> 1      (already normalised)
      float, max  > 1.5   -> 10000  (raw reflectance in float)
    """
    sample_max = 0.0
    sample_dtype = None
    for img_path, _ in list(pairs)[:n]:
        with rasterio.open(img_path) as src:
            arr = src.read()
        sample_dtype = arr.dtype
        sample_max = max(sample_max, float(arr.max()))

    if sample_dtype is None:
        raise ValueError("detect_reflectance_scale: no images sampled")

    if np.issubdtype(sample_dtype, np.floating):
        return 1.0 if sample_max <= 1.5 else 10_000.0
    if sample_dtype == np.uint8:
        return 255.0
    if sample_dtype == np.uint16:
        return 10_000.0 if sample_max > 1000 else 255.0
    raise ValueError(f"Unrecognised image dtype {sample_dtype}")


def road_density(pairs: Sequence[tuple[Path, Path]], n: int = 200, seed: int = 0) -> float:
    """Estimate fraction of positive pixels by sampling up to `n` masks.

    Used as a sanity check on the 80/10/10 split — train/val/test
    densities should agree to within ~10%. Big skews indicate an
    unlucky split.
    """
    if not pairs:
        return 0.0
    rng = np.random.default_rng(seed)
    pool = list(pairs)
    k = min(n, len(pool))
    idx = rng.choice(len(pool), size=k, replace=False)
    pos = 0
    total = 0
    for i in idx:
        _, mask_path = pool[int(i)]
        with rasterio.open(mask_path) as src:
            m = src.read(1)
        pos += int((m > 0).sum())
        total += int(m.size)
    return pos / max(total, 1)


def persist_or_load_splits(
    splits: dict[str, list[tuple[Path, Path]]],
    path: Path,
) -> None:
    """Write splits to `path` on first run; warn if a later run produces
    a different file list.

    Catches silent regressions (e.g. file-ordering changes after a
    re-download) that would otherwise show up only as an unexplained
    metric drift. Pure side-effect — does not mutate `splits`.
    """
    serialised = {
        k: [[str(img), str(mask)] for img, mask in v] for k, v in splits.items()
    }
    if path.exists():
        existing = json.loads(path.read_text())
        if existing == serialised:
            print(f"[data] split match - {path} consistent with current run")
        else:
            print(
                f"[data] WARNING: split mismatch with {path} - "
                f"current run produced different file lists than the saved splits. "
                f"Delete {path} to overwrite, or restore the JSON to resume the original split."
            )
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(serialised, indent=2))
        print(f"[data] wrote splits to {path}")


def list_pairs(images_dir: Path, masks_dir: Path) -> list[tuple[Path, Path]]:
    """Return sorted (image, mask) pairs that exist on disk."""
    images_dir = Path(images_dir)
    masks_dir = Path(masks_dir)
    images = sorted(p for p in images_dir.glob("*.tif"))
    pairs: list[tuple[Path, Path]] = []
    missing = 0
    for img in images:
        mask = masks_dir / img.name
        if mask.exists():
            pairs.append((img, mask))
        else:
            missing += 1
    if missing:
        print(f"[data] warning: {missing} images had no matching mask in {masks_dir}")
    if not pairs:
        raise FileNotFoundError(
            f"No (image, mask) pairs found under {images_dir} / {masks_dir}"
        )
    return pairs


def split_pairs(
    pairs: Sequence[tuple[Path, Path]],
    train: float = 0.8,
    val: float = 0.1,
    seed: int = 42,
) -> dict[str, list[tuple[Path, Path]]]:
    """Deterministic 80/10/10 split. The remainder goes to test."""
    assert 0 < train < 1 and 0 < val < 1 and train + val < 1
    rng = np.random.default_rng(seed)
    idx = np.arange(len(pairs))
    rng.shuffle(idx)
    n_train = int(round(train * len(pairs)))
    n_val = int(round(val * len(pairs)))
    return {
        "train": [pairs[i] for i in idx[:n_train]],
        "val": [pairs[i] for i in idx[n_train : n_train + n_val]],
        "test": [pairs[i] for i in idx[n_train + n_val :]],
    }


def _normalise_aug(augment: bool | str) -> str:
    """Map bool|str -> {'none','light','strong'} (back-compat)."""
    if augment is False or augment is None or augment == "none":
        return "none"
    if augment is True or augment == "light":
        return "light"
    if augment == "strong":
        return "strong"
    raise ValueError(f"augment must be bool or 'none'/'light'/'strong', got {augment!r}")


def _build_aug_pipeline(strength: str):
    """Albumentations pipeline by strength. Lazy-imported on caller side."""
    import albumentations as A

    if strength == "none":
        return None
    if strength == "light":
        # Week 1 baseline aug — kept for back-compat / reproducing Week 1.
        return A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.Affine(
                    translate_percent=(-0.05, 0.05),
                    scale=(0.95, 1.05),
                    rotate=(-30, 30),
                    p=0.5,
                ),
            ]
        )
    if strength == "strong":
        # Week 2: same geometric set + small radiometric jitter + tiny noise.
        # NOT: ElasticTransform/GridDistortion (warps thin roads), Cutout/MixUp
        # (cuts roads in half), heavy ColorJitter (changes road radiometry).
        return A.Compose(
            [
                A.RandomRotate90(p=0.5),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Rotate(limit=30, border_mode=0, p=0.5),
                A.RandomBrightnessContrast(
                    brightness_limit=0.1, contrast_limit=0.1, p=0.3
                ),
                # std_range is sqrt of the old var_limit=(1e-5, 1e-3); Albumentations
                # 1.4+ renamed var_limit -> std_range and switched units from
                # variance to std-dev. Without this rename the kwarg is silently
                # dropped and GaussNoise falls back to default std_range=(0.2, 0.44),
                # which is catastrophic on float reflectance in [0,1] (it buries
                # the 1-pixel road centerlines).
                A.GaussNoise(std_range=(0.00316, 0.0316), p=0.2),
            ]
        )
    raise ValueError(f"unknown aug strength: {strength}")


class KarnikDataset(Dataset):
    """N-band Sentinel-2 image + binary road mask.

    `augment` accepts bool (back-compat) or str:
        False / None / "none"  -> no augmentation (val/test default)
        True  / "light"        -> Week 1 augmentation
        "strong"               -> Week 2 augmentation (geo + small radiometric)
    """

    def __init__(
        self,
        pairs: Sequence[tuple[Path, Path]],
        augment: bool | str = False,
        reflectance_scale: float = S2_REFLECTANCE_SCALE,
        dilate_px: int = 0, 
    ) -> None:
        self.pairs = list(pairs)
        self.augment = _normalise_aug(augment)
        self.scale = reflectance_scale
        self.dilate_px = dilate_px   
        # Lazy-import albumentations only when augmenting -- keeps the
        # module importable on stripped-down inference boxes.
        self._tfm = _build_aug_pipeline(self.augment) if self.augment != "none" else None

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path, mask_path = self.pairs[i]
        with rasterio.open(img_path) as src:
            img = src.read().astype(np.float32)  # (C, H, W)
        with rasterio.open(mask_path) as src:
            mask = src.read(1)  # (H, W)

        img = img / self.scale
        # Karnik masks are uint8 — values can be {0, 1} or {0, 255}.
        # Either way, anything > 0 is road.
        mask = (mask > 0).astype(np.float32)

        if self.dilate_px > 0:                               # ← ADD BLOCK
            from scipy.ndimage import binary_dilation        # ← ADD
            mask = binary_dilation(mask, iterations=self.dilate_px).astype(np.float32)  # ← ADD

        if self._tfm is not None:
            # Albumentations expects HWC for image; transpose, transform, transpose back.
            hwc = np.transpose(img, (1, 2, 0))
            out = self._tfm(image=hwc, mask=mask)
            img = np.transpose(out["image"], (2, 0, 1))
            mask = out["mask"]

        # contiguous + tensor
        img_t = torch.from_numpy(np.ascontiguousarray(img))
        mask_t = torch.from_numpy(np.ascontiguousarray(mask)).unsqueeze(0)
        return img_t, mask_t


def build_density_sampler(
    pairs: Sequence[tuple[Path, Path]],
    alpha: float = 0.5,
) -> "torch.utils.data.WeightedRandomSampler":
    """Sample probability proportional to road_density(tile)^alpha.

    On Karnik (mean density ~0.65%, 53% of tiles below 0.5%), uniform
    sampling means most batches barely contain road pixels. This sampler
    biases toward road-dense tiles so the road class actually gets a
    gradient signal each step.

    alpha = 0    -> uniform (Week 1 baseline)
    alpha = 1    -> proportional to density (over-samples high-density tiles)
    alpha = 0.5  -> sqrt scaling, gentler bias (Week 2 default)

    Reads every mask once (~30 s on local SSD for 5,634 tiles).
    """
    from torch.utils.data import WeightedRandomSampler  # local import

    densities = np.empty(len(pairs), dtype=np.float64)
    for i, (_, mask_path) in enumerate(pairs):
        with rasterio.open(mask_path) as src:
            densities[i] = (src.read(1) > 0).mean()

    # Floor so zero-road tiles still have non-zero (but tiny) probability.
    weights = (densities + 1e-3) ** alpha
    weights = weights / weights.sum()
    return WeightedRandomSampler(
        weights=torch.from_numpy(weights),
        num_samples=len(pairs),  # one "epoch" still sees ~the same number of tiles
        replacement=True,
    )
