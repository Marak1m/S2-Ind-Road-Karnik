"""Cross-platform download + unzip for the Karnik Sentinel-2 Roads (India)
dataset (Zenodo 15765738). Use this on Windows where the bash script doesn't run.

    python scripts/download_karnik.py [--data_dir data]
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

ZENODO_BASE = "https://zenodo.org/records/15765738/files"
FILES = ["images_tif.zip", "masks_tif.zip"]


def download(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[skip] {dst.name} already present ({dst.stat().st_size / 1e9:.2f} GB)")
        return
    print(f"[get ] {url} -> {dst}")

    def _hook(blocks: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        done = blocks * block_size
        pct = min(100, 100 * done / total_size)
        sys.stdout.write(f"\r       {pct:5.1f}%  {done / 1e9:.2f} / {total_size / 1e9:.2f} GB")
        sys.stdout.flush()

    urllib.request.urlretrieve(url, dst, _hook)
    sys.stdout.write("\n")


def unzip(zpath: Path, target_dir: Path) -> None:
    # The Zenodo zips already contain a top-level images_tif/ or masks_tif/
    # folder, so extracting into the parent `data/` dir lands them in the
    # right place.
    expected = target_dir / zpath.stem
    if expected.exists() and any(expected.iterdir()):
        print(f"[skip] {expected} already extracted")
        return
    print(f"[unzip] {zpath} -> {target_dir}")
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(target_dir)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=Path, default=Path("data"))
    args = p.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)

    for fname in FILES:
        download(f"{ZENODO_BASE}/{fname}", args.data_dir / fname)
        unzip(args.data_dir / fname, args.data_dir)

    print("\n[done] layout:")
    for child in sorted(args.data_dir.iterdir()):
        print(f"  {child.name}")
    print("\nExpected: images_tif/  masks_tif/  (each ~5,634 *.tif)")


if __name__ == "__main__":
    main()
