"""
prepare_dataset.py -- build a multi-class aircraft dataset (one folder per jet)
from the Hugging Face crops, for the "which US fighter is this?" model.

Unlike f14_binary/prepare_dataset.py (which collapses everything into F14 vs Other),
this keeps each aircraft type as its own class. Output:

    data/train/<TYPE>/...   data/val/<TYPE>/...

These are already tight crops of the aircraft, so the size filter is light (just
drops tiny/corrupt images) to keep as many per class as possible.

    python prepare_dataset.py
"""

from __future__ import annotations

import random
import shutil
from pathlib import Path

from PIL import Image

HERE = Path(__file__).parent
SRC = HERE / "hf_cache" / "crop"
DST = HERE / "data"
VAL_FRACTION = 0.2
SEED = 42
MIN_WIDTH = 160   # light floor -- crops are already the subject
MIN_HEIGHT = 120

# The 8 US combat jets we identify, all present in the HF dataset (crop/<CLASS>).
CLASSES = ["F4", "F14", "F15", "F16", "F18", "F22", "F35", "A10"]


def collect_images(folder: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png"}
    kept = []
    for p in folder.iterdir():
        if p.suffix.lower() not in exts:
            continue
        try:
            with Image.open(p) as im:
                w, h = im.size
        except Exception:
            continue
        if w >= MIN_WIDTH and h >= MIN_HEIGHT:
            kept.append(p)
    return kept


def main() -> None:
    random.seed(SEED)
    if DST.exists():
        print(f"Removing existing {DST}/ to rebuild fresh.")
        shutil.rmtree(DST)

    grand_total = 0
    print(f"{'class':<8}{'kept':>6}{'train':>7}{'val':>6}")
    for cls in CLASSES:
        src_dir = SRC / cls
        if not src_dir.exists():
            print(f"{cls:<8}  MISSING in {SRC} -- skipping")
            continue
        imgs = collect_images(src_dir)
        random.shuffle(imgs)
        n_val = int(len(imgs) * VAL_FRACTION)
        splits = {"val": imgs[:n_val], "train": imgs[n_val:]}
        for split, files in splits.items():
            out = DST / split / cls
            out.mkdir(parents=True, exist_ok=True)
            for src in files:
                shutil.copy2(src, out / f"{cls}_{src.name}")
        grand_total += len(imgs)
        print(f"{cls:<8}{len(imgs):>6}{len(splits['train']):>7}{len(splits['val']):>6}")

    print(f"\nTotal: {grand_total} images across {len(CLASSES)} classes -> {DST}/")
    print("Train the identifier with:  python train.py")


if __name__ == "__main__":
    main()
