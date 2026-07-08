"""
Builds a binary image-classification dataset (F14 vs Other) from the
Hugging Face 'Illia56/Military-Aircraft-Detection' crop folder, which
contains one subfolder per aircraft type (F14, F16, F18, ...).

Run this after hf_cache/crop/ has finished downloading.
"""

import random
import shutil
from pathlib import Path

from PIL import Image

HERE = Path(__file__).parent
SRC = HERE.parent / "hf_cache" / "crop"   # shared source in the parent project
DST = HERE / "data"                       # binary dataset stays in f14_binary/
VAL_FRACTION = 0.2
SEED = 42
MIN_WIDTH = 650
MIN_HEIGHT = 300

random.seed(SEED)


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


def copy_split(files: list[Path], label: str) -> None:
    random.shuffle(files)
    n_val = int(len(files) * VAL_FRACTION)
    splits = {"val": files[:n_val], "train": files[n_val:]}
    for split, split_files in splits.items():
        out_dir = DST / split / label
        out_dir.mkdir(parents=True, exist_ok=True)
        for src_path in split_files:
            dst_path = out_dir / f"{src_path.parent.name}_{src_path.name}"
            shutil.copy2(src_path, dst_path)
    print(f"{label}: {len(files)} images ({len(splits['train'])} train / {len(splits['val'])} val)")


def main() -> None:
    class_dirs = [d for d in SRC.iterdir() if d.is_dir()]
    f14_dir = next(d for d in class_dirs if d.name.upper() == "F14")
    other_dirs = [d for d in class_dirs if d is not f14_dir]

    f14_images = collect_images(f14_dir)

    # Balance the "Other" class against F14 by sampling evenly across all
    # remaining aircraft types, so no single other-type dominates.
    other_images: list[Path] = []
    per_class = max(1, len(f14_images) // len(other_dirs) + 1)
    for d in other_dirs:
        imgs = collect_images(d)
        random.shuffle(imgs)
        other_images.extend(imgs[:per_class])
    random.shuffle(other_images)
    other_images = other_images[: len(f14_images)]

    copy_split(f14_images, "F14")
    copy_split(other_images, "Other")


if __name__ == "__main__":
    main()
