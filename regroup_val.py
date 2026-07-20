"""
regroup_val.py -- rebuild the data/train vs data/val split to be LEAK-FREE and REPRESENTATIVE.

WHY. The on-disk data/val was hand-curated to the cleanest, best-framed planforms, which makes it
EASIER than reality and flatters every score (the same weights scored ~64% on curated val but ~54%
under k-fold -- the whole gap was that optimism). And a naive reshuffle would REINTRODUCE the leak we
fixed: sibling crops of one photograph, and near-duplicate re-scrapes, would land on opposite sides
of the split, so the model would be scored on a photo it memorised in training.

WHAT THIS DOES. Pools every image, groups them by SOURCE PHOTOGRAPH (perceptual.group_ids: the
shared-crop filename key UNION near-duplicate dHash), and draws a stratified split AT THE GROUP
LEVEL so every crop/copy of a photo stays on one side. Then it MOVES the files on disk so data/train
and data/val reflect the new split. train_ensemble.py then trains on the result via the default
loader (no --reshuffle).

DRY-RUN BY DEFAULT: prints the plan (per-class counts, #moves, leak check) and touches NOTHING.
Pass --apply to actually move the files.

    python regroup_val.py                    # preview only
    python regroup_val.py --val-frac 0.18    # preview a different val size
    python regroup_val.py --apply            # move the files (destructive; back the dataset up first)
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from common import SEED
from perceptual import build_index, group_ids

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def collect():
    """[(abspath, class_name, current_side)] for every image under data/{train,val}/<class>/."""
    items = []
    for side in ("train", "val"):
        root = DATA / side
        if not root.exists():
            continue
        for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            for f in cls_dir.iterdir():
                if f.suffix.lower() in IMG_EXTS:
                    items.append((str(f.resolve()), cls_dir.name, side))
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-frac", type=float, default=0.18, help="target val fraction (default 0.18)")
    ap.add_argument("--apply", action="store_true", help="actually MOVE the files (default: preview only)")
    args = ap.parse_args()

    items = collect()
    if not items:
        print("No images found under data/train or data/val."); return
    # Sort by FILENAME (unique, location-independent) so the split depends only on image identity,
    # not on which side a file currently sits. Without this the enumeration order changes the moment
    # files move, StratifiedGroupKFold sees a different order, and a re-run churns the dataset into a
    # DIFFERENT split -- catastrophic if it happens after the models are trained on the first one.
    items.sort(key=lambda t: Path(t[0]).name)
    paths = [p for p, _, _ in items]
    classes = sorted({c for _, c, _ in items})
    cls_idx = {c: i for i, c in enumerate(classes)}
    y = np.array([cls_idx[c] for _, c, _ in items])

    # group by source photograph (crops of one photo + near-dup re-scrapes) so no group can straddle
    index = build_index([DATA], cache_path=HERE / "dhash_cache.csv", verbose=True)
    gmap = group_ids(paths, index)
    groups = np.array([gmap[p] for p in paths])
    n_groups = len(set(groups.tolist()))
    print(f"{len(items)} images -> {n_groups} independent groups (photographs).")

    # stratified split AT THE GROUP LEVEL. StratifiedGroupKFold makes ~equal folds; pick the number
    # of folds nearest the requested val fraction and take fold 0 as val.
    n_splits = max(2, round(1.0 / args.val_frac))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    _, va_i = next(sgkf.split(paths, y, groups))
    val_set = {paths[i] for i in va_i}
    target = {p: ("val" if p in val_set else "train") for p in paths}

    # leak check: no group may appear on both sides (guaranteed by construction -- verify anyway)
    side_of_group = {}
    leak = False
    for p in paths:
        g = gmap[p]
        s = target[p]
        if g in side_of_group and side_of_group[g] != s:
            leak = True
        side_of_group[g] = s
    print(f"LEAK CHECK: {'FAILED -- a group straddles train/val!' if leak else 'clean (no group straddles)'}")

    # plan summary
    print(f"\n{'class':<8}{'train':>7}{'val':>6}{'val%':>7}   (moves: train<->val)")
    moves = 0
    for c in classes:
        rows = [(p, s) for (p, cc, s) in items if cc == c]
        ntr = sum(1 for p, _ in rows if target[p] == "train")
        nva = sum(1 for p, _ in rows if target[p] == "val")
        mv = sum(1 for p, s in rows if target[p] != s)
        moves += mv
        print(f"{c:<8}{ntr:>7}{nva:>6}{100 * nva / (ntr + nva):>6.0f}%   {mv}")
    total_val = sum(1 for p in paths if target[p] == "val")
    print(f"\nTOTAL: {len(items)} images -> {len(items) - total_val} train / {total_val} val "
          f"({100 * total_val / len(items):.0f}%).  {moves} files would move.")

    if not args.apply:
        print("\nDRY RUN -- nothing moved. Re-run with --apply to move the files "
              "(back the dataset up first; this is in-place).")
        return
    if leak:
        print("\nRefusing to --apply: leak check failed."); return

    moved = 0
    for p, c, cur in items:
        tgt = target[p]
        if tgt == cur:
            continue
        dst_dir = DATA / tgt / c
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(p, str(dst_dir / Path(p).name))
        moved += 1
    print(f"\nApplied: moved {moved} files. data/train and data/val now reflect the leak-free split.")


if __name__ == "__main__":
    main()
