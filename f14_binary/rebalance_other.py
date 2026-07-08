"""
rebalance_other.py -- top up the "Other" (not-F-14) class to match the current F-14
count, so the classifier isn't biased toward guessing F-14.

It ADDS non-F-14 aircraft crops (sampled evenly across all 42 other types in
hf_cache/crop/) into data/train/Other and data/val/Other until they roughly match
the F-14 counts. It never touches the F-14 images or anything already present --
safe to re-run whenever you grow the F-14 class.

    python rebalance_other.py            # add Other images to reach parity
    python rebalance_other.py --dry-run  # show what it would add, change nothing
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

from prepare_dataset import SRC, collect_images  # reuse the >=650x300 filter

DST = Path(__file__).parent / "data"
SEED = 43  # differ from prepare_dataset's 42 so we don't reselect the same crops


def _count(rel: str) -> int:
    d = DST / rel
    return sum(1 for _ in d.iterdir()) if d.exists() else 0


def _existing_other_names() -> set[str]:
    names = set()
    for split in ("train", "val"):
        d = DST / split / "Other"
        if d.exists():
            names.update(p.name for p in d.iterdir())
    return names


def rebalance(dry_run: bool = False) -> None:
    random.seed(SEED)

    f14_train, f14_val = _count("train/F14"), _count("val/F14")
    other_train, other_val = _count("train/Other"), _count("val/Other")
    need_train = max(0, f14_train - other_train)
    need_val = max(0, f14_val - other_val)
    total_need = need_train + need_val

    print(f"F-14:   {f14_train} train / {f14_val} val")
    print(f"Other:  {other_train} train / {other_val} val")
    print(f"To reach parity, add: +{need_train} train, +{need_val} val\n")
    if total_need == 0:
        print("Already balanced -- nothing to do.")
        return

    # Build a pool of non-F-14 crops not already used.
    have = _existing_other_names()
    class_dirs = [d for d in SRC.iterdir() if d.is_dir() and d.name.upper() != "F14"]
    pool = []
    for d in class_dirs:
        for p in collect_images(d):
            if f"{p.parent.name}_{p.name}" not in have:
                pool.append(p)
    random.shuffle(pool)

    if len(pool) < total_need:
        print(f"Only {len(pool)} unused Other crops available (< {total_need} needed); adding all.")
    chosen = pool[:total_need]

    added = {"train": 0, "val": 0}
    for i, src in enumerate(chosen):
        split = "val" if i < need_val else "train"
        dst_dir = DST / split / "Other"
        dst = dst_dir / f"{src.parent.name}_{src.name}"
        if dry_run:
            added[split] += 1
            continue
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        added[split] += 1

    verb = "would add" if dry_run else "added"
    print(f"{verb} {added['train']} to train/Other and {added['val']} to val/Other.")
    if not dry_run:
        print(f"\nNew balance -> Other: {_count('train/Other')} train / {_count('val/Other')} val")
        print("Retrain to use them:  python machine_learning.py")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Rebalance the Other class to match F-14.")
    parser.add_argument("--dry-run", action="store_true", help="show what would be added, change nothing")
    args = parser.parse_args(argv)
    rebalance(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
