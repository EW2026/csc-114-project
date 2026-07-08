"""
promote.py -- copy human-approved candidate images into the multi-class dataset.

Only rows the reviewer marked 'approved' are copied into data/train|val/<type>,
grouped by the aircraft_type the reviewer assigned (80/20 split per type). Each
promoted row is marked 'promoted' so re-running won't duplicate it.

Usage:
    python promote.py            # copy all approved -> data/, mark promoted
    python promote.py --dry-run  # show what would be copied, change nothing
"""

from __future__ import annotations

import argparse
import random
import shutil

from PIL import Image

from db import (AIRCRAFT_TYPES, HERE, CandidateImage, APPROVED, PROMOTED,
                get_session, init_db)

DATA_DIR = HERE / "data"
VAL_FRACTION = 0.2
SEED = 42
MIN_WIDTH = 160   # light floor -- these are already crops of the aircraft
MIN_HEIGHT = 120


def promote(dry_run: bool = False) -> None:
    init_db()
    random.seed(SEED)

    with get_session() as session:
        approved = session.query(CandidateImage).filter_by(status=APPROVED).all()
        # Group approved candidates by the aircraft type the reviewer assigned.
        by_class: dict[str, list] = {}
        skipped_no_type = 0
        for c in approved:
            if c.aircraft_type in AIRCRAFT_TYPES:
                by_class.setdefault(c.aircraft_type, []).append((c.id, c.staging_path, c.sha256))
            else:
                skipped_no_type += 1

    if not approved:
        print("No approved candidates to promote. Review some first:  python review.py")
        return
    if skipped_no_type:
        print(f"Note: {skipped_no_type} approved row(s) have no valid aircraft_type -- skipping them.")

    promoted = 0
    for target_class, items in sorted(by_class.items()):
        random.shuffle(items)
        n_val = int(len(items) * VAL_FRACTION)
        cls_promoted = 0
        print(f"\n{target_class}:")
        for i, (cid, staging_path, sha) in enumerate(items):
            src = HERE / staging_path
            split = "val" if i < n_val else "train"
            out_dir = DATA_DIR / split / target_class

            if not src.exists():
                print(f"  missing staged file, skipping: {staging_path}")
                continue
            # Re-check size at promote time so the dataset stays consistent.
            try:
                with Image.open(src) as im:
                    w, h = im.size
            except Exception:
                print(f"  unreadable, skipping: {staging_path}")
                continue
            if w < MIN_WIDTH or h < MIN_HEIGHT:
                print(f"  below {MIN_WIDTH}x{MIN_HEIGHT} ({w}x{h}), skipping: {staging_path}")
                continue

            dst = out_dir / f"agent_{sha[:16]}{src.suffix}"
            if dry_run:
                print(f"  [dry-run] {split}: {dst.relative_to(HERE)}")
                cls_promoted += 1
                continue

            out_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            with get_session() as session:
                session.get(CandidateImage, cid).status = PROMOTED
            cls_promoted += 1
            print(f"  {split}: {dst.relative_to(HERE)}")
        promoted += cls_promoted

    verb = "would promote" if dry_run else "promoted"
    print(f"\n{verb} {promoted} image(s) total.")
    if not dry_run and promoted:
        print("Retrain the identifier to include them:  python train.py")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Promote approved candidates into data/.")
    parser.add_argument("--dry-run", action="store_true", help="show what would happen, change nothing")
    args = parser.parse_args(argv)
    promote(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
