"""
sources.py -- export/import image PROVENANCE between candidates.db and a committable CSV.

candidates.db itself is gitignored: it holds review state, advisory AI scores, and the
training-run / manual-test tables, none of which belong in the repo. But the *provenance* --
where the search agent found each image (query + URLs + title, keyed by content hash) -- is
worth version-controlling so the dataset's origins stay reproducible and auditable. That
subset, and only that subset, lives in image_sources.csv.

    python sources.py export   # candidates.db      -> image_sources.csv  (after collecting/reviewing)
    python sources.py import   # image_sources.csv  -> candidates.db      (rebuild provenance on a clone)

Typical flow: collect/review as usual, run `export`, commit image_sources.csv. The heavy,
personal, regenerated bits of the database never leave your machine.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

from db import CandidateImage, PENDING, get_session, init_db

HERE = Path(__file__).parent
SOURCES_CSV = HERE / "image_sources.csv"

# ONLY provenance. Deliberately excludes review status/notes/timestamps, advisory AI scores,
# local staging paths, image dimensions, and the training-run / manual-test tables.
FIELDS = ["sha256", "target_class", "aircraft_type", "query",
          "image_url", "source_page_url", "source_title"]
# Columns import is allowed to write onto an existing row (never touches review state).
_PROVENANCE = ("query", "image_url", "source_page_url", "source_title",
               "target_class", "aircraft_type")


def _clean(v) -> str:
    """One record per line: collapse newlines/tabs in free-text fields so CSV diffs stay clean."""
    return "" if v is None else " ".join(str(v).split())


def export_sources(path: Path = SOURCES_CSV) -> int:
    """Write every candidate's provenance to a stable, diff-friendly CSV (sorted by sha256)."""
    init_db()
    with get_session() as session:
        rows = session.query(CandidateImage).order_by(CandidateImage.sha256).all()
        records = [{f: _clean(getattr(r, f)) for f in FIELDS} for r in rows]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    print(f"Exported provenance for {len(records)} images -> {path.name}")
    return len(records)


def import_sources(path: Path = SOURCES_CSV) -> int:
    """Rebuild provenance rows in candidates.db from the CSV (upsert by sha256).

    Safe on a fresh clone: creates the DB and only writes provenance columns. New rows land as
    'pending' with no local staging file (the staged bytes aren't committed); existing rows keep
    their review state and just get provenance filled in.
    """
    init_db()
    if not path.exists():
        print(f"No {path.name} to import.")
        return 0
    with path.open(newline="", encoding="utf-8") as fh:
        records = list(csv.DictReader(fh))

    added = updated = 0
    with get_session() as session:
        for rec in records:
            row = session.query(CandidateImage).filter_by(sha256=rec["sha256"]).one_or_none()
            if row is None:
                session.add(CandidateImage(
                    sha256=rec["sha256"], staging_path="", width=0, height=0, status=PENDING,
                    **{k: (rec.get(k) or None) for k in _PROVENANCE}))
                added += 1
            else:
                for k in _PROVENANCE:
                    if rec.get(k):
                        setattr(row, k, rec[k])
                updated += 1
    print(f"Imported provenance: {added} new, {updated} updated in candidates.db")
    return added + updated


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "export"
    if action == "export":
        export_sources()
    elif action == "import":
        import_sources()
    else:
        print(__doc__)
        sys.exit(2)
