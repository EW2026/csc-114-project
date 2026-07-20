"""Save the artifacts of the k-fold run that just finished into runs/, before the next one wipes them.

train.py deletes live_class_stats.csv and live_val_predictions.csv at the start of every run (fold 1).
A hyperparameter sweep is therefore one keystroke away from destroying the result it is being
compared against. This copies them out, tagged with the config that produced them.

    python archive_run.py convnext_b24_uf10

Writes:
    runs/<tag>_classstats.csv    per-class, per-epoch train/val (the overfitting signal)
    runs/<tag>_valpreds.csv      per-image predictions + FULL SOFTMAX (the ensembling input)
    runs/<tag>.log               the run log, including the config banner
"""
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
SRC = {"classstats.csv": HERE / "live_class_stats.csv",
       "valpreds.csv": HERE / "live_val_predictions.csv"}
LOG = HERE / "kfold_run.log"


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        print("existing runs:")
        for p in sorted(RUNS.glob("*_classstats.csv")):
            print(f"   {p.name[:-16]}")
        raise SystemExit(1)

    tag = sys.argv[1]
    RUNS.mkdir(exist_ok=True)
    for suffix, src in SRC.items():
        if not src.exists():
            print(f"  !! {src.name} missing -- did the run write it?")
            continue
        dst = RUNS / f"{tag}_{suffix}"
        if dst.exists() and "--force" not in sys.argv:
            print(f"  !! {dst.name} already exists. Pick another tag, or pass --force.")
            raise SystemExit(1)
        shutil.copy2(src, dst)
        print(f"  {dst.name}  ({dst.stat().st_size / 1e6:.1f} MB)")

    if LOG.exists():
        dst = RUNS / f"{tag}.log"
        shutil.copy2(LOG, dst)
        # The banner and the per-fold results are the only lines worth having; the log is mostly
        # progress bars, and it is ~1MB of them.
        raw = dst.read_bytes().replace(b"\x00", b"").decode("latin-1")
        clean = re.sub(r"\x1b\[[0-9;]*m", "", raw)
        keep = [ln for ln in clean.splitlines()
                if re.search(r"preprocessing:|config:|Fold \d+/\d+:|CV over|fold CV on", ln)]
        (RUNS / f"{tag}_summary.txt").write_text("\n".join(keep), encoding="utf-8")
        print(f"  {tag}.log + {tag}_summary.txt")
        for ln in keep:
            print(f"     | {ln.strip()}")


if __name__ == "__main__":
    main()
