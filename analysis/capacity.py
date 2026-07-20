"""Is the extra capacity of a bigger backbone BUYING anything, or just memorising harder?

This is the question the backbone swap has to answer, and accuracy alone cannot answer it. Two
models can post the same val accuracy for opposite reasons.

The diagnostic is the TRAIN/VAL GAP, read together with the train curve:

  train HIGH, val LOW, gap WIDE      -> memorising. Extra parameters made it worse. More data or
                                        more regularisation, NOT more capacity.
  train LOW, val LOW, gap NARROW     -> underfitting. It cannot even fit what it is shown. THIS is
                                        the regime where more capacity helps -- and it is the regime
                                        we were in before the 320px/LR fix (train 0.66!).
  train HIGH, val HIGHER than before -> the capacity is being converted into generalisation. The
                                        only outcome that justifies keeping the bigger backbone.

Incumbent, for reference: efficientnetv2b0 trains 4.45M params and hits train 0.974 / val 0.777 --
a 20-point gap. That is a model that has ALREADY memorised its training set. Adding parameters to a
model in that regime normally widens the gap rather than lifting val.

Usage:  python capacity.py <run1.csv> <label1> [<run2.csv> <label2> ...]
        (defaults to comparing the saved baselines against the live run)
"""

import sys as _sys
from pathlib import Path as _P
HOME = _P(__file__).resolve().parent.parent      # the repo root
RUNS_DIR = HOME / "runs"
OUT = _P(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
_sys.path.insert(0, str(HOME))

import csv, sys, collections
from pathlib import Path
import numpy as np

LIVE = HOME / "live_class_stats.csv"        # the run in progress (wiped at the start of the next)

# With no args: every archived run in runs/, plus whatever is running right now. Pairs of
# "<csv> <label>" override it, e.g.
#     python analysis/capacity.py runs/convnext_b24_uf25_classstats.csv "convnext uf25"
args = sys.argv[1:]
if args:
    RUNS = [(args[i + 1], args[i]) for i in range(0, len(args) - 1, 2)]
else:
    RUNS = [(p.name[:-16], str(p)) for p in sorted(RUNS_DIR.glob("*_classstats.csv"))]
    if LIVE.exists():
        RUNS.append(("LIVE (in progress)", str(LIVE)))


def curves(path):
    """per (fold, epoch): train acc, val acc, over all classes pooled."""
    try:
        rows = list(csv.DictReader(open(path)))
    except OSError:
        return None
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if r["val_loss"]:
            by[str(r["fold"])][int(r["epoch"])].append(r)
    out = {}
    for fold, eps in by.items():
        tr, va, vl = {}, {}, {}
        for e, rs in eps.items():
            if len(rs) < 8:
                continue
            ta = sum(int(r["train_actual"]) for r in rs)
            tc = sum(int(r["train_correct"]) for r in rs)
            aa = sum(int(r["val_actual"]) for r in rs)
            ac = sum(int(r["val_correct"]) for r in rs)
            if ta and aa:
                tr[e], va[e] = tc / ta, ac / aa
                vl[e] = float(np.mean([float(r["val_loss"]) for r in rs]))
        if len(tr) >= 12:
            out[fold] = (tr, va, vl)
    return out


print("CAPACITY / OVERFITTING\n")
print(f"{'run':22}{'fold':>5}{'best ep':>8}{'train':>8}{'val':>8}{'GAP':>8}{'peak train':>12}"
      f"{'verdict':>16}")
for label, path in RUNS:
    c = curves(path)
    if not c:
        print(f"{label:22}  (no data yet)")
        continue
    gaps, vals = [], []
    for fold in sorted(c, key=int):
        tr, va, vl = c[fold]
        best = min(vl, key=lambda e: vl[e])          # the epoch EarlyStopping restores
        gap = tr[best] - va[best]
        peak_train = max(tr.values())
        if peak_train > 0.97 and gap > 0.15:
            verdict = "MEMORISING"
        elif peak_train < 0.85:
            verdict = "underfitting"
        else:
            verdict = "ok"
        gaps.append(gap); vals.append(va[best])
        print(f"{label:22}{fold:>5}{best:>8}{tr[best]:>8.3f}{va[best]:>8.3f}{gap:>8.3f}"
              f"{peak_train:>12.3f}{verdict:>16}")
    if gaps:
        print(f"{'':22}{'MEAN':>5}{'':>8}{'':>8}{np.mean(vals):>8.3f}{np.mean(gaps):>8.3f}\n")

print("""
WHAT TO LOOK FOR IN THE CONVNEXT RUN
  gap WIDER than effnet, val FLAT   -> the extra parameters bought memorisation. Cap the unfreeze
                                       depth (JET_UNFREEZE=10 keeps plasticity at effnet's 4.45M).
  gap SIMILAR, val HIGHER           -> better FEATURES, not more capacity. Keep it.
  gap NARROWER, train BELOW 0.97    -> it is not even saturating -- there is room to unfreeze MORE
                                       (JET_UNFREEZE=20 -> 14.25M) if VRAM allows.
  peak train BELOW 0.85             -> underfitting: batch too small / LR too low / unfreeze too
                                       shallow. Do not read its val accuracy as a verdict on the
                                       backbone; it never got a fair run.
""")

