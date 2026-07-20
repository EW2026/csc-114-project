"""F-16 and F-18 side by side across BOTH backbones, POOLED over all four folds.

Why pooled: the single-fold version of this analysis produced a confident, detailed, WRONG story
(fold 1 said F-16 was the irreducible class; fold 3 said convnext was the BEST model at F-16). With
all four folds every image is predicted exactly once, so these sets are the real ones.

F-18 -- convnext loses 40 images efficientnet gets right. That is its single biggest deficit and the
        only per-class weakness that replicated in every fold. What ARE those 40?
F-16 -- 25 images neither model can do: the largest both-bad class. That is the hard floor.

Renders three groups per class:
  CONVNEXT ONLY WRONG   (effnet right)  -- convnext's specific blind spot
  EFFNET ONLY WRONG     (convnext right)-- what convnext buys us
  BOTH WRONG                            -- the floor; no ensemble touches these
"""

import sys as _sys
from pathlib import Path as _P
HOME = _P(__file__).resolve().parent.parent
RUNS_DIR = HOME / "runs"
OUT = _P(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
_sys.path.insert(0, str(HOME))

import os, csv, collections
os.environ.setdefault("JET_CROP", "0")
import numpy as np
from PIL import Image, ImageDraw
import common

A_TAG = _sys.argv[1] if len(_sys.argv) > 1 else "convnext_b24_uf25"
B_TAG = _sys.argv[2] if len(_sys.argv) > 2 else "effnet_b32_uf120_runB"


def load(tag):
    st, pr = RUNS_DIR / f"{tag}_classstats.csv", RUNS_DIR / f"{tag}_valpreds.csv"
    ep = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in csv.DictReader(open(st)):
        if r["val_loss"]:
            ep[r["fold"]][int(r["epoch"])].append(r)
    best = {}
    for f, es in ep.items():
        es = {e: rs for e, rs in es.items() if len(rs) >= 8}
        if len(es) >= 12:
            best[f] = min(es, key=lambda e: np.mean([float(r["val_loss"]) for r in es[e]]))
    return {r["filename"]: r for r in csv.DictReader(open(pr))
            if r["fold"] in best and int(r["epoch"]) == best[r["fold"]]}


A, B = load(A_TAG), load(B_TAG)
shared = sorted(set(A) & set(B))
boxes = {r["filename"]: r for r in csv.DictReader(open(HOME / "jet_boxes.csv")) if r["x0"]}
index = {p.name: p for p in (HOME / "data").rglob("*.*")
         if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")}


def jetfrac(fn):
    r = boxes.get(fn)
    return None if not r else ((float(r["x1"]) - float(r["x0"])) * (float(r["y1"]) - float(r["y0"]))
                               / (int(r["W"]) * int(r["H"])))


for CLS in ("F18", "F16"):
    imgs = [f for f in shared if A[f]["true"] == CLS]
    a_bad = {f for f in imgs if A[f]["pred"] != CLS}
    b_bad = {f for f in imgs if B[f]["pred"] != CLS}
    groups = [("CONVNEXT only wrong", sorted(a_bad - b_bad, key=lambda f: -float(A[f]["margin"]))),
              ("EFFNET only wrong", sorted(b_bad - a_bad, key=lambda f: -float(B[f]["margin"]))),
              ("BOTH wrong", sorted(a_bad & b_bad, key=lambda f: -float(A[f]["margin"])))]

    print("=" * 84)
    print(f"{CLS}   ({len(imgs)} images pooled over all folds)")
    print(f"   convnext wrong on {len(a_bad)}   effnet wrong on {len(b_bad)}   both {len(a_bad & b_bad)}")
    print("=" * 84)
    for name, files in groups:
        if not files:
            continue
        jf = [x for f in files if (x := jetfrac(f)) is not None]
        # where do the errors GO?
        dest = collections.Counter((A if "CONVNEXT" in name or "BOTH" in name else B)[f]["pred"]
                                   for f in files)
        print(f"\n  {name}: {len(files)}")
        print(f"    jet fills frame: mean {100*np.mean(jf):.0f}%" if jf else "")
        print(f"    goes to: {dict(dest.most_common(4))}")
        if "BOTH" in name:
            agree = sum(1 for f in files if A[f]["pred"] == B[f]["pred"])
            print(f"    the two architectures pick the SAME wrong class on {agree}/{len(files)}"
                  f"  ({'a shared lookalike' if agree > len(files)*0.5 else 'NO shared lookalike -- they just have no concept of it'})")

    # ---- montage ------------------------------------------------------------------------------
    C, ROWS = 210, 5
    sheet = Image.new("RGB", (C * 3, (C + 32) * ROWS + 22), "white")
    d = ImageDraw.Draw(sheet)
    for gi, (name, files) in enumerate(groups):
        d.text((gi * C + 4, 4), f"{name} ({len(files)})", fill="black")
        for i, f in enumerate(files[:ROWS]):
            p = index.get(f)
            if not p:
                continue
            y = 22 + i * (C + 32)
            sheet.paste(common.letterbox_resize(Image.open(p).convert("RGB"), C), (gi * C, y))
            jf = jetfrac(f)
            d.text((gi * C + 4, y + C + 2),
                   f"cnx->{A[f]['pred']} {float(A[f]['margin']):.2f}", fill="black")
            d.text((gi * C + 4, y + C + 15),
                   f"eff->{B[f]['pred']} {float(B[f]['margin']):.2f}"
                   + (f"   jet {100*jf:.0f}%" if jf else "   NO BOX"), fill="black")
    o = OUT / f"{CLS}_backbones.png"
    sheet.save(o)
    print(f"\n  -> {o}\n")
