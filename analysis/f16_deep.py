"""WHY does the F-16 fail -- in BOTH backbones?

F-16 is the only class where the two architectures fail TOGETHER (11 of 55 images, fold 1). That is
the irreducible core: ensembling cannot touch it. Everything else about the F-16 is fixable by
voting; those 11 are not.

Two architectures with completely different inductive biases (3x3 kernels + squeeze-excitation vs
7x7 depthwise + patchify stem) agreeing on a wrong answer means the failure is NOT an architectural
quirk. It is in the DATA or in the class geometry.

Splits the F-16s three ways and renders each, with what each model said and how confidently:
   BOTH WRONG   -- the core. What do these images have in common?
   ONLY EFFNET  -- convnext saves these (ensemble upside)
   ONLY CONVNEXT-- effnet saves these (ensemble downside)
"""

import sys as _sys
from pathlib import Path as _P
HOME = _P(__file__).resolve().parent.parent      # the repo root
RUNS = HOME / "runs"
OUT = _P(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
_sys.path.insert(0, str(HOME))

import os, sys, csv, collections, importlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

RUNS = HOME / "runs"
FOLD = "1"
CLS = sys.argv[1] if len(sys.argv) > 1 else "F16"


def best_ep(stats, fold):
    ep = collections.defaultdict(list)
    for r in csv.DictReader(open(stats)):
        if str(r["fold"]) == str(fold) and r["val_loss"]:
            ep[int(r["epoch"])].append(float(r["val_loss"]))
    ep = {e: v for e, v in ep.items() if len(v) >= 8}
    return min(ep, key=lambda e: np.mean(ep[e]))


def preds(pcsv, stats, fold):
    b = best_ep(stats, fold)
    return {r["filename"]: r for r in csv.DictReader(open(pcsv))
            if r["fold"] == str(fold) and int(r["epoch"]) == b}


cnx = preds(HOME / "live_val_predictions.csv", HOME / "live_class_stats.csv", FOLD)
eff = preds(RUNS / "effnet_b32_uf120_runB_valpreds.csv",
            RUNS / "effnet_b32_uf120_runB_classstats.csv", FOLD)
shared = [f for f in set(cnx) & set(eff) if cnx[f]["true"] == CLS]

both, only_e, only_c, ok = [], [], [], []
for f in shared:
    co = cnx[f]["pred"] == CLS
    eo = eff[f]["pred"] == CLS
    (ok if (co and eo) else both if not (co or eo) else only_e if co else only_c).append(f)

print(f"FOLD {FOLD}, class {CLS}: {len(shared)} images")
print(f"  both right     {len(ok):3}")
print(f"  BOTH WRONG     {len(both):3}   <- the irreducible core")
print(f"  only effnet wrong (convnext saves)   {len(only_e):3}")
print(f"  only convnext wrong (effnet saves)   {len(only_c):3}\n")

box = {r["filename"]: r for r in csv.DictReader(open(HOME / "jet_boxes.csv")) if r["x0"]}
def jf(f):
    r = box.get(f)
    return None if not r else ((float(r["x1"])-float(r["x0"]))*(float(r["y1"])-float(r["y0"]))
                               / (int(r["W"])*int(r["H"])))

print("BOTH WRONG -- what did each model call it?")
print(f"  {'effnet':>8}{'m':>6}   {'convnext':>9}{'m':>6}{'jet%':>7}  {'AGREE?':>7}  file")
agree = 0
for f in sorted(both, key=lambda x: -float(cnx[x]["margin"])):
    e, c = eff[f], cnx[f]
    same = e["pred"] == c["pred"]
    agree += same
    j = jf(f)
    print(f"  {e['pred']:>8}{float(e['margin']):>6.2f}   {c['pred']:>9}{float(c['margin']):>6.2f}"
          f"{(100*j if j else 0):>6.0f}%  {'SAME' if same else 'differ':>7}  {f[:36]}")
print(f"\n  the two architectures picked the SAME wrong class on {agree}/{len(both)} of them")
if both:
    conf = collections.Counter(cnx[f]["pred"] for f in both)
    conf_e = collections.Counter(eff[f]["pred"] for f in both)
    print(f"  convnext sends them to: {dict(conf)}")
    print(f"  effnet   sends them to: {dict(conf_e)}")
    jm = [jf(f) for f in both if jf(f)]
    jok = [jf(f) for f in ok if jf(f)]
    print(f"\n  jet fills frame: BOTH-WRONG {100*np.mean(jm):.0f}%   BOTH-RIGHT {100*np.mean(jok):.0f}%")

# ---- montage ----------------------------------------------------------------------------------
os.environ["JET_CROP"] = "0"
import common
importlib.reload(common)
index = {p.name: p for p in (HOME / "data").rglob("*.*")}
groups = [("BOTH WRONG", both), ("convnext SAVES", only_e), ("effnet SAVES", only_c)]
C = 230
rows = max(len(g) for _, g in groups)
cols = sum(1 for _, g in groups if g)
sheet = Image.new("RGB", (C * 3, (C + 34) * min(rows, 6) + 24), "white")
d = ImageDraw.Draw(sheet)
for gi, (name, files) in enumerate(groups):
    d.text((gi * C + 4, 4), name, fill="black")
    for i, f in enumerate(sorted(files, key=lambda x: -float(cnx[x]["margin"]))[:6]):
        p = index.get(f)
        if not p:
            continue
        y = 24 + i * (C + 34)
        sheet.paste(common.letterbox_resize(Image.open(p).convert("RGB"), C), (gi * C, y))
        e, c = eff[f], cnx[f]
        d.text((gi * C + 4, y + C + 3), f"eff->{e['pred']} {float(e['margin']):.2f}", fill="black")
        d.text((gi * C + 4, y + C + 16), f"cnx->{c['pred']} {float(c['margin']):.2f}", fill="black")
o = OUT / f"{CLS}_deep.png"
sheet.save(o)
print(f"\n-> {o}")

