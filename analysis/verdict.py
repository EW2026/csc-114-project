"""THE FULL PICTURE on a run, POOLED OVER ALL FOLDS.

Every per-class number we have looked at so far came from ONE fold -- 30-60 images per class -- and
we measured that band directly: two IDENTICAL runs differ per class by 0.082 on average and up to
0.205. That is why the "F-16 is the irreducible class" finding evaporated on fold 2. Pooling all
four folds gives every image exactly one prediction (each image is held out in exactly one fold), so
class recalls rest on 130-240 images instead of 30-60 and the noise band shrinks by ~2x.

Answers, in order:
  1. OVERFITTING      -- train vs val, and is train saturated?
  2. COMPLEMENTARITY  -- does this model fix what the reference gets wrong? (per class, pooled)
  3. CEILING          -- what does the 2-model oracle buy, and what can NOTHING fix?
  4. AUX HEAD         -- do the errors violate aircraft STRUCTURE more than chance? If the structure
                         violation rate is the same as it was for efficientnet, the aux head has the
                         same nothing to grab onto and will be the same null result.
  5. HEADROOM         -- margins: calibration (cheap) vs features (expensive)

    python analysis/verdict.py <run_tag> [<reference_tag>]
"""

import sys as _sys
from pathlib import Path as _P
HOME = _P(__file__).resolve().parent.parent
RUNS_DIR = HOME / "runs"
OUT = _P(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
_sys.path.insert(0, str(HOME))

import csv, json, collections, itertools
import numpy as np

TAG = _sys.argv[1] if len(_sys.argv) > 1 else "convnext_b24_uf25"
REF = _sys.argv[2] if len(_sys.argv) > 2 else "effnet_b32_uf120_runB"

# Aircraft structure. Used ONLY to ask whether errors respect physical reality -- this is the same
# table the --attrs experiment used, and that experiment was a NULL result on efficientnet.
ENGINES = {"A10": 2, "F14": 2, "F15": 2, "F16": 1, "F18": 2, "F22": 2, "F35": 1, "F4": 2}
TAILS   = {"A10": 2, "F14": 2, "F15": 2, "F16": 1, "F18": 2, "F22": 2, "F35": 2, "F4": 1}


def load(tag):
    st, pr = RUNS_DIR / f"{tag}_classstats.csv", RUNS_DIR / f"{tag}_valpreds.csv"
    if not st.exists():
        st, pr = HOME / "live_class_stats.csv", HOME / "live_val_predictions.csv"
    ep = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in csv.DictReader(open(st)):
        if r["val_loss"]:
            ep[r["fold"]][int(r["epoch"])].append(r)
    best = {}
    for f, es in ep.items():
        es = {e: rs for e, rs in es.items() if len(rs) >= 8}
        if len(es) >= 12:
            best[f] = min(es, key=lambda e: np.mean([float(r["val_loss"]) for r in es[e]]))
    stats = {f: {r["aircraft_class"]: r for r in ep[f][b]} for f, b in best.items()}
    preds = {}
    if pr.exists():
        for r in csv.DictReader(open(pr)):
            if r["fold"] in best and int(r["epoch"]) == best[r["fold"]]:
                preds[r["filename"]] = r
    return stats, preds, best


st_a, pr_a, best_a = load(TAG)
st_b, pr_b, best_b = load(REF)
print("=" * 84)
print(f"FULL PICTURE: {TAG}    (reference: {REF})")
print(f"pooled over folds {sorted(best_a)} -- every image predicted exactly once")
print("=" * 84)

# ---- 1. OVERFITTING ---------------------------------------------------------------------------
print("\n[1] OVERFITTING")
tr = va = tc = vc = 0
for f, rows in st_a.items():
    for r in rows.values():
        tr += int(r["train_actual"]); tc += int(r["train_correct"])
        va += int(r["val_actual"]);   vc += int(r["val_correct"])
print(f"    pooled train {tc/tr:.3f}   pooled val {vc/va:.3f}   GAP {tc/tr - vc/va:.3f}")
print(f"    -> {'SATURATED: it fits the training set. Extra capacity has nothing left to do.' if tc/tr > 0.97 else 'NOT saturated: more capacity/LR may still help.'}")
print(f"    -> the {tc/tr - vc/va:.0%} gap is a GENERALISATION failure, not a fitting failure.")
print("       More data or better features close it; more parameters do not.")

# ---- 2 & 3. COMPLEMENTARITY + CEILING ---------------------------------------------------------
shared = sorted(set(pr_a) & set(pr_b))
if shared:
    by = collections.defaultdict(lambda: dict(n=0, both=0, resc=0, lose=0, bad=0))
    for f in shared:
        a, b = pr_a[f], pr_b[f]
        c = a["true"]
        ao, bo = a["pred"] == c, b["pred"] == c
        d = by[c]; d["n"] += 1
        d["both" if (ao and bo) else "resc" if ao else "lose" if bo else "bad"] += 1

    print(f"\n[2] COMPLEMENTARITY -- does it fix what {REF} gets wrong?   ({len(shared)} images)")
    print(f"    {'class':6}{'n':>5}{'ref':>8}{'this':>8} | {'RESCUE':>7}{'lose':>6}{'net':>6}"
          f"{'BOTH BAD':>10} | verdict")
    T = dict(n=0, both=0, resc=0, lose=0, bad=0)
    for c in sorted(by, key=lambda k: -(by[k]["resc"] - by[k]["lose"])):
        d = by[c]
        for k in T:
            T[k] += d[k]
        ref = (d["both"] + d["lose"]) / d["n"]
        cur = (d["both"] + d["resc"]) / d["n"]
        net = d["resc"] - d["lose"]
        v = ("FIXES the reference" if net >= 4 else "HURTS the reference" if net <= -4
             else "neutral")
        print(f"    {c:6}{d['n']:>5}{ref:>8.3f}{cur:>8.3f} | {d['resc']:>7}{d['lose']:>6}{net:>+6}"
              f"{d['bad']:>10} | {v}")
    n = T["n"]
    print(f"    {'ALL':6}{n:>5}{(T['both']+T['lose'])/n:>8.3f}{(T['both']+T['resc'])/n:>8.3f} | "
          f"{T['resc']:>7}{T['lose']:>6}{T['resc']-T['lose']:>+6}{T['bad']:>10} |")

    print(f"\n[3] CEILING")
    print(f"    reference alone      {(T['both']+T['lose'])/n:.3f}")
    print(f"    this model alone     {(T['both']+T['resc'])/n:.3f}")
    print(f"    2-model ORACLE       {1 - T['bad']/n:.3f}   (if a perfect judge always picked the right model)")
    print(f"    NEITHER can do       {T['bad']} images ({100*T['bad']/n:.1f}%) -- ensembling CANNOT touch these.")
    print(f"    -> realistic softmax-average lands between {(T['both']+T['resc'])/n:.3f} and "
          f"{1 - T['bad']/n:.3f}; typically 1/3-1/2 of the gap = "
          f"~{(T['both']+T['resc'])/n + 0.4*((1-T['bad']/n) - (T['both']+T['resc'])/n):.3f}")

    # ---- 4. AUX HEAD --------------------------------------------------------------------------
    print(f"\n[4] WOULD THE AUX HEAD HELP THIS BACKBONE?")
    print("    The aux head teaches STRUCTURE (engine count, tail count). It only has something to")
    print("    teach if the errors VIOLATE structure more than random guessing would.")
    err = [f for f in shared if pr_a[f]["true"] != pr_a[f]["pred"]]
    for name, table in (("engine count", ENGINES), ("tail count", TAILS)):
        viol = sum(1 for f in err if table[pr_a[f]["true"]] != table[pr_a[f]["pred"]])
        # chance rate: if the model picked a wrong class at random (weighted by class frequency),
        # how often would it break this attribute?
        freq = collections.Counter(pr_a[f]["true"] for f in shared)
        tot = sum(freq.values())
        chance = 0.0
        for f in err:
            t = pr_a[f]["true"]
            others = {c: n_ for c, n_ in freq.items() if c != t}
            m = sum(others.values())
            chance += sum(n_ for c, n_ in others.items() if table[c] != table[t]) / m
        chance /= max(len(err), 1)
        rate = viol / max(len(err), 1)
        print(f"      {name:14} errors that break it: {100*rate:5.1f}%   "
              f"random-guess rate: {100*chance:5.1f}%   "
              f"{'MODEL IS WORSE THAN CHANCE -- structure is genuinely being ignored'
                 if rate > chance + 0.05 else
                 'no worse than chance -- the aux head has NOTHING to correct'}")

    # ---- 5. HEADROOM -------------------------------------------------------------------------
    print(f"\n[5] HEADROOM -- how are the {len(err)} errors lost?")
    m = np.array([float(pr_a[f]["margin"]) for f in err])
    for lo, hi, nm, fix in [(0, .05, "photo finish", "calibration/ensembling -- CHEAP"),
                            (.05, .15, "close", "calibration/ensembling"),
                            (.15, .40, "clear", "features"),
                            (.40, 2, "not close", "features/data -- EXPENSIVE")]:
        k = int(((m >= lo) & (m < hi)).sum())
        print(f"      {nm:14} {k:4}  {100*k/len(m):5.1f}%   {fix}")
    cheap = int((m < 0.15).sum())
    print(f"    -> only {cheap} errors ({100*cheap/n:.1f} pts of accuracy) are close enough for")
    print(f"       calibration to flip. The other {len(err)-cheap} are confident, wrong, and need")
    print(f"       better features or better data.")
