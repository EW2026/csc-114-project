"""FULL per-fold report. One command, same sections every time, so folds are comparable.

    python fold_report.py <fold> [--ref runs/<tag>]      # ref = the model to compare against

Sections:
  0. HARDWARE      temp / VRAM / power against limits (is the run even trustworthy?)
  1. LOSS vs ACC   the two curves, the best epoch, and WHERE they diverge (overfitting onset)
  2. CLASS DATA    per-class recall, train/val gap, claims ratio, confusion
  3. PROBLEM IMAGES the errors ranked by margin, with jet size, + montage
  4. DIVERSITY     error overlap vs the reference model = the ensemble value

Why margin and not just counts: 'lost by a hair' is a calibration problem, 'lost by a mile' is a
feature problem, and they have opposite fixes. Counts cannot tell them apart.
"""

import sys as _sys
from pathlib import Path as _P
HOME = _P(__file__).resolve().parent.parent      # the repo root
RUNS = HOME / "runs"
OUT = _P(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
_sys.path.insert(0, str(HOME))

import os, sys, csv, json, subprocess, collections, importlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

RUNS = HOME / "runs"

FOLD = sys.argv[1] if len(sys.argv) > 1 else "1"
REF = "effnet_b32_uf120_runB"
if "--ref" in sys.argv:
    REF = sys.argv[sys.argv.index("--ref") + 1]


REF_STATS, REF_PRED = RUNS / f"{REF}_classstats.csv", RUNS / f"{REF}_valpreds.csv"

# LIMITS. Exceeding these does not just risk a crash -- a thermally throttled GPU produces a run
# whose timings mean nothing, and an OOM three folds in costs the whole thing.
TEMP_LIMIT, VRAM_LIMIT_PCT = 83, 90

print("=" * 78)
print(f"FOLD {FOLD} REPORT   (reference: {REF})")
print("=" * 78)

# ---- 0. HARDWARE ------------------------------------------------------------------------------
print("\n[0] HARDWARE")
try:
    q = ("temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,clocks.sm,"
         "clocks_throttle_reasons.hw_thermal_slowdown")
    out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip().split(", ")
    temp, util, used, total, power, clk = (float(out[i]) for i in range(6))
    pct = 100 * used / total
    print(f"    temp   {temp:5.0f} C   / {TEMP_LIMIT} limit    "
          f"{'OK' if temp < TEMP_LIMIT else '*** THROTTLING RISK ***'}")
    print(f"    VRAM   {used:5.0f} / {total:.0f} MiB ({pct:.0f}%)   "
          f"{'OK' if pct < VRAM_LIMIT_PCT else '*** OOM RISK ***'}")
    print(f"    util   {util:5.0f} %   power {power:.0f} W   clocks {clk:.0f} MHz")
    if util < 80:
        print("    NOTE: GPU under 80% -- data loading may be the bottleneck, not compute")
except Exception as exc:
    print(f"    (nvidia-smi unavailable: {exc})")

# ---- helpers ----------------------------------------------------------------------------------
def fold_rows(stats, fold):
    ep = collections.defaultdict(list)
    for r in csv.DictReader(open(stats)):
        if str(r["fold"]) == str(fold) and r["val_loss"]:
            ep[int(r["epoch"])].append(r)
    return {e: rs for e, rs in ep.items() if len(rs) >= 8}


def agg(rs):
    ta = sum(int(r["train_actual"]) for r in rs); tc = sum(int(r["train_correct"]) for r in rs)
    va = sum(int(r["val_actual"]) for r in rs);   vc = sum(int(r["val_correct"]) for r in rs)
    vl = float(np.mean([float(r["val_loss"]) for r in rs]))
    tl = float(np.mean([float(r["train_loss"]) for r in rs])) if rs[0].get("train_loss") else float("nan")
    return tc / max(ta, 1), vc / max(va, 1), tl, vl


eps = fold_rows(LIVE_STATS, FOLD)
if not eps:
    print(f"\n  fold {FOLD} has no completed epochs yet.")
    raise SystemExit

best = min(eps, key=lambda e: np.mean([float(r["val_loss"]) for r in eps[e]]))

# ---- 1. LOSS vs ACCURACY ----------------------------------------------------------------------
print(f"\n[1] LOSS vs ACCURACY   ({len(eps)} epochs, best = {best} by val_loss)")
print(f"    {'epoch':>6}{'train acc':>11}{'val acc':>9}{'val loss':>10}{'gap':>8}")
order = sorted(eps)
for e in order:
    if e in (order[0], best, order[-1]) or e % max(1, len(order) // 8) == 0:
        tr, va, _, vl = agg(eps[e])
        mark = "  <- best" if e == best else ""
        print(f"    {e:>6}{tr:>11.3f}{va:>9.3f}{vl:>10.3f}{tr-va:>8.3f}{mark}")

tr_b, va_b, _, vl_b = agg(eps[best])
peak_train = max(agg(eps[e])[0] for e in eps)
peak_val = max(agg(eps[e])[1] for e in eps)
# overfitting onset: the first epoch after which val_loss never improves again
vls = {e: agg(eps[e])[3] for e in eps}
onset = next((e for e in order if all(vls[f] >= vls[e] for f in order if f > e)), order[-1])
print(f"\n    best epoch {best}:  train {tr_b:.3f}  val {va_b:.3f}  GAP {tr_b-va_b:.3f}  loss {vl_b:.3f}")
print(f"    peak train {peak_train:.3f}   peak val {peak_val:.3f}")
print(f"    val_loss stopped improving at epoch {onset}; {len(order)-order.index(onset)-1} "
      f"epochs of pure overfitting followed")
verdict = ("UNDERFITTING -- cannot fit the train set; more capacity/LR is indicated"
           if peak_train < 0.97 else
           "MEMORISING -- train is saturated; more capacity will NOT help"
           if tr_b - va_b > 0.15 else "healthy")
print(f"    VERDICT: {verdict}")

# ---- 2. CLASS DATA ----------------------------------------------------------------------------
print(f"\n[2] CLASS DATA (at best epoch {best})")
rows = {r["aircraft_class"]: r for r in eps[best]}
print(f"    {'class':6}{'n':>4}{'val rec':>9}{'train':>8}{'gap':>7}{'claims':>8}  top confusions")
for c in sorted(rows, key=lambda k: int(rows[k]["val_correct"]) / max(int(rows[k]["val_actual"]), 1)):
    r = rows[c]
    va, vc, vp = int(r["val_actual"]), int(r["val_correct"]), int(r["val_predicted"])
    ta, tc = int(r["train_actual"]), int(r["train_correct"])
    rec, trn, cl = vc / max(va, 1), tc / max(ta, 1), vp / max(va, 1)
    conf = json.loads(r["val_confusion"] or "{}")
    top = sorted(((k, v) for k, v in conf.items() if k != c), key=lambda kv: -kv[1])[:3]
    flag = " OVER" if cl > 1.15 else " starved" if cl < 0.85 else ""
    print(f"    {c:6}{va:>4}{rec:>9.3f}{trn:>8.3f}{trn-rec:>7.3f}{cl:>8.2f}{flag}  "
          + ", ".join(f"{k} x{v}" for k, v in top))

# ---- 3 & 4. PREDICTIONS -----------------------------------------------------------------------
def preds(pcsv, stats, fold):
    e = fold_rows(stats, fold)
    if not e:
        return {}
    b = min(e, key=lambda k: np.mean([float(r["val_loss"]) for r in e[k]]))
    return {r["filename"]: r for r in csv.DictReader(open(pcsv))
            if r["fold"] == str(fold) and int(r["epoch"]) == b}


cur = preds(LIVE_PRED, LIVE_STATS, FOLD)
ref = preds(REF_PRED, REF_STATS, FOLD) if REF_PRED.exists() else {}

box_of = {r["filename"]: r for r in csv.DictReader(open(HOME / "jet_boxes.csv")) if r["x0"]}
def jet_frac(fn):
    r = box_of.get(fn)
    return None if not r else ((float(r["x1"])-float(r["x0"])) * (float(r["y1"])-float(r["y0"]))
                               / (int(r["W"]) * int(r["H"])))

if cur:
    err = {f: r for f, r in cur.items() if r["true"] != r["pred"]}
    m = np.array([float(r["margin"]) for r in err.values()])
    print(f"\n[3] PROBLEM IMAGES   ({len(err)} errors / {len(cur)} images)")
    print("    how badly they are lost (margin = p_pred - p_true):")
    for lo, hi, nm in [(0, .05, "photo finish (calibration)"), (.05, .15, "close"),
                       (.15, .40, "clear"), (.40, 2, "not close (features)")]:
        n = int(((m >= lo) & (m < hi)).sum())
        print(f"      {nm:28} {n:3}  {100*n/max(len(m),1):5.1f}%")
    print(f"      median margin {np.median(m):.3f}")

    worst = sorted(err.items(), key=lambda kv: -float(kv[1]["margin"]))[:12]
    print(f"\n    worst 12:")
    print(f"      {'true':5}{'pred':>6}{'margin':>8}{'jet%':>7}  {'ref got it':>11}  file")
    for f, r in worst:
        jf = jet_frac(f)
        got = ("RIGHT" if ref[f]["true"] == ref[f]["pred"] else "also wrong") if f in ref else "-"
        print(f"      {r['true']:5}{r['pred']:>6}{float(r['margin']):>8.2f}"
              f"{(100*jf if jf else 0):>6.0f}%  {got:>11}  {f[:34]}")

    os.environ["JET_CROP"] = "0"
    import common
    importlib.reload(common)
    index = {p.name: p for p in (HOME / "data").rglob("*.*")}
    C = 240
    sh = Image.new("RGB", (C * 4, (C + 30) * 3), "white")
    d = ImageDraw.Draw(sh)
    for i, (f, r) in enumerate(worst):
        p = index.get(f)
        if not p:
            continue
        x, y = (i % 4) * C, (i // 4) * (C + 30)
        sh.paste(common.letterbox_resize(Image.open(p).convert("RGB"), C), (x, y))
        jf = jet_frac(f)
        got = ("ref RIGHT" if ref[f]["true"] == ref[f]["pred"] else "ref also wrong") if f in ref else ""
        d.text((x+4, y+C+4), f"{r['true']}->{r['pred']} m={float(r['margin']):.2f}"
                             f" jet={100*jf:.0f}%" if jf else f"{r['true']}->{r['pred']}", fill="black")
        d.text((x+4, y+C+16), got, fill="black")
    o = OUT / f"fold{FOLD}_problems.png"
    sh.save(o)
    print(f"\n    montage -> {o}")

if ref and cur:
    shared = set(cur) & set(ref)
    cw = {f for f in shared if cur[f]["true"] != cur[f]["pred"]}
    rw = {f for f in shared if ref[f]["true"] != ref[f]["pred"]}
    print(f"\n[4] ENSEMBLE DIVERSITY vs {REF}   ({len(shared)} shared images)")
    print(f"    this model wrong on {len(cw):3}   ({1-len(cw)/len(shared):.3f})")
    print(f"    reference  wrong on {len(rw):3}   ({1-len(rw)/len(shared):.3f})")
    print(f"    wrong in BOTH       {len(cw & rw):3}")
    print(f"    wrong in only one   {len(cw ^ rw):3}  ({100*len(cw ^ rw)/max(len(cw | rw),1):.0f}% of errors)")
    print(f"    -> 2-model ORACLE   {1 - len(cw & rw)/len(shared):.3f}")
    print(f"    -> this model RESCUES {len(rw - cw)} images the reference got wrong")

