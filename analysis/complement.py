"""PER CLASS: does convnext fix the images efficientnet gets wrong -- or fail on the same ones?

Recall deltas are the wrong instrument: per-class recall on a single fold swings +/-8 images between
two IDENTICAL runs, so "convnext is better at F-15" from one fold is usually noise.

The right instrument is the IMAGE SETS. For each class:
    RESCUE   efficientnet wrong, convnext RIGHT   -> what the ensemble can win
    LOSE     efficientnet right, convnext wrong   -> what it can cost
    BOTH     both wrong                            -> the irreducible core
A class where RESCUE is large and BOTH is small is where the ensemble earns its keep. A class where
BOTH dominates is a class no amount of ensembling fixes -- that needs data or features.
"""
import csv, collections, sys
from pathlib import Path
import numpy as np

HOME = Path(r"c:\Users\evanw\Documents\GitHub\csc-114-project")
RUNS = HOME / "runs"
FOLD = sys.argv[1] if len(sys.argv) > 1 else "1"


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
shared = sorted(set(cnx) & set(eff))
print(f"FOLD {FOLD}: {len(shared)} images scored by both models\n")

by = collections.defaultdict(lambda: dict(n=0, both_ok=0, rescue=0, lose=0, both_bad=0))
for f in shared:
    c, e = cnx[f], eff[f]
    cls = c["true"]
    co = c["true"] == c["pred"]
    eo = e["true"] == e["pred"]
    d = by[cls]
    d["n"] += 1
    if co and eo:
        d["both_ok"] += 1
    elif co and not eo:
        d["rescue"] += 1
    elif eo and not co:
        d["lose"] += 1
    else:
        d["both_bad"] += 1

print("=" * 88)
print("PER-CLASS COMPLEMENTARITY  (convnext_uf25 vs efficientnet, same images)")
print("=" * 88)
print(f"{'class':6}{'n':>4}{'eff rec':>9}{'cnx rec':>9} | {'both ok':>8}{'RESCUE':>8}{'lose':>7}"
      f"{'BOTH BAD':>10} | {'oracle':>8}  verdict")
tot = dict(n=0, both_ok=0, rescue=0, lose=0, both_bad=0)
for cls in sorted(by, key=lambda c: -by[c]["rescue"]):
    d = by[cls]
    for k in tot:
        tot[k] += d[k]
    eff_rec = (d["both_ok"] + d["lose"]) / d["n"]
    cnx_rec = (d["both_ok"] + d["rescue"]) / d["n"]
    oracle = (d["both_ok"] + d["rescue"] + d["lose"]) / d["n"]
    if d["rescue"] > d["lose"] + 2:
        v = "convnext FIXES effnet here"
    elif d["lose"] > d["rescue"] + 2:
        v = "convnext HURTS here"
    elif d["both_bad"] > d["n"] * 0.2:
        v = "both stuck -- needs data"
    else:
        v = "-"
    print(f"{cls:6}{d['n']:>4}{eff_rec:>9.3f}{cnx_rec:>9.3f} | {d['both_ok']:>8}{d['rescue']:>8}"
          f"{d['lose']:>7}{d['both_bad']:>10} | {oracle:>8.3f}  {v}")

n = tot["n"]
print("-" * 88)
print(f"{'ALL':6}{n:>4}{(tot['both_ok']+tot['lose'])/n:>9.3f}{(tot['both_ok']+tot['rescue'])/n:>9.3f}"
      f" | {tot['both_ok']:>8}{tot['rescue']:>8}{tot['lose']:>7}{tot['both_bad']:>10} | "
      f"{(n-tot['both_bad'])/n:>8.3f}")

print(f"""
READING IT
  RESCUE  = images efficientnet gets WRONG and convnext gets RIGHT. This is the ensemble's upside.
  LOSE    = the reverse. Averaging softmax can turn these into errors if convnext is confident.
  BOTH BAD= neither model can do it. Ensembling CANNOT touch these. {tot['both_bad']} images
            ({100*tot['both_bad']/n:.1f}%) -- this is the real ceiling, and only data or better
            features move it.

  net swing available: +{tot['rescue']} rescued, -{tot['lose']} at risk
""")
