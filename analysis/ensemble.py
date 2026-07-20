"""Score an ENSEMBLE of runs, offline, from the saved softmax CSVs. No GPU, no retraining.

Each k-fold run writes one row per val image per epoch with the FULL 8-way softmax. Every image is
held out in exactly one fold, so taking each fold's best epoch gives one probability vector per
image per run -- and the runs used the same SEED, hence the same folds, hence the same images.
Combining them is then a join, not a training job.

    python analysis/ensemble.py <tag1> <tag2> [<tag3> ...]

Reports, for every combination of the given runs:
    MEAN      average the probability vectors. The standard ensemble. Confidence-weighted, so a
              model that is confidently right can outvote one that is confidently wrong.
    VOTE      plurality of argmax, ties broken by summed probability. Ignores confidence.
    ORACLE    right if ANY member is right. NOT achievable -- it is the ceiling, and the gap between
              MEAN and ORACLE is what a better combiner could theoretically still win.

WHY THIS IS THE PLAY: efficientnet and convnext both score ~0.84 but fail on largely DIFFERENT
images -- pooled over 1462 images only 117 (8.0%) are wrong in both. The oracle is 0.920.
"""

import sys as _sys
from pathlib import Path as _P
HOME = _P(__file__).resolve().parent.parent
RUNS_DIR = HOME / "runs"
OUT = _P(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
_sys.path.insert(0, str(HOME))

import csv, collections, itertools
import numpy as np

TAGS = _sys.argv[1:] or ["convnext_b24_uf25", "effnet_b32_uf120_runB"]


def load(tag):
    """filename -> (true_class, softmax vector), taken at each fold's best epoch."""
    st, pr = RUNS_DIR / f"{tag}_classstats.csv", RUNS_DIR / f"{tag}_valpreds.csv"
    if not st.exists():
        st, pr = HOME / "live_class_stats.csv", HOME / "live_val_predictions.csv"
    ep = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in csv.DictReader(open(st)):
        if r["val_loss"]:
            ep[r["fold"]][int(r["epoch"])].append(float(r["val_loss"]))
    best = {}
    for f, es in ep.items():
        es = {e: v for e, v in es.items() if len(v) >= 8}
        if len(es) >= 12:
            best[f] = min(es, key=lambda e: np.mean(es[e]))

    rows = list(csv.DictReader(open(pr)))
    cols = [c for c in rows[0] if c.startswith("p_") and c not in ("p_true", "p_pred")]
    if not cols:
        return None, None, None            # an old run with no full softmax -- cannot be ensembled
    classes = [c[2:] for c in cols]
    out = {}
    for r in rows:
        if r["fold"] in best and int(r["epoch"]) == best[r["fold"]]:
            out[r["filename"]] = (r["true"], np.array([float(r[c]) for c in cols]))
    return out, classes, sorted(best)


runs, classes = {}, None
for t in TAGS:
    d, cls, folds = load(t)
    if d is None:
        print(f"  !! {t}: no full softmax columns (run predates the logging change) -- SKIPPED")
        continue
    runs[t] = d
    classes = classes or cls
    acc = np.mean([classes[int(np.argmax(v))] == y for y, v in d.values()])
    print(f"  {t:34} {len(d):5} images, folds {folds}, solo accuracy {acc:.4f}")

if len(runs) < 2:
    print("\nNeed at least 2 runs WITH full softmax to ensemble. "
          "Re-run any older config to regenerate it.")
    raise SystemExit

common = set.intersection(*(set(d) for d in runs.values()))
print(f"\n{len(common)} images scored by all {len(runs)} runs\n")

print("=" * 78)
print(f"{'members':44}{'MEAN':>9}{'VOTE':>8}{'ORACLE':>9}")
print("=" * 78)
results = []
for k in range(2, len(runs) + 1):
    for combo in itertools.combinations(runs, k):
        P = [np.stack([runs[t][f][1] for t in combo]) for f in sorted(common)]
        y = [runs[combo[0]][f][0] for f in sorted(common)]
        mean = np.mean([classes[int(np.argmax(p.mean(0)))] == t for p, t in zip(P, y)])
        vote = []
        for p, t in zip(P, y):
            picks = collections.Counter(classes[int(np.argmax(row))] for row in p)
            top = max(picks.values())
            tied = [c for c, n in picks.items() if n == top]
            if len(tied) > 1:                      # tie -> break by summed probability
                tied.sort(key=lambda c: -p[:, classes.index(c)].sum())
            vote.append(tied[0] == t)
        vote = np.mean(vote)
        orac = np.mean([any(classes[int(np.argmax(row))] == t for row in p) for p, t in zip(P, y)])
        label = " + ".join(c.replace("_b32_uf120", "").replace("_b24_uf25", "") for c in combo)
        print(f"{label[:43]:44}{mean:>9.4f}{vote:>8.4f}{orac:>9.4f}")
        results.append((mean, combo))

best_mean, best_combo = max(results)
solo = max(np.mean([classes[int(np.argmax(v))] == y for y, v in runs[t].values()]) for t in runs)
print("=" * 78)
print(f"\nbest single model : {solo:.4f}")
print(f"best ENSEMBLE     : {best_mean:.4f}   ({' + '.join(best_combo)})")
print(f"gain              : {100*(best_mean - solo):+.2f} points")
print(f"85% target        : {'CLEARED' if best_mean >= 0.85 else f'short by {100*(0.85-best_mean):.1f} points'}")

# per class, for the winning ensemble
P = {f: np.mean([runs[t][f][1] for t in best_combo], axis=0) for f in common}
by = collections.defaultdict(lambda: [0, 0])
for f in common:
    y = runs[best_combo[0]][f][0]
    by[y][0] += 1
    by[y][1] += classes[int(np.argmax(P[f]))] == y
print(f"\nPER CLASS (best ensemble)")
for c in sorted(by, key=lambda k: by[k][1] / by[k][0]):
    n, ok = by[c]
    print(f"  {c:5} {ok:>4}/{n:<4} {ok/n:.3f}")
