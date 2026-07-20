"""
train_ensemble.py -- train all THREE production backbones into three saved models, in one run.

The ensemble is three INDEPENDENTLY trained models whose softmax outputs are (weight-)averaged at
inference. This script only produces the three model files: it drives train.py as a subprocess once
per backbone, each with that backbone's production config and its own --model-out path, so nothing
overwrites anything.

SHARED SPLIT. All three train on the SAME on-disk data/train vs data/val split (the DEFAULT loader,
NOT --reshuffle). Reorganize that split to be leak-free and representative FIRST -- move images so
no sibling crop / near-duplicate straddles train and val, and val stops being the hand-picked-easy
set (regroup_val.py). Sharing one val split is what lets the ensemble WEIGHTS be tuned coherently
afterward: every model's val predictions then cover the same images, so they can be averaged
per-image. Train on data/train, hold data/val out for early stopping AND weight tuning.

    python train_ensemble.py

Runs three full trainings back to back -- needs the GPU free. Weight tuning and the averaging
inference script (identify_ensemble.py) are separate POST-training steps: weights are derived from
the finished models' val predictions, so they cannot exist until training is done.

RESULTS (the ensemble this produces). Weights are tuned on the TRUSTWORTHY 4-fold-CV predictions of
the three backbones, NOT on data/val -- that single 237-image split is a favorable draw that reads
~0.945 / F18 ~1.00, which is in-sample (data/val is also each model's early-stopping set) and wildly
optimistic. The honest, CV-based number is:
    equal weights [1, 1, 1]                : 4-fold CV acc 0.900 / F18 0.829
    tuned weights [cnx 2, enet 1.5, inc 2] : 4-fold CV acc 0.906 / F18 0.844   (identify_ensemble uses these)
So ~0.90 overall / F18 ~0.84 -- above the 85% goal, and F18 (the bottleneck class) climbed from 0.71
(convnext alone) and 0.77 (the original convnext+efficientnet pair) to 0.84 once Inception@512 joined.
Weighting barely beats equal (+0.006), so the ensemble is robust to the exact weights.

REAL-WORLD BEHAVIOR (spot-checked on downloaded photos, and it behaves exactly as designed):
  * Clear daylight 3/4 F-15 taxi shot   -> F15, confident lock. In-distribution, full surface detail,
    twin canted tails legible -> read cleanly.
  * Backlit sunset SILHOUETTE of 3 F-15s -> WRONG (F16 0.285), but a flat 3-way tie (F16 .28 / F18 .20
    / F15 .20) = the ensemble correctly signalling "I don't know". A silhouette strips surface detail
    and even the tails, and sits far off the clear-daytime training manifold -- near the worst case.
    It fails HUMBLY (low, flat confidence) not confidently, so a >0.5 threshold would flag it.
  * Side-profile F-16 (banking, sunset backdrop) -> F16. Single tail + F-16 profile unmistakable.
  * HEAD-ON F-16 ramp shot -> F16. Head-on normally foreshortens the planform to almost nothing (the
    hard angle that tanks the confusable teens), but the F-16's single ventral "chin" intake is
    angle-proof and dead-centre -- exactly the "F-16 is separable head-on by its intake design"
    intuition, confirmed in practice. Angle-robust features survive where the twin-tail cue does not.
  Takeaway: strong and confident on in-distribution jets (the ~0.90 CV), appropriately uncertain on
  out-of-distribution artistic shots. The confidence is meaningful -- low/flat means don't trust it.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Drive the subprocesses with the VENV python explicitly, not whatever launched this script: a bare
# `python train_ensemble.py` (or double-click) may be the global Python 3.15, which has no keras --
# that is exactly what fails with "ModuleNotFoundError: No module named 'keras'". Fall back to
# sys.executable only if the venv is somewhere unexpected.
_VENV_PY = HERE / "aivenv" / "Scripts" / "python.exe"
PY = str(_VENV_PY) if _VENV_PY.exists() else sys.executable
MODELS = HERE / "models"

# Production config per backbone -- see the EXPERIMENT ARC production table in train.py. Set here
# EXPLICITLY rather than leaning on train.py's setdefault block, because a stale JET_* left in the
# shell can silently hijack a run (a leftover JET_IMG_SIZE=576 once ran a "512" job at 576). Passing
# every knob per backbone makes each training reproducible regardless of environment.
CONFIGS = {
    "convnext_tiny":    {"JET_OPT": "muon", "JET_IMG_SIZE": "512", "JET_BATCH": "8",
                         "JET_CROP": "1", "JET_UNFREEZE": "25"},
    "efficientnetv2b0": {"JET_OPT": "adam", "JET_IMG_SIZE": "320", "JET_BATCH": "32",
                         "JET_CROP": "0", "JET_UNFREEZE": "120"},   # NO crop -- it hurts efn's F18
    "inceptionv3":      {"JET_OPT": "adam", "JET_IMG_SIZE": "512", "JET_BATCH": "8",
                         "JET_CROP": "1", "JET_UNFREEZE": "200"},    # the F18 anchor; 512 unlocks it
}
# Common to all: fixed seed, no blocking plot windows, and PerClassStats every 3rd epoch (the pause
# fix -- final models are a single split each, so charts every 3 epochs is plenty).
COMMON = {"JET_SEED": "42", "JET_NOBLOCK": "1", "JET_PCS_STRIDE": "3"}


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    if not (HERE / "data" / "train").exists() or not (HERE / "data" / "val").exists():
        print("data/train or data/val missing -- build/reorganize the dataset first.")
        return

    saved = []
    for backbone, cfg in CONFIGS.items():
        out = MODELS / f"aircraft_classifier_{backbone}.keras"
        env = {**os.environ, **COMMON, **cfg}   # explicit config overrides any stale shell JET_*
        print(f"\n{'=' * 72}\nTRAIN  {backbone}   ->  {out.name}\n  {cfg}\n{'=' * 72}", flush=True)
        r = subprocess.run(
            [PY, "-u", "train.py", "--backbone", backbone, "--model-out", str(out)],
            cwd=HERE, env=env)
        if r.returncode != 0:
            print(f"\n!! {backbone} training FAILED (exit {r.returncode}) -- stopping the ensemble.")
            return
        saved.append(out.name)

    print(f"\nAll three models saved under models/:  {', '.join(saved)}")
    print("Next (post-training): tune the averaging weights on the shared val split, then run the "
          "ensemble via identify_ensemble.py.")


if __name__ == "__main__":
    main()
