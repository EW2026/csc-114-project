"""
gated_experiment.py -- run a k-fold config, then CONDITIONALLY run follow-ups based on its CV.

The point: don't burn GPU hours on ablations for an idea that didn't clear the noise floor. Run the
combined crop+attrs stack first; only if it beats the gate threshold (baseline + the ~3.4pt 2-fold
noise floor) do the crop-only / attrs-only ablations run to attribute WHICH part carried the gain.
Either way the decision + the number are appended to gate_log.csv, so a skipped branch leaves a
record of exactly why it was skipped rather than silence.

    python gated_experiment.py            # threshold 0.81 (convnext baseline 0.777 + noise)
    python gated_experiment.py 0.83        # stricter gate

Runs after the main batch -- it drives train.py as a subprocess, so it needs the GPU free.
"""

from __future__ import annotations

import csv
import datetime as dt
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable                      # the same venv python running this script
LOG_CSV = HERE / "gate_log.csv"
THRESHOLD = float(sys.argv[1]) if len(sys.argv) > 1 else 0.81
BASELINE = 0.777                         # convnext adam seed42, clean+grouped

# Each stage: (tag, human description, env overrides, extra train.py args).
GATE = ("convnext_2fold_adam_crop_attrs_clean", "crop + attrs (combined stack)",
        {"JET_CROP": "1"}, ["--attrs"])
ABLATIONS = [
    ("convnext_2fold_adam_crop_only_clean", "crop only", {"JET_CROP": "1"}, []),
    ("convnext_2fold_adam_attrs_only_clean", "attrs only", {}, ["--attrs"]),
]

# Common env for every run: convnext, adam, seed 42, non-blocking plots. HEAD_EPOCHS/HEAD_LR are
# PINNED to the baseline (10 / 1e-3), NOT left to default -- os.environ is inherited, so a stale
# JET_HEAD_EPOCHS lingering in the shell from the overnight head-sweep would otherwise silently run
# this at cap 80 and confound crop+attrs with a head-cap change. This experiment must differ from
# the 0.777 baseline ONLY by crop/attrs, so the head config is nailed down here.
BASE_ENV = {"JET_OPT": "adam", "JET_SEED": "42", "JET_NOBLOCK": "1",
            "JET_HEAD_EPOCHS": "10", "JET_HEAD_LR": "1e-3"}
BACKBONE = "convnext_tiny"


def log_row(**row) -> None:
    row = {"timestamp": dt.datetime.now().isoformat(timespec="seconds"), **row}
    new = not LOG_CSV.exists()
    with open(LOG_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["timestamp", "stage", "tag", "cv_acc", "cv_std",
                                          "threshold", "baseline", "passed", "action", "reason"])
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in w.fieldnames})


def read_cv(tag: str):
    """Pull (acc, std) from the archived summary of a completed run, or (None, None)."""
    summ = HERE / "runs" / f"{tag}_summary.txt"
    if not summ.exists():
        return None, None
    m = re.search(r"CV over \d+ folds: acc ([0-9.]+) \+/- ([0-9.]+)", summ.read_text(encoding="utf-8"))
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


def run_stage(tag: str, desc: str, env_over: dict, extra_args: list[str]):
    """Run one k-fold config end to end (train -> archive), return (acc, std) or (None, None)."""
    print(f"\n{'='*70}\nSTAGE: {desc}   -> {tag}\n{'='*70}")
    env = {**os.environ, **BASE_ENV, **env_over}
    log = HERE / "kfold_run.log"
    if log.exists():
        log.unlink()
    with open(log, "wb") as lf:
        train = subprocess.run(
            [PY, "-u", "train.py", "--kfold", "--folds", "2", "--backbone", BACKBONE, *extra_args],
            cwd=HERE, env=env, stdout=lf, stderr=subprocess.STDOUT)
    if train.returncode != 0:
        print(f"  !! train.py exited {train.returncode} -- see kfold_run.log")
        log_row(stage=desc, tag=tag, action="FAILED",
                reason=f"train.py exited {train.returncode}")
        return None, None
    subprocess.run([PY, "archive_run.py", tag, "--force"], cwd=HERE, env=env)
    acc, std = read_cv(tag)
    print(f"  {desc}: CV acc={acc} +/- {std}")
    return acc, std


def main() -> None:
    print(f"Gate threshold: {THRESHOLD:.3f}   (baseline {BASELINE:.3f} + ~noise floor)")
    tag, desc, env_over, extra = GATE
    acc, std = run_stage(tag, desc, env_over, extra)

    if acc is None:
        log_row(stage=desc, tag=tag, threshold=THRESHOLD, baseline=BASELINE,
                passed="", action="ABORT", reason="gate run produced no CV (crash?) -- ablations skipped")
        print("\nGate run has no CV -- stopping. See gate_log.csv.")
        return

    passed = acc > THRESHOLD
    delta = acc - BASELINE
    log_row(stage=desc, tag=tag, cv_acc=f"{acc:.4f}", cv_std=f"{std:.4f}",
            threshold=THRESHOLD, baseline=BASELINE, passed=passed,
            action="run ablations" if passed else "skip ablations",
            reason=(f"gate {acc:.3f} > {THRESHOLD:.3f} (+{delta:+.3f} vs baseline) -- running ablations"
                    if passed else
                    f"gate {acc:.3f} <= {THRESHOLD:.3f} ({delta:+.3f} vs baseline, inside noise) -- ablations skipped"))

    if not passed:
        print(f"\nGATE NOT CLEARED: {acc:.3f} <= {THRESHOLD:.3f}. Ablations skipped; logged to gate_log.csv.")
        return

    print(f"\nGATE CLEARED: {acc:.3f} > {THRESHOLD:.3f}  (+{delta:.3f} vs baseline). Running ablations...")
    for a_tag, a_desc, a_env, a_extra in ABLATIONS:
        a_acc, a_std = run_stage(a_tag, a_desc, a_env, a_extra)
        log_row(stage=a_desc, tag=a_tag, cv_acc=(f"{a_acc:.4f}" if a_acc else ""),
                cv_std=(f"{a_std:.4f}" if a_std else ""), threshold=THRESHOLD, baseline=BASELINE,
                passed="", action="ablation",
                reason=(f"{a_desc}: {a_acc:.3f} ({a_acc-BASELINE:+.3f} vs baseline)"
                        if a_acc else "ablation run produced no CV"))
    print("\nDone. Full decision trail in gate_log.csv.")


if __name__ == "__main__":
    main()
