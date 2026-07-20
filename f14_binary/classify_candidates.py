"""
classify_candidates.py -- run the trained classifier over pending candidates and
store an ADVISORY F-14 score for each.

This does NOT decide anything: it only writes a probability (0..1) into the DB so
review.py can show you what the model thinks. You still manually verify every image,
and nothing is added to the training set unless you do it yourself. Because the model
was trained on tight crops, scoring full uncropped web photos is a real accuracy test
(expect some domain-shift errors -- that's the point of the test).

    python classify_candidates.py            # score pending candidates not yet scored
    python classify_candidates.py --rescore  # re-score all pending (e.g. after retraining)
    python classify_candidates.py --report   # compare AI scores vs your manual decisions
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("KERAS_BACKEND", "torch")

import argparse
from pathlib import Path

# import shared modules from the parent (main) project
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import keras
import numpy as np
from PIL import Image

from db import (HERE, CandidateImage, PENDING, get_session, init_db)
from common import letterbox_resize  # reuse the exact training preprocessing
from machine_learning import IMG_SIZE  # pinned to what f14_classifier.keras was trained at

MODEL_PATH = Path(__file__).parent / "f14_classifier.keras"  # binary model lives here
THRESHOLD = 0.5  # score >= this => model leans "F-14"


def load_classifier():
    return keras.saving.load_model(MODEL_PATH)


def score_image(model, abs_path) -> float:
    """Return P(image is an F-14). Model outputs sigmoid where 0=F14, 1=Other."""
    img = Image.open(abs_path).convert("RGB")
    arr = np.asarray(letterbox_resize(img, IMG_SIZE), dtype="float32")[None, ...]  # (1,S,S,3), 0-255
    p_other = float(model.predict(arr, verbose=0)[0][0])
    return 1.0 - p_other


def classify_pending(rescore: bool = False, include_reviewed: bool = False) -> None:
    init_db()
    if not MODEL_PATH.exists():
        print("No trained model (f14_classifier.keras). Train first:  python machine_learning.py")
        return

    with get_session() as session:
        q = session.query(CandidateImage)
        if not include_reviewed:  # default: only images still awaiting review
            q = q.filter_by(status=PENDING)
        if not rescore:
            q = q.filter(CandidateImage.ai_f14_score.is_(None))
        items = [(c.id, c.staging_path, c.target_class) for c in q.all()]

    if not items:
        where = "candidates" if include_reviewed else "pending candidates"
        print(f"No {where} to score. Run search_agent.py first, or use --rescore / --all.")
        return

    model = load_classifier()
    print(f"Scoring {len(items)} candidate(s) -- advisory only, you still verify each.\n")

    scored = []
    for cid, path, target_class in items:
        try:
            score = score_image(model, HERE / path)
        except Exception as e:
            print(f"  skip (can't score {path}): {e}")
            continue
        with get_session() as session:
            session.get(CandidateImage, cid).ai_f14_score = score
        scored.append((score, path, target_class))

    scored.sort(reverse=True)
    print("Ranked by the model's F-14 confidence  (collecting-for | model says):")
    for score, path, target_class in scored:
        lean = "F-14?" if score >= THRESHOLD else "not F-14?"
        # A '<-- MISMATCH' flag when the model disagrees with what the agent went looking for.
        expected_f14 = (target_class == "F14")
        mismatch = "  <-- model disagrees" if (score >= THRESHOLD) != expected_f14 else ""
        print(f"  {score:6.1%}  [{target_class:>5}]  {lean:9}  {Path(path).name}{mismatch}")
    print(f"\nScored {len(scored)}. Now verify manually:  python review.py")


def report_accuracy(plot: bool = False) -> None:
    """Compare the model's advisory scores against your ground-truth 'is it an F-14?' labels."""
    init_db()
    with get_session() as session:
        rows = (session.query(CandidateImage)
                .filter(CandidateImage.ai_f14_score.isnot(None),
                        CandidateImage.is_f14.isnot(None))
                .all())
        data = [(c.ai_f14_score, c.is_f14) for c in rows]

    if not data:
        print("No scored candidates with an is-F-14 label yet.\n"
              "Score some (classify_candidates.py --all), review them in review.py "
              "answering the y/n 'is it an F-14?' prompt, then re-run --report.")
        return

    # Ground truth = your y/n answer during review (independent of quality/watermarks).
    tp = fp = tn = fn = 0
    for score, human_says_f14 in data:
        model_says_f14 = score >= THRESHOLD
        if model_says_f14 and human_says_f14:
            tp += 1
        elif model_says_f14 and not human_says_f14:
            fp += 1
        elif not model_says_f14 and not human_says_f14:
            tn += 1
        else:
            fn += 1

    n = len(data)
    acc = (tp + tn) / n
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")

    print(f"AI vs. your decisions on {n} reviewed candidate(s), threshold {THRESHOLD:.0%}:")
    print(f"                     you: F-14   you: not F-14")
    print(f"  model: F-14           {tp:^7}      {fp:^9}")
    print(f"  model: not F-14       {fn:^7}      {tn:^9}")
    print(f"\n  accuracy  {acc:.1%}   precision {precision:.1%}   recall {recall:.1%}")
    print("  (accuracy = how often the model agreed with you)")

    if plot:
        from binary_plots import plot_confusion
        plot_confusion(tp, fp, fn, tn, threshold=THRESHOLD)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Advisory classifier scoring of candidate images.")
    parser.add_argument("--rescore", action="store_true", help="re-score, not just unscored ones")
    parser.add_argument("--all", action="store_true",
                        help="score every candidate (incl. already-reviewed), not just pending")
    parser.add_argument("--report", action="store_true", help="compare AI scores to your manual decisions")
    parser.add_argument("--plot", action="store_true", help="with --report: pop up the confusion-matrix chart")
    args = parser.parse_args(argv)

    if args.report:
        report_accuracy(plot=args.plot)
    else:
        classify_pending(rescore=args.rescore, include_reviewed=args.all)


if __name__ == "__main__":
    main()
