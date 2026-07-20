"""
test_image.py -- manually test the trained classifier on any image(s) you choose,
and tell it whether it was right.

For each image you pick, the model shows its F-14 probability; you then press y/n to
say whether it's ACTUALLY an F-14 (or s to skip). Your answer is stored so you can
measure the model's accuracy on your own hand-picked images. This never touches the
training set -- it's purely evaluation.

    python test_image.py                       # file picker to choose image(s)
    python test_image.py path/to/photo.jpg     # test specific file(s)
    python test_image.py --report              # accuracy over everything you've tested
    python test_image.py --report --plot       # same, as a confusion-matrix chart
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
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from db import ManualTest, get_session, init_db
from common import letterbox_resize  # same preprocessing as training
from machine_learning import IMG_SIZE  # pinned to what f14_classifier.keras was trained at
from visualize import INK, INK2, MUTED, SURFACE, TRAIN, VAL

MODEL_PATH = Path(__file__).parent / "f14_classifier.keras"
THRESHOLD = 0.5


def pick_files() -> list[str]:
    """Open a native file dialog to choose one or more images."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    paths = filedialog.askopenfilenames(
        title="Choose image(s) to test",
        filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.avif *.bmp"), ("All files", "*.*")],
    )
    root.destroy()
    return list(paths)


def f14_probability(model, pil_img) -> float:
    """P(image is an F-14). Model outputs sigmoid where 0=F14, 1=Other."""
    arr = np.asarray(letterbox_resize(pil_img, IMG_SIZE), dtype="float32")[None, ...]
    p_other = float(model.predict(arr, verbose=0)[0][0])
    return 1.0 - p_other


def show_and_label(pil_img, score: float, title: str) -> bool | None:
    """Show the image + prediction, then capture your y/n/s answer. Returns True/False/None."""
    lean = "F-14" if score >= THRESHOLD else "not an F-14"
    color = TRAIN if score >= THRESHOLD else VAL

    result = {"truth": None}
    fig = plt.figure(figsize=(9, 7.4), facecolor=SURFACE)
    ax = fig.add_axes([0, 0.14, 1, 0.78])
    ax.imshow(pil_img)
    ax.axis("off")
    fig.text(0.5, 0.955, title, ha="center", fontsize=11, color=INK2)
    fig.text(0.5, 0.085, f"model: {score:.0%} F-14  ->  {lean}",
             ha="center", fontsize=15, fontweight="bold", color=color)
    fig.text(0.5, 0.03, "Is it actually an F-14?    [y] yes    [n] no    [s] skip",
             ha="center", fontsize=11, color=MUTED)

    def on_key(event):
        if event.key == "y":
            result["truth"] = True
        elif event.key == "n":
            result["truth"] = False
        elif event.key in ("s", "escape"):
            result["truth"] = None
        else:
            return
        plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()
    return result["truth"]


def test_images(paths) -> None:
    if not MODEL_PATH.exists():
        print("No trained model (f14_classifier.keras). Train first:  python machine_learning.py")
        return
    if not paths:
        print("No image selected.")
        return

    model = keras.saving.load_model(MODEL_PATH)
    correct = total = 0
    for p in paths:
        path = Path(p)
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            print(f"  can't open {path}: {e}")
            continue

        score = f14_probability(model, img)
        guess = "F-14" if score >= THRESHOLD else "not an F-14"
        truth = show_and_label(img, score, f"{path.name}   ({img.width}x{img.height})")

        if truth is None:
            print(f"{score:6.1%} F-14  (guess: {guess})  -> skipped: {path.name}")
            continue

        was_right = (score >= THRESHOLD) == truth
        correct += was_right
        total += 1
        verdict = "RIGHT" if was_right else "WRONG"
        actual = "F-14" if truth else "not an F-14"
        print(f"{score:6.1%} F-14  (guess: {guess}, actually: {actual})  -> {verdict}: {path.name}")

        with get_session() as session:
            session.add(ManualTest(image_path=str(path), ai_f14_score=score, true_is_f14=truth))

    if total:
        print(f"\nThis session: {correct}/{total} correct ({correct / total:.0%}).  "
              f"All-time accuracy:  python test_image.py --report")


def report(plot: bool = False) -> None:
    """Accuracy over every image you've hand-tested."""
    with get_session() as session:
        rows = [(t.ai_f14_score, t.true_is_f14) for t in session.query(ManualTest).all()]

    if not rows:
        print("No hand-tested images yet. Test some first:  python test_image.py")
        return

    tp = fp = fn = tn = 0
    for score, truth in rows:
        model_f14 = score >= THRESHOLD
        if model_f14 and truth:
            tp += 1
        elif model_f14 and not truth:
            fp += 1
        elif not model_f14 and not truth:
            tn += 1
        else:
            fn += 1

    n = len(rows)
    acc = (tp + tn) / n
    print(f"Your manual test set: {n} image(s), threshold {THRESHOLD:.0%}")
    print(f"                     you: F-14   you: not F-14")
    print(f"  model: F-14           {tp:^7}      {fp:^9}")
    print(f"  model: not F-14       {fn:^7}      {tn:^9}")
    print(f"\n  accuracy {acc:.0%}   ({tp + tn}/{n} correct)")

    if plot:
        from binary_plots import plot_confusion
        plot_confusion(tp, fp, fn, tn, save_path="manual_test_accuracy.png", threshold=THRESHOLD)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Hand-test the classifier and record right/wrong.")
    parser.add_argument("images", nargs="*", help="image path(s); omit to open a file picker")
    parser.add_argument("--report", action="store_true", help="show accuracy over everything you've tested")
    parser.add_argument("--plot", action="store_true", help="with --report: pop up the confusion-matrix chart")
    args = parser.parse_args(argv)

    init_db()
    if args.report:
        report(plot=args.plot)
    else:
        test_images(args.images or pick_files())


if __name__ == "__main__":
    main()
