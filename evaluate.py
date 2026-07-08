"""
evaluate.py -- measure how good the aircraft identifier is.

Runs the trained model over the validation set (data/val) and reports:
  - overall accuracy,
  - per-class recall (how often each aircraft type is identified correctly),
  - a confusion matrix showing which types the model mixes up (e.g. F-14 vs F-15).

    python evaluate.py            # prints the report + pops up the confusion matrix
    python evaluate.py --no-plot  # text only
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import argparse
import json
from pathlib import Path

import keras
import numpy as np
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets

from common import BATCH_SIZE, transform
from visualize import plot_confusion_matrix

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
MODEL_PATH = HERE / "aircraft_classifier.keras"
CLASSES_PATH = HERE / "aircraft_classes.json"


def evaluate(plot: bool = True) -> None:
    if not (MODEL_PATH.exists() and CLASSES_PATH.exists()):
        print("No trained identifier. Train first:  python train.py")
        return
    if not (DATA_DIR / "val").exists():
        print("No data/val found. Build the dataset first:  python prepare_dataset.py")
        return

    model = keras.saving.load_model(MODEL_PATH)
    val_ds = datasets.ImageFolder(DATA_DIR / "val", transform=transform)
    labels = val_ds.classes  # alphabetical, matches the model's output order
    loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    y_true, y_pred = [], []
    for x, y in loader:
        probs = model.predict(x.numpy(), verbose=0)
        y_pred.extend(probs.argmax(axis=1).tolist())
        y_true.extend(y.tolist())

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    total = cm.sum()
    acc = float(np.trace(cm)) / total if total else float("nan")

    print(f"Validation set: {int(total)} images, {len(labels)} classes")
    print(f"Overall accuracy: {acc:.1%}\n")
    print(f"{'type':<8}{'correct':>9}{'total':>7}{'recall':>9}")
    print("-" * 33)
    for i, lbl in enumerate(labels):
        row_total = int(cm[i].sum())
        correct = int(cm[i, i])
        recall = correct / row_total if row_total else 0.0
        print(f"{lbl:<8}{correct:>9}{row_total:>7}{recall:>8.0%}")

    # Most-confused pair (largest off-diagonal), a handy headline.
    off = cm.copy()
    np.fill_diagonal(off, 0)
    if off.max() > 0:
        i, j = np.unravel_index(off.argmax(), off.shape)
        print(f"\nMost confused: {labels[i]} predicted as {labels[j]} ({off[i, j]} times)")

    if plot:
        plot_confusion_matrix(cm, labels)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate the aircraft identifier on the val set.")
    parser.add_argument("--no-plot", action="store_true", help="text report only, no chart")
    args = parser.parse_args(argv)
    evaluate(plot=not args.no_plot)


if __name__ == "__main__":
    main()
