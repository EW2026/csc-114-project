"""
common.py -- shared building blocks used by both the main aircraft identifier and
the f14_binary/ project: image preprocessing, augmentation, class balancing, and
the DB-logging training callback.

Keeping these here (rather than inside a specific model file) lets every pipeline
preprocess images identically and reuse the same training plumbing.
"""

from __future__ import annotations

import os
import random

os.environ.setdefault("KERAS_BACKEND", "torch")

import keras
import numpy as np
import torch
from keras import layers
from PIL import Image, ImageFile

# Web-scraped (and some dataset) images are often slightly truncated -- a few bytes missing
# from an interrupted download. verify() passes them but a full decode later raises "image file
# is truncated". Tolerate it: load the partial image (a small grey sliver at most) instead of
# crashing a crawl or a training epoch. Applies everywhere letterbox_resize is used.
ImageFile.LOAD_TRUNCATED_IMAGES = True

IMG_SIZE = 224
BATCH_SIZE = 32
SEED = 42


# --------------------------------------------------------------------------- #
# Image preprocessing (identical for training and inference)
# --------------------------------------------------------------------------- #
def letterbox_resize(img: Image.Image, size: int = IMG_SIZE, fill=(0, 0, 0)) -> Image.Image:
    """Resize preserving aspect ratio (Lanczos filter), then pad to a square."""
    img = img.convert("RGB").copy()
    img.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), fill)
    offset = ((size - img.width) // 2, (size - img.height) // 2)
    canvas.paste(img, offset)
    return canvas


def to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img, dtype="float32")
    return torch.from_numpy(arr)  # (H, W, C), 0-255


def transform(img: Image.Image) -> torch.Tensor:
    """torchvision-style transform: letterbox to IMG_SIZE, return a 0-255 HWC tensor."""
    return to_tensor(letterbox_resize(img))


# --------------------------------------------------------------------------- #
# Data augmentation -- active in training, automatic no-op at inference/validation.
# Only transforms that keep an aircraft a valid aircraft (no vertical flip).
# --------------------------------------------------------------------------- #
def augmentation_layers():
    # Bumped up to fight overfitting on the small (~57 unique images/class) set:
    # more rotation/zoom/shift/contrast variety per epoch => the head memorizes less.
    return [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.10),          # +/- ~36 degrees
        layers.RandomZoom(0.20),
        layers.RandomTranslation(0.12, 0.12),
        layers.RandomContrast(0.25),
        layers.RandomBrightness(0.25, value_range=(0, 255)),
    ]


# --------------------------------------------------------------------------- #
# Class balancing -- undersample the majority class(es) to equal counts.
# --------------------------------------------------------------------------- #
def balanced_indices(image_folder) -> list[int]:
    """Return indices that use an equal number of images from each class."""
    random.seed(SEED)  # reproducible subset each run
    per_class: dict[int, list[int]] = {}
    for idx, label in enumerate(image_folder.targets):
        per_class.setdefault(label, []).append(idx)

    smallest = min(len(idxs) for idxs in per_class.values())
    idx_to_class = {v: k for k, v in image_folder.class_to_idx.items()}

    keep: list[int] = []
    for label, idxs in sorted(per_class.items()):
        random.shuffle(idxs)
        keep.extend(idxs[:smallest])
        dropped = len(idxs) - smallest
        note = f" (dropped {dropped} to balance)" if dropped else ""
        print(f"  {idx_to_class[label]}: using {smallest} of {len(idxs)}{note}")
    random.shuffle(keep)
    return keep


def class_weights(targets, n_classes: int | None = None) -> dict[int, float]:
    """Inverse-frequency class weights (the sklearn 'balanced' formula): total / (n_classes * count_c).

    The dynamic alternative to undersampling: keep EVERY image and reweight the loss so a rarer
    class counts proportionally more per sample. Add more photos of any class -- or a whole new
    class -- and the weights recompute themselves from the counts. Rarer -> larger weight; the
    weights average to ~1.0. Returns {class_index: weight}.
    """
    labels = np.asarray([int(t) for t in targets])
    n = n_classes if n_classes is not None else (int(labels.max()) + 1 if labels.size else 0)
    counts = np.bincount(labels, minlength=n)
    total = int(counts.sum())
    return {c: (total / (n * counts[c])) if counts[c] else 0.0 for c in range(n)}


# --------------------------------------------------------------------------- #
# Training callback: record each epoch and save the run to the database at the end.
# --------------------------------------------------------------------------- #
class DBLogger(keras.callbacks.Callback):
    """Records each epoch's metrics, then saves the whole run to the database."""

    def __init__(self, batch_size=BATCH_SIZE, img_size=IMG_SIZE):
        super().__init__()
        self.rows = []
        self.batch_size = batch_size
        self.img_size = img_size

    def on_epoch_end(self, epoch, logs=None):
        self.rows.append((epoch + 1, dict(logs or {})))

    def on_train_end(self, logs=None):
        from db import save_training_run  # local import avoids a cycle at module load
        planned = self.params.get("epochs") if self.params else None
        stopped_early = planned is not None and len(self.rows) < planned
        save_training_run(
            self.rows,
            batch_size=self.batch_size,
            img_size=self.img_size,
            stopped_early=stopped_early,
        )
