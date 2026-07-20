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

# Telling an F-15 from an F-16 is fine-grained recognition: it comes down to one tail vs two,
# intake shape, wing sweep. Those cues are only a handful of pixels wide, and 224 was throwing
# most of them away -- the median source image has an 800px short side, and >80% of the set is
# already >=320 natively, so raising this recovers real detail rather than upscaling blur.
# Measured: 224 -> 288 moved 4-fold CV from 0.691 to 0.758, and TRAIN accuracy rose alongside
# val (0.902 -> 0.938 peak), which is the signature of more information, not more regularization.
#
# RESOLUTION x CROP LADDER (2-fold CV, convnext_tiny, jet-crop on, leak-free grouped split). Once
# the crop is on (see JET_CROP below), the optimal resolution turned out to be BACKBONE- AND
# OPTIMIZER-specific, not one global number:
#   adam:  320 -> 0.825    384 -> 0.849 (KNEE)    416 -> 0.813
#          adam plateaus at 384, and its F18 recall is FROZEN at 0.709 at EVERY resolution -- adam
#          cannot turn extra pixels into F18 accuracy.
#   muon:  384 -> 0.837    416 -> 0.840    512 -> 0.854 (PEAK)
#          muon's F18 RIDES resolution (0.767 -> 0.806 -> 0.854), so it keeps climbing to 512 where
#          adam has already stalled -- the extra pixels expose the twin-canted-tail cue muon can use.
#   efficientnetv2b0 peaks LOWER (best at 320; it is a small model and gains little from 384+).
# So convnext_tiny trains at 512 and efficientnet at 320 -- different backbones want different
# resolution, which is why train.py sets IMG_SIZE per-backbone (setdefault block) rather than here.
#
# Overridable via env so a control run needs no code edit:  $env:JET_IMG_SIZE=224
# Must stay a multiple of 32 (EfficientNet's total downsampling factor).
IMG_SIZE = int(os.environ.get("JET_IMG_SIZE", "320"))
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


def make_transform(size: int = IMG_SIZE):
    """Same as transform(), but pinned to `size`.

    A model's input resolution is baked into its saved weights, so a project with its own
    checkpoint (f14_binary) cannot inherit whatever IMG_SIZE the main model happens to use
    this week -- it must pin the size it was trained at.
    """
    def _transform(img: Image.Image) -> torch.Tensor:
        return to_tensor(letterbox_resize(img, size))
    return _transform


# --------------------------------------------------------------------------- #
# Crop-to-jet loader.   $env:JET_CROP=1  turns it on; unset = the old behaviour, byte for byte.
# --------------------------------------------------------------------------- #
# WHAT THIS FIXES (measured, and narrower than it first looked):
#
#   SHORTCUT    Error rate rises with frame clutter: 12.9% on the emptiest fifth of images, 21.7%
#               on the busiest fifth (t=+3.45 on subject fraction). The worst case is the carrier
#               deck -- the F-14 is a retired carrier fighter so its photos are mostly deck shots,
#               the model learned "flight deck => F-14", and it then calls deck-borne F-18s F-14
#               with p_true ~= 0.00. Cropping to the jet deletes the deck.
#
#   SCALE       Jets currently span an 8x range of input area. After the crop, 3x. On 1462 images,
#               not having to learn scale invariance is worth real capacity.
#
# WHAT IT DOES NOT FIX, despite appearances: the black letterbox padding (mean 39% of the input).
# An early version of this code "recovered" 31 points of that by capping the crop square at
# min(W, H) -- which amputated the aircraft, cutting nose, tail and wingtips off 62% of the set.
# With the jet kept intact the padding returns (40.6% -> 36.3%), because a WIDE OBJECT IN A SQUARE
# FRAME MUST PAD. That black is the geometric price of preserving the wingspan-to-length ratio that
# separates an F-16 from an F-18, not waste. Removing it needs a rectangular input, not a crop.
#
# The gain is concentrated, not broad: 45% of the set is already a tight shot of a jet and the crop
# is a NO-OP on it. The images that move are the ~340 where the jet is small in a busy frame -- and
# those are exactly the ones the model is getting wrong.
#
# MEASURED: crop is the single largest lever found for convnext -- it is what makes the resolution
# ladder above pay off (crop@384 = 0.849 was the adam peak), and it is now convnext's PRODUCTION
# default (train.py forces JET_CROP=1 for it). On EFFICIENTNET, though, the A/B at 320 came back a
# WASH: +0.006 CV (within noise) while it LOWERED F18 recall 0.693 -> 0.663. Since efficientnet's
# role in the ensemble is aggressive F18 recall, crop is NOT used for it. Backbone-specific, not
# universal: the same crop is convnext's biggest win and efficientnet's slight loss.
JET_CROP = os.environ.get("JET_CROP", "") not in ("", "0", "false", "False")
_BOX_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jet_boxes.csv")
_boxes: dict[str, tuple[float, float, float, float]] | None = None


def _load_boxes() -> dict[str, tuple[float, float, float, float]]:
    """filename -> (x0, y0, x1, y1), loaded once. Rows with no detection are simply absent."""
    global _boxes
    if _boxes is None:
        import csv as _csv
        _boxes = {}
        try:
            with open(_BOX_CSV, newline="") as f:
                for r in _csv.DictReader(f):
                    if r["x0"]:
                        _boxes[r["filename"]] = (float(r["x0"]), float(r["y0"]),
                                                 float(r["x1"]), float(r["y1"]))
        except FileNotFoundError:
            print(f"JET_CROP is on but {_BOX_CSV} is missing -- run detect_jets.py. "
                  f"Falling back to letterbox for every image.")
    return _boxes


def jet_square(img: Image.Image, box, margin: float = 0.12) -> Image.Image:
    """The square region around `box`. Always contains the WHOLE jet.

    The square's side is the jet's LONG axis, and it is deliberately NOT capped to the image. An
    earlier version capped it at min(W, H) so the crop could never need padding -- which quietly
    amputated the aircraft: most photos are wide, a side-on jet is wider still, and the cap cut a
    small square out of the MIDDLE of the airframe. Measured, that lost >20% of the jet's length on
    62% of the set and >40% on 19%, throwing away the nose, tail and both wingtips -- i.e. exactly
    the features that name the aircraft.

    A long thin object cannot fit a square frame without either padding or amputation. We pad. PIL
    fills out-of-bounds crops with black, the same fill letterbox_resize uses, so a panoramic photo
    ends up no worse off than it is today while every normal photo loses its background instead of
    its wings.
    """
    W, H = img.size
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0) * (1 + margin)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    # Slide the square back inside the frame where there IS room; where there isn't, stay centred
    # on the jet and let the crop run off the edge.
    if side <= W:
        cx = min(max(cx, side / 2), W - side / 2)
    if side <= H:
        cy = min(max(cy, side / 2), H - side / 2)
    return img.crop((round(cx - side / 2), round(cy - side / 2),
                     round(cx + side / 2), round(cy + side / 2)))


def jet_loader(path: str) -> Image.Image:
    """ImageFolder `loader`: it receives the PATH, which is how we get to look the box up at all.
    The transform downstream only ever sees a PIL image and could not do this.

    3.3% of the set has no detected airplane. Those pass through untouched and letterbox_resize
    handles them exactly as before -- a mixed pipeline, deliberately, because dropping 48 images
    to keep the pipeline uniform is a worse trade than padding 48 images.
    """
    img = Image.open(path).convert("RGB")
    if not JET_CROP:
        return img
    box = _load_boxes().get(os.path.basename(path))
    return jet_square(img, box) if box else img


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

        # COLOUR-SHORTCUT augmentation. Everything above this line is geometry or luminance: the
        # brightness/contrast layers scale an image up and down but never change a HUE, so nothing
        # in the old pipeline stopped the model learning "tan = A-10 over desert", "red = demo
        # F-16", "grey stealth = F-22". Capacity is saturated (train 0.974 / val 0.777, a 20pt
        # generalisation gap), which is exactly the regime where a shortcut is cheaper for the
        # optimiser than the airframe.
        #
        # RandomGrayscale is the load-bearing one: with ~30% of views colourless, ANY colour rule
        # fails often enough that gradient descent abandons it and falls back on shape. It keeps 3
        # channels, so the ImageNet-pretrained backbone still sees the tensor shape it expects --
        # unlike converting the whole dataset to grey, which would shift every image off the RGB
        # manifold the backbone was pretrained on.
        #
        # It also makes the black-and-white F-14 photos in deferred_grayscale/ safe to add: F-14 is
        # the only class that attracts archival monochrome shots, so without this "desaturated =>
        # F-14" would be learnable. With it, "no colour" is evidence for nothing.
        #
        # RandomSaturation is deliberately ABSENT: it is broken in keras 3.15 -- it emits negative
        # pixel values at every factor tested, including the near-neutral (0.4, 0.6). RandomHue is
        # kept small; a large hue rotation turns jets pink and pushes them off that same manifold.
        layers.RandomGrayscale(0.3),
        layers.RandomHue(0.05, value_range=(0, 255)),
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
