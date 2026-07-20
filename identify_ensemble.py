"""
identify_ensemble.py -- classify a jet with the trained 3-model weighted ensemble.

The ensemble is convnext + efficientnet + inception, each trained independently (train_ensemble.py)
and saved under models/. They DO NOT share preprocessing: convnext and inception were trained on the
JET-CROPPED image at 512px, efficientnet on the WHOLE image at 320px. So an input is prepared THREE
ways, each model predicts on its own version, and the softmaxes are averaged with the k-fold-tuned
weights below. The crop needs a jet box, and a brand-new image has none in jet_boxes.csv, so the same
COCO detector detect_jets.py uses is run on the fly (largest airplane box).

Weights are the 4-fold-CV-tuned [convnext, efficientnet, inception] = [2, 1.5, 2] (CV acc 0.906 /
F18 0.844; equal weights give 0.900 / 0.829 -- the ensemble is robust, so tweak freely).

    python identify_ensemble.py path/to/jet.jpg          # one image
    python identify_ensemble.py samples_test/            # a whole folder (truth read from filenames)
"""

# ==================================================================================================
# COPY / PASTE -- run the whole sample folder from this project dir (PowerShell, venv python):
#
#     .\aivenv\Scripts\python.exe identify_ensemble.py C:\Users\evanw\Documents\GitHub\samples_test
#
# (or a single image -- swap the folder for the image path). Bar-chart PNG of the same: plot_samples.py
# ==================================================================================================

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import json
import re
import sys
from pathlib import Path

import keras
import numpy as np
import torch
from PIL import Image
from torchvision.models.detection import (FasterRCNN_ResNet50_FPN_V2_Weights,
                                          fasterrcnn_resnet50_fpn_v2)

import common
from detect_jets import pick_box

HERE = Path(__file__).resolve().parent
CLASSES = json.loads((HERE / "aircraft_classes.json").read_text())
_DEV = "cuda" if torch.cuda.is_available() else "cpu"

# (name, model file, input size, jet-crop?, ensemble weight). Weights = 4-fold-CV-tuned [2, 1.5, 2].
ENSEMBLE = [
    ("convnext",     "models/aircraft_classifier_convnext_tiny.keras",    512, True,  2.0),
    ("efficientnet", "models/aircraft_classifier_efficientnetv2b0.keras", 320, False, 1.5),
    ("inception",    "models/aircraft_classifier_inceptionv3.keras",      512, True,  2.0),
]

_models = None          # loaded once, lazily
_detector = None
_dtransform = None


def _load():
    global _models, _detector, _dtransform
    if _models is None:
        _models = [(name, keras.models.load_model(HERE / mp), size, crop, w)
                   for name, mp, size, crop, w in ENSEMBLE]
    if _detector is None:
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        _detector = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=0.05).eval().to(_DEV)
        _dtransform = weights.transforms()


def _jet_box(img: Image.Image):
    """Largest detected airplane box in the ORIGINAL image's pixel coords, or None."""
    with torch.no_grad():
        det = _detector([_dtransform(img).to(_DEV)])[0]
    picked = pick_box(det)
    if picked is None:
        return None
    box = picked[0]
    return [float(box[0]), float(box[1]), float(box[2]), float(box[3])]


def _prep(img: Image.Image, size: int, crop: bool) -> np.ndarray:
    """Crop-to-jet (if this model uses it) then letterbox to `size`, as raw 0-255 -- the models
    rescale internally, so no normalization here (matches training's jet_loader + letterbox)."""
    if crop:
        box = _jet_box(img)
        if box:
            img = common.jet_square(img, box)
    return np.asarray(common.letterbox_resize(img, size), dtype="float32")


def identify(path):
    """Return (predicted_class, ensemble prob vector, per_model=[(name, weight, prob_vector), ...])."""
    _load()
    img = Image.open(path).convert("RGB")
    total = np.zeros(len(CLASSES), dtype=np.float64)
    per_model = []
    for name, model, size, crop, w in _models:
        p = model.predict(_prep(img, size, crop)[None], verbose=0)
        p = p[0] if isinstance(p, (list, tuple)) else p
        p = np.asarray(p[0], dtype=np.float64)
        per_model.append((name, w, p))
        total += w * p
    probs = total / total.sum()
    return CLASSES[int(probs.argmax())], probs, per_model


_IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _label_from_name(name: str):
    """Ground-truth class parsed from the filename prefix (e.g. F18_hard.jpg -> F18, F-16-2 -> F16),
    or None if it doesn't start with a known class. Lets a folder of named samples be auto-scored."""
    norm = re.sub(r"[^A-Z0-9]", "", name.upper())
    for c in sorted(CLASSES, key=len, reverse=True):     # longest first so F18 beats a bare F1, etc.
        if norm.startswith(c):
            return c
    return None


def _collect(args):
    """Expand each arg: a directory -> every image under it; a file -> itself."""
    out = []
    for a in args:
        p = Path(a)
        if p.is_dir():
            out += sorted(str(f) for f in p.rglob("*") if f.suffix.lower() in _IMG_EXTS)
        elif p.exists():
            out.append(str(p))
        else:
            print(f"{a}: not found")
    return out


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: python identify_ensemble.py <image-or-folder> [...]")
        return
    paths = _collect(sys.argv[1:])
    if not paths:
        print("no images found"); return
    folder = len(paths) > 1
    correct = labeled = 0
    for path in paths:
        cls, probs, per_model = identify(path)
        lab = _label_from_name(Path(path).name)
        if lab:
            labeled += 1; correct += (lab == cls)
        if folder:
            mark = ("OK " if lab == cls else "XX ") if lab else "   "
            tag = f"  [true {lab}]" if lab else ""
            print(f"  {mark}{Path(path).name:<30} -> {cls:<5} {probs.max():.2f}{tag}")
        else:
            v = f"   [true: {lab}  {'CORRECT' if lab == cls else 'WRONG'}]" if lab else ""
            print(f"\n{path}  ->  {cls}{v}")
            for i in sorted(range(len(CLASSES)), key=lambda i: -probs[i])[:3]:
                print(f"    {CLASSES[i]:<6} {probs[i]:.3f}")
            fi = CLASSES.index(cls)
            print("  per-model (its own top call  |  its vote for the ensemble's answer):")
            for name, w, p in per_model:
                ti = int(p.argmax())
                print(f"    {name:<12} w={w}: top={CLASSES[ti]} {p[ti]:.3f}  |  p({cls})={p[fi]:.3f}")
    if labeled:
        print(f"\n  {correct}/{labeled} correct ({100 * correct / labeled:.0f}%) on filename-labeled images")


if __name__ == "__main__":
    main()
