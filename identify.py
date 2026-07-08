"""
identify.py -- show an image of a jet, get back which US fighter it is.

Uses the multi-class model from train.py. For each image it prints and
shows the most likely aircraft with its confidence, plus the runner-up guesses.

    python identify.py                      # file picker
    python identify.py path/to/jet.jpg      # specific file(s)
    python identify.py a.jpg b.png
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import json
import sys
from pathlib import Path

import keras
import numpy as np
from PIL import Image

from common import letterbox_resize
from visualize import INK, INK2, SURFACE, TRAIN

HERE = Path(__file__).parent
MODEL_PATH = HERE / "aircraft_classifier.keras"
CLASSES_PATH = HERE / "aircraft_classes.json"

# Friendly names for the display.
NICE = {
    "F4": "F-4 Phantom II", "F14": "F-14 Tomcat", "F15": "F-15 Eagle",
    "F16": "F-16 Fighting Falcon", "F18": "F/A-18 Hornet", "F22": "F-22 Raptor",
    "F35": "F-35 Lightning II", "A10": "A-10 Thunderbolt II",
}


def pick_files() -> list[str]:
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    paths = filedialog.askopenfilenames(
        title="Choose jet image(s) to identify",
        filetypes=[("Images", "*.jpg *.jpeg *.png *.webp *.avif *.bmp"), ("All files", "*.*")],
    )
    root.destroy()
    return list(paths)


def predict(model, classes, pil_img):
    arr = np.asarray(letterbox_resize(pil_img), dtype="float32")[None, ...]
    probs = model.predict(arr, verbose=0)[0]
    order = np.argsort(probs)[::-1]  # most likely first
    return [(classes[i], float(probs[i])) for i in order]


def show(pil_img, ranked, title):
    import matplotlib.pyplot as plt
    top_name, top_p = ranked[0]
    runners = "   ".join(f"{NICE.get(c, c)} {p:.0%}" for c, p in ranked[1:4])

    fig = plt.figure(figsize=(9, 7.6), facecolor=SURFACE)
    ax = fig.add_axes([0, 0.16, 1, 0.76])
    ax.imshow(pil_img)
    ax.axis("off")
    fig.text(0.5, 0.955, title, ha="center", fontsize=11, color=INK2)
    fig.text(0.5, 0.09, f"{NICE.get(top_name, top_name)}  --  {top_p:.0%}",
             ha="center", fontsize=17, fontweight="bold", color=TRAIN)
    fig.text(0.5, 0.035, f"then: {runners}", ha="center", fontsize=10, color=INK2)
    plt.show()


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not MODEL_PATH.exists() or not CLASSES_PATH.exists():
        print("No trained identifier. Build + train first:\n"
              "  python prepare_dataset.py\n  python train.py")
        return

    classes = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    paths = args or pick_files()
    if not paths:
        print("No image selected.")
        return

    model = keras.saving.load_model(MODEL_PATH)
    for p in paths:
        path = Path(p)
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            print(f"  can't open {path}: {e}")
            continue
        ranked = predict(model, classes, img)
        top_name, top_p = ranked[0]
        rest = ", ".join(f"{c} {pr:.0%}" for c, pr in ranked[1:4])
        print(f"{NICE.get(top_name, top_name):<22} {top_p:5.1%}   (then: {rest})   <- {path.name}")
        show(img, ranked, f"{path.name}  ({img.width}x{img.height})")


if __name__ == "__main__":
    main()
