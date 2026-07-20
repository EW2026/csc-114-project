"""
plot_samples.py -- bar-chart PNG of the ensemble's per-model calls over a folder of test images.

One panel per image, four bars (convnext / efficientnet / inception / ENSEMBLE): bar height = that
model's confidence in its OWN top prediction, and the class it called is under the bar. Colour:
green = that model got the true class (parsed from the filename prefix), red = wrong, grey = the
image is UNLABELED / out-of-vocabulary (a 737, a car -- there is no correct fighter, so right/wrong
is meaningless). The panel title shows the ensemble's answer and whether it was right.

Regenerate whenever you add images to the folder.

    python plot_samples.py                          # ../samples_test -> samples_test_eval.png
    python plot_samples.py <folder> [<out.png>]
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import identify_ensemble as ie

HERE = Path(__file__).resolve().parent
BAR_LABELS = ["convnext", "efficientnet", "inception", "ENSEMBLE"]


def main() -> None:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "samples_test"
    out = sys.argv[2] if len(sys.argv) > 2 else "samples_test_eval.png"
    imgs = sorted(str(f) for f in folder.rglob("*") if f.suffix.lower() in ie._IMG_EXTS)
    if not imgs:
        print(f"no images under {folder}"); return

    cols = 2
    rows = (len(imgs) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5.2, rows * 2.5))
    axes = axes.flatten()
    ncorrect = nlab = 0

    for ax, path in zip(axes, imgs):
        cls, probs, per = ie.identify(path)
        true = ie._label_from_name(Path(path).name)
        preds = [ie.CLASSES[int(p.argmax())] for _, _, p in per] + [cls]
        vals = [float(p.max()) for _, _, p in per] + [float(probs.max())]
        if true:
            nlab += 1; ncorrect += (cls == true)
            colors = ["#2ca02c" if pr == true else "#d62728" for pr in preds]
            title = f"{Path(path).name}  (true: {true} - {'OK' if cls == true else 'WRONG'})"
            tcol = "#2ca02c" if cls == true else "#d62728"
        else:
            colors = ["#7f7f7f"] * 4          # unlabeled / out-of-vocabulary: no correct answer
            title = f"{Path(path).name}  (unlabeled -> {cls})"
            tcol = "#333333"
        ax.bar(range(4), vals, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_xticks(range(4))
        ax.set_xticklabels([f"{m}\n->{pr}" for m, pr in zip(BAR_LABELS, preds)], fontsize=6.5)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=6)
        ax.set_title(title, fontsize=8, color=tcol)
        ax.set_ylim(0, 1.08)
        ax.axhline(0.5, ls=":", c="gray", lw=0.6)
        ax.tick_params(axis="y", labelsize=6)

    for ax in axes[len(imgs):]:
        ax.axis("off")
    fig.suptitle(f"{folder.name} on the 3-model ensemble  --  each model's top call + confidence "
                 f"(green=correct, red=wrong, grey=not-a-fighter)   |   {ncorrect}/{nlab} labeled correct",
                 fontsize=10, y=0.997)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"saved {out}  ({len(imgs)} images, {ncorrect}/{nlab} labeled correct)")


if __name__ == "__main__":
    main()
