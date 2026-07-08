"""
binary_plots.py -- the 2x2 "is it an F-14?" confusion matrix for the binary tools
(classify_candidates.py, test_image.py). Kept here in f14_binary/ so the shared
visualize.py stays focused on the multi-class identifier.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # reach the shared palette

import matplotlib.pyplot as plt
import numpy as np

from visualize import INK, INK2, SURFACE, TRAIN, VAL


def plot_confusion(tp, fp, fn, tn, save_path="ai_accuracy.png", show=True, threshold=0.5):
    """2x2 confusion of the model's F-14 guess vs. your ground-truth 'is it an F-14?'."""
    n = tp + fp + fn + tn
    acc = (tp + tn) / n if n else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")

    grid = np.array([[tp, fp], [fn, tn]], dtype=float)
    is_correct = np.array([[True, False], [False, True]])

    fig, ax = plt.subplots(figsize=(6.2, 5.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for (i, j), val in np.ndenumerate(grid):
        base = TRAIN if is_correct[i, j] else VAL
        alpha = 0.18 + 0.72 * (val / grid.max() if grid.max() else 0)
        ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, facecolor=base, alpha=alpha,
                                   edgecolor=SURFACE, linewidth=3))
        ax.text(j + 0.5, 1 - i + 0.5, f"{int(val)}", ha="center", va="center",
                fontsize=22, fontweight="bold", color=INK)

    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5])
    ax.set_yticks([0.5, 1.5])
    ax.set_xticklabels(["you: F-14", "you: not F-14"], fontsize=10, color=INK2)
    ax.set_yticklabels(["model: not F-14", "model: F-14"], fontsize=10, color=INK2)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_title("AI guess vs. your decision", color=INK, fontsize=13,
                 fontweight="bold", loc="left", pad=12)
    fig.text(0.5, 0.02,
             f"n={n}   threshold={threshold:.0%}   accuracy {acc:.0%}   "
             f"precision {precision:.0%}   recall {recall:.0%}",
             ha="center", fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))

    if save_path:
        fig.savefig(save_path, dpi=130, facecolor=SURFACE, bbox_inches="tight")
        print(f"Saved {save_path}")
    if show:
        plt.show()
    return fig
