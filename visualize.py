"""
visualize.py -- shared matplotlib views of model training (used by both the
multi-class aircraft identifier and f14_binary/).

- plot_history / LivePlotCallback: loss + accuracy curves for any training run.
- plot_kfold: per-fold accuracy bars for cross-validation.
- plot_confusion_matrix: an NxN confusion matrix (e.g. the identifier's predicted
  vs. actual aircraft type -- see evaluate.py).

    from visualize import LivePlotCallback
    model.fit(..., callbacks=[LivePlotCallback()])   # live curves, saves a PNG

Standalone: `python visualize.py` renders whatever training_log CSV it finds.
"""

import csv
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Categorical colors from the dataviz reference palette (light surface), validated
# colorblind-safe: blue vs. orange is the maximally separated pair.
TRAIN = "#2a78d6"   # blue   -- slot 1
VAL = "#eb6834"     # orange -- slot 8
INK = "#0b0b0b"     # primary text
INK2 = "#52514e"    # secondary text
MUTED = "#898781"   # axis ticks / guides
GRID = "#e1e0d9"    # hairline gridlines
AXIS = "#c3c2b7"    # baseline / axis
SURFACE = "#fcfcfb"  # chart surface

HERE = Path(__file__).parent


# --------------------------------------------------------------------------- #
# Input normalization: accept a Keras History, a plain dict, or a CSV/JSON path
# --------------------------------------------------------------------------- #
def _to_history_dict(history):
    if hasattr(history, "history"):          # Keras History object
        return history.history
    if isinstance(history, dict):
        return history
    if isinstance(history, (str, Path)):
        path = Path(history)
        if path.suffix.lower() == ".json":
            return json.loads(path.read_text())
        if path.suffix.lower() == ".csv":    # Keras CSVLogger format
            rows = list(csv.DictReader(path.open()))
            cols = [c for c in rows[0].keys() if c != "epoch"]
            return {c: [float(r[c]) for r in rows] for c in cols}
    raise TypeError(f"Unsupported history type: {type(history)!r}")


def _acc_key(hist):
    """Keras may name it 'accuracy' or 'binary_accuracy' -- find it either way."""
    return next((k for k in hist if "acc" in k.lower() and not k.startswith("val_")), None)


# --------------------------------------------------------------------------- #
# Shared styling
# --------------------------------------------------------------------------- #
def _style_ax(ax):
    ax.set_facecolor(SURFACE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _plot_metric(ax, hist, train_key, val_key, title, ylabel, best="min"):
    epochs = range(1, len(hist[train_key]) + 1)
    ax.plot(epochs, hist[train_key], color=TRAIN, linewidth=2,
            marker="o", markersize=4, label="train")

    if val_key and val_key in hist:
        vals = hist[val_key]
        ax.plot(epochs, vals, color=VAL, linewidth=2,
                marker="o", markersize=4, label="validation")
        # Mark the epoch EarlyStopping would restore to (best val metric).
        idx = int(np.argmin(vals)) if best == "min" else int(np.argmax(vals))
        ax.axvline(idx + 1, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), alpha=0.7)
        ax.annotate(f"best {vals[idx]:.3f}", (idx + 1, vals[idx]),
                    textcoords="offset points", xytext=(6, 8),
                    color=INK2, fontsize=8, fontweight="bold")

    ax.set_title(title, color=INK, fontsize=12, fontweight="bold", loc="left", pad=10)
    ax.set_xlabel("epoch", color=INK2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    _style_ax(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2)


# --------------------------------------------------------------------------- #
# Public: finished-run curves
# --------------------------------------------------------------------------- #
def plot_history(history, save_path="training_curves.png", show=True, title="Training"):
    """Loss + accuracy curves (train vs. validation) for one training run."""
    hist = _to_history_dict(history)
    acc = _acc_key(hist)

    n = 2 if acc else 1
    fig, axes = plt.subplots(1, n, figsize=(6.5 * n, 4.6), facecolor=SURFACE)
    axes = np.atleast_1d(axes)

    _plot_metric(axes[0], hist, "loss", "val_loss",
                 "Loss", "loss", best="min")
    if acc:
        _plot_metric(axes[1], hist, acc, "val_" + acc,
                     "Accuracy", "accuracy", best="max")

    fig.suptitle(title, color=INK, fontsize=14, fontweight="bold", x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    if save_path:
        fig.savefig(save_path, dpi=130, facecolor=SURFACE, bbox_inches="tight")
        print(f"Saved {save_path}")
    if show:
        plt.show()
    return fig


# --------------------------------------------------------------------------- #
# Public: k-fold summary
# --------------------------------------------------------------------------- #
def plot_kfold(accuracies, losses=None, save_path="kfold_results.png", show=True):
    """Per-fold accuracy bars with the cross-validation mean drawn across."""
    accuracies = np.asarray(accuracies, dtype=float)
    folds = np.arange(1, len(accuracies) + 1)
    mean, std = accuracies.mean(), accuracies.std()

    fig, ax = plt.subplots(figsize=(7, 4.6), facecolor=SURFACE)
    ax.bar(folds, accuracies, width=0.6, color=TRAIN, zorder=2)
    ax.axhline(mean, color=VAL, linewidth=2, zorder=3)
    ax.annotate(f"mean {mean:.3f} +/- {std:.3f}", (folds[-1] + 0.5, mean),
                textcoords="offset points", xytext=(4, 4),
                color=INK2, fontsize=9, fontweight="bold", ha="right")

    ax.set_ylim(0, 1)
    ax.set_xticks(folds)
    ax.set_title(f"Stratified {len(accuracies)}-fold cross-validation",
                 color=INK, fontsize=12, fontweight="bold", loc="left", pad=10)
    ax.set_xlabel("fold", color=INK2, fontsize=10)
    ax.set_ylabel("validation accuracy", color=INK2, fontsize=10)
    _style_ax(ax)

    if save_path:
        fig.savefig(save_path, dpi=130, facecolor=SURFACE, bbox_inches="tight")
        print(f"Saved {save_path}")
    if show:
        plt.show()
    return fig


# --------------------------------------------------------------------------- #
# Public: NxN confusion matrix (predicted vs actual class)
# --------------------------------------------------------------------------- #
def plot_confusion_matrix(cm, labels, save_path="identifier_confusion.png", show=True,
                          title="Identifier confusion (validation set)"):
    """
    Heatmap of an NxN confusion matrix. Rows = actual class, cols = predicted class;
    the diagonal is correct predictions. Off-diagonal cells show which types the model
    mixes up (e.g. F-14 vs F-15). Cell shade scales with count.
    """
    cm = np.asarray(cm, dtype=float)
    total = cm.sum()
    correct = float(np.trace(cm))
    acc = correct / total if total else float("nan")
    row_sums = cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(8, 7), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    peak = cm.max() if cm.max() else 1
    for (i, j), val in np.ndenumerate(cm):
        # diagonal (correct) = blue; off-diagonal (confusion) = orange
        base = TRAIN if i == j else VAL
        alpha = 0.12 + 0.78 * (val / peak)
        ax.add_patch(plt.Rectangle((j, len(labels) - 1 - i), 1, 1, facecolor=base,
                                   alpha=alpha if val else 0.0,
                                   edgecolor=SURFACE, linewidth=2))
        if val:
            ax.text(j + 0.5, len(labels) - 1 - i + 0.5, f"{int(val)}",
                    ha="center", va="center", fontsize=11, fontweight="bold", color=INK)

    ax.set_xlim(0, len(labels))
    ax.set_ylim(0, len(labels))
    ax.set_xticks([k + 0.5 for k in range(len(labels))])
    ax.set_yticks([k + 0.5 for k in range(len(labels))])
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9, color=INK2)
    ax.set_yticklabels(list(reversed(labels)), fontsize=9, color=INK2)
    ax.tick_params(length=0)
    ax.set_xlabel("predicted", color=INK2, fontsize=10)
    ax.set_ylabel("actual", color=INK2, fontsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # per-class recall (diagonal / row total), printed beside each row
    for i, lbl in enumerate(labels):
        r = cm[i, i] / row_sums[i, 0] if row_sums[i, 0] else 0.0
        ax.text(len(labels) + 0.1, len(labels) - 1 - i + 0.5, f"{r:.0%}",
                ha="left", va="center", fontsize=8, color=MUTED)

    ax.set_title(title, color=INK, fontsize=13, fontweight="bold", loc="left", pad=12)
    fig.text(0.5, 0.01, f"n={int(total)}   overall accuracy {acc:.0%}   "
             f"(blue diagonal = correct; right column = per-class recall)",
             ha="center", fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))

    if save_path:
        fig.savefig(save_path, dpi=130, facecolor=SURFACE, bbox_inches="tight")
        print(f"Saved {save_path}")
    if show:
        plt.show()
    return fig


# --------------------------------------------------------------------------- #
# Public: live view during training
# --------------------------------------------------------------------------- #
try:
    import keras

    class LivePlotCallback(keras.callbacks.Callback):
        """Live loss + accuracy curves you can watch during training.

        Redraws are THROTTLED to at most once per `min_interval` seconds. A full matplotlib
        clear+replot per epoch (plus tight_layout) is what made the old version crawl -- once
        epochs get fast (e.g. with parallel data loading) the redraw dominated. We also set
        fixed margins ONCE instead of re-running the expensive tight_layout every epoch.
        `new_fold` resets the curve so cross-validation can reuse one window across folds.
        """

        def __init__(self, save_path="training_curves.png", min_interval=0.5):
            super().__init__()
            self.save_path = save_path
            self.min_interval = min_interval        # seconds between redraws (throttle)
            self.hist = {}
            self.fig = None
            self._phase_boundary = None
            self._suptitle = None
            self._last_draw = 0.0

        def on_train_begin(self, logs=None):
            plt.ion()
            if self.fig is None:  # reuse across phases (head -> fine-tune) for one continuous curve
                self.fig, self.axes = plt.subplots(1, 2, figsize=(13, 4.6), facecolor=SURFACE)
                # Fixed margins set ONCE -- avoids calling the pricey tight_layout every epoch.
                self.fig.subplots_adjust(left=0.06, right=0.98, top=0.88, bottom=0.12, wspace=0.18)

        def new_fold(self, fold, folds):
            """Reset the curve for a fresh cross-validation fold and title the window."""
            self.hist = {}
            self._phase_boundary = None
            self._last_draw = 0.0
            self._suptitle = f"Cross-validation -- fold {fold}/{folds}"

        def mark_phase(self):
            """Record the current epoch as a phase boundary (drawn as a dashed line)."""
            self._phase_boundary = len(self.hist.get("loss", []))

        def _redraw(self):
            acc = _acc_key(self.hist)
            for ax in self.axes:
                ax.clear()
            _plot_metric(self.axes[0], self.hist, "loss", "val_loss",
                         "Loss", "loss", best="min")
            if acc:
                _plot_metric(self.axes[1], self.hist, acc, "val_" + acc,
                             "Accuracy", "accuracy", best="max")
            if self._phase_boundary:  # mark where fine-tuning began
                for ax in self.axes:
                    ax.axvline(self._phase_boundary + 0.5, color=INK2, linewidth=1.2,
                               linestyle=(0, (2, 2)), alpha=0.8)
                    ax.annotate("fine-tune", (self._phase_boundary + 0.5, ax.get_ylim()[1]),
                                textcoords="offset points", xytext=(4, -10),
                                color=INK2, fontsize=8, fontweight="bold")
            if self._suptitle:
                self.fig.suptitle(self._suptitle, color=INK, fontsize=12, fontweight="bold")
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()

        def on_epoch_end(self, epoch, logs=None):
            for k, v in (logs or {}).items():
                self.hist.setdefault(k, []).append(float(v))
            now = time.monotonic()
            if self._last_draw and now - self._last_draw < self.min_interval:
                return                       # throttle: skip this redraw, keep training fast
            self._last_draw = now
            self._redraw()

        def on_train_end(self, logs=None):
            self._redraw()                   # always show the final epoch, even if throttled
            plt.ioff()
            if self.save_path:
                self.fig.savefig(self.save_path, dpi=130, facecolor=SURFACE, bbox_inches="tight")
                print(f"Saved {self.save_path}")

except ImportError:  # keras not importable -- plotting-only use is still fine
    LivePlotCallback = None


# --------------------------------------------------------------------------- #
# Standalone
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    # Render whichever training log is present (identifier first, then legacy binary).
    for name in ("multiclass_training_log.csv", "training_log.csv", "history.json"):
        p = HERE / name
        if p.exists():
            plot_history(p, title=f"Training ({name})")
            break
    else:
        print("No training log found. Train first (python train.py), then re-run this.")
