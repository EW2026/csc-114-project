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
from pathlib import Path

# liveplot_proc sets the Qt DPI env var and imports matplotlib, and is the single source of
# truth for the palette + low-level plot helpers (kept keras-free so the live-plot subprocess
# can import it without dragging in torch). Import it before we touch pyplot.
from liveplot_proc import (TRAIN, VAL, INK, INK2, MUTED, GRID, AXIS, SURFACE,
                           QUANTILE_LEVELS, _acc_key, _style_ax, _plot_metric,
                           _plotter_loop, _monitor_loop)
import matplotlib.pyplot as plt
import numpy as np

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
# Public: live view during training (the plot loop lives in liveplot_proc)
# --------------------------------------------------------------------------- #
try:
    import atexit
    import multiprocessing as mp

    import keras

    class LivePlotCallback(keras.callbacks.Callback):
        """Live 2x4 dashboard you can watch during training: loss, accuracy, and the
        distribution of the classifier head's weights & biases (plus backbone drift once
        fine-tuning starts).

        The plot runs in a SEPARATE process (`_plotter_loop`) pinned to a spare core no worker
        uses, so the window keeps its own event loop and stays smooth to drag no matter how busy
        the training process and the DataLoader workers are. This callback forwards small per-step
        summaries over a queue and never blocks training on the plot (a full queue drops a frame).

        Every PER-STEP snapshot reduces the head's ~165k parameters to a handful of numbers --
        9 percentiles for each weight/bias tensor, the 8 raw output biases, and one mean-|drift|
        scalar for the fine-tuned backbone -- all computed on-device so only the scalars cross the
        queue. `new_fold` resets everything so cross-validation reuses one window across folds.
        """

        def __init__(self, save_path="training_curves.png", min_interval=0.3,
                     figsize=(18, 8), affinity=None, class_names=None,
                     track_params=True, snapshot_every=1, monitor=True, monitor_interval=0.5):
            super().__init__()
            self.save_path = save_path
            self.min_interval = min_interval        # seconds between redraws (throttle, in child)
            self.figsize = figsize
            self.class_names = list(class_names) if class_names else None
            self.track_params = track_params        # snapshot head/backbone params each step
            self.snapshot_every = max(1, int(snapshot_every))  # sample every Nth step
            self.monitor = monitor                  # open the separate system-monitor window
            self.monitor_interval = monitor_interval  # monitor refresh cadence (s); GPU capped at 1s
            if affinity is None:
                # Not told where to pin -> read the spare core from the cached hardware config
                # (pure JSON, no torch). None there (or no cache) means "don't pin".
                import hardware
                affinity = (hardware.read() or {}).get("plot_affinity")
            self.affinity = affinity
            self._q = None
            self._proc = None          # dashboard process
            self._mon_proc = None      # system-monitor process (separate, so they don't fight)
            self._reset_run_state()

        # ---- parameter-tracking state ---------------------------------------------------- #
        def _reset_run_state(self):
            """Clear per-run tracking (called at init and on each new CV fold)."""
            self._epoch = 0
            self._steps_per_epoch = None
            self._max_batch = 0
            self._hidden_dense = None
            self._output_dense = None
            self._backbone = None
            self._ft = False                        # has fine-tuning (phase 2) started?
            self._bb_w_vars = self._bb_b_vars = None
            self._bb_w_prev = self._bb_b_prev = None   # previous snapshot, for per-step change
            self._q_levels = None

        def _locate_layers(self):
            """Find the head's two Dense layers and the backbone submodel on the current model."""
            dense = [l for l in self.model.layers if l.__class__.__name__ == "Dense"]
            self._hidden_dense = dense[0] if dense else None
            self._output_dense = dense[-1] if dense else None
            self._backbone = next((l for l in self.model.layers
                                   if isinstance(l, keras.Model)), None)

        def _quantiles(self, var):
            """9 percentiles of a weight/bias tensor, computed on-device (torch).

            .detach() is essential: the head's weights carry requires_grad during training, so
            reducing them without detaching would build autograd graph and leak memory each step.
            """
            import torch
            t = torch.as_tensor(keras.ops.convert_to_tensor(var)).detach().flatten().to(torch.float32)
            return torch.quantile(t, self._q_levels.to(t.device)).tolist()

        def _backbone_flat(self):
            """Concatenated flattened CURRENT backbone weights & biases (detached float tensors)."""
            import torch

            def cat(vars_):
                if not vars_:
                    return None
                parts = [torch.as_tensor(keras.ops.convert_to_tensor(v)).detach().flatten().to(torch.float32)
                         for v in vars_]
                return torch.cat(parts)

            return cat(self._bb_w_vars), cat(self._bb_b_vars)

        def _rate_quantiles(self, cur, prev):
            """9 percentiles of |cur - prev| -- the per-parameter change since the last snapshot.

            This is the backbone panels' signal: the median line tracks how fast the backbone is
            still moving (rises at fine-tune, decays as it converges), the bands show whether a
            few params move far more than the rest. Not cumulative, so it isn't a monotone curve.
            """
            import torch
            if cur is None or prev is None or cur.numel() == 0:
                return None
            d = torch.abs(cur - prev)
            return torch.quantile(d, self._q_levels.to(d.device)).tolist()

        def _start_backbone_tracking(self):
            """At fine-tune start: grab the backbone's trainable weight/bias vars and snapshot
            their current values as the first 'previous' for per-step change tracking."""
            import torch
            self._bb_w_vars, self._bb_b_vars = [], []
            if self._backbone is not None:
                for var in self._backbone.trainable_weights:
                    t = torch.as_tensor(keras.ops.convert_to_tensor(var))
                    (self._bb_b_vars if t.ndim == 1 else self._bb_w_vars).append(var)
            self._bb_w_prev, self._bb_b_prev = self._backbone_flat()

        # ---- plot processes -------------------------------------------------------------- #
        def _split_affinity(self):
            """Split the plot cores between the dashboard and the (separate) monitor process.

            The dashboard is the heavy one (8 growing panels) -- give it the bulk of the cores;
            the monitor is light (a few dozen bars at ~1s) -- 2 cores are plenty. With enough
            cores they run on DISJOINT E-cores, so neither can stutter the other; too few to
            split and they just share.
            """
            cores = list(self.affinity or [])
            if len(cores) >= 3:
                return cores[:-2], cores[-2:]       # dashboard: the rest | monitor: last 2
            return (cores or None), (cores or None)

        def _ensure_proc(self):
            if self._proc is not None and self._proc.is_alive():
                return
            ctx = mp.get_context("spawn")
            self._q = ctx.Queue(maxsize=2048)       # roomy: per-step param frames are tiny
            dash_aff, mon_aff = self._split_affinity()
            self._proc = ctx.Process(
                target=_plotter_loop,
                args=(self._q, self.save_path, self.figsize, self.min_interval, dash_aff),
                daemon=True,                        # dies with the training process
            )
            self._proc.start()
            if self.monitor and (self._mon_proc is None or not self._mon_proc.is_alive()):
                self._mon_proc = ctx.Process(
                    target=_monitor_loop, args=(mon_aff, self.monitor_interval), daemon=True)
                self._mon_proc.start()
            atexit.register(self._shutdown)
            if self.class_names:
                self._send(("labels", self.class_names))

        def _send(self, msg):
            if self._q is None:
                return
            try:
                self._q.put_nowait(msg)
            except Exception:
                pass  # queue full -> drop this frame; training must never block on the plot

        # ---- keras hooks ----------------------------------------------------------------- #
        def on_train_begin(self, logs=None):
            self._ensure_proc()
            if self.track_params:
                import torch
                self._locate_layers()               # re-locate on the current model (per fold/phase)
                self._steps_per_epoch = (self.params or {}).get("steps")
                self._q_levels = torch.tensor(QUANTILE_LEVELS, dtype=torch.float32)

        def on_epoch_begin(self, epoch, logs=None):
            self._epoch = epoch                     # continues across phases (initial_epoch)
            self._max_batch = 0

        def new_fold(self, fold, folds):
            """Reset every curve for a fresh cross-validation fold and title the window."""
            self._ensure_proc()
            self._reset_run_state()
            self._send(("new_fold", fold, folds))

        def mark_phase(self):
            """Record the current epoch as a phase boundary AND start backbone change tracking."""
            if self.track_params:
                self._start_backbone_tracking()     # first 'previous' = weights as fine-tuning begins
                self._ft = True
            self._send(("phase",))

        def on_train_batch_end(self, batch, logs=None):
            if not (self.track_params and self._hidden_dense is not None):
                return
            self._max_batch = max(self._max_batch, batch + 1)
            if batch % self.snapshot_every:
                return
            spe = self._steps_per_epoch or self._max_batch or 1
            x = self._epoch + min(1.0, (batch + 1) / spe)   # fractional-epoch x
            try:
                hw = self._quantiles(self._hidden_dense.kernel)
                hb = self._quantiles(self._hidden_dense.bias)
                ow = self._quantiles(self._output_dense.kernel)
                ob = keras.ops.convert_to_numpy(self._output_dense.bias).ravel().tolist()
                bw = bb = None
                if self._ft:                        # per-step change quantiles (vs last snapshot)
                    cur_w, cur_b = self._backbone_flat()
                    bw = self._rate_quantiles(cur_w, self._bb_w_prev)
                    bb = self._rate_quantiles(cur_b, self._bb_b_prev)
                    self._bb_w_prev, self._bb_b_prev = cur_w, cur_b
                self._send(("params", x, hw, hb, ow, ob, bw, bb))
            except Exception:
                pass  # instrumentation must never break training

        def on_epoch_end(self, epoch, logs=None):
            self._ensure_proc()
            self._send(("epoch", {k: float(v) for k, v in (logs or {}).items()}))

        def on_train_end(self, logs=None):
            self._send(("save", self.save_path))
            if self.save_path:
                print(f"Saved {self.save_path}")

        def _shutdown(self):
            """Flush the dashboard's PNG and stop both plot processes (runs at interpreter exit).

            The dashboard exits as soon as it processes "close", so join returns promptly; the
            generous timeout only matters if it's still spawning (importing matplotlib) when we
            ask it to close, so its final PNG isn't cut off. The monitor has no PNG and no queue,
            so it's just terminated (it's a daemon and would die with us anyway).
            """
            if self._proc is not None and self._proc.is_alive():
                self._send(("close",))
                self._proc.join(timeout=10.0)
                if self._proc.is_alive():
                    self._proc.terminate()
            if self._mon_proc is not None and self._mon_proc.is_alive():
                self._mon_proc.terminate()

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
