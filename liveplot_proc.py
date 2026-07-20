"""liveplot_proc.py -- the matplotlib pieces that must NOT drag in keras/torch.

This module is deliberately lightweight: it imports only matplotlib + numpy. The live
training plot runs in a SEPARATE process (`_plotter_loop`), and on Windows `spawn`
re-imports whatever module the target function lives in. Keeping the target here -- rather
than in visualize.py, which imports keras (and therefore torch) -- means the plot process
starts in a second or two instead of re-loading the whole DL stack.

visualize.py imports the colors + low-level helpers from here so there's one source of truth;
it only adds the higher-level figures (plot_history / plot_kfold / plot_confusion_matrix) and
the Keras callback that drives `_plotter_loop`.
"""

import os
import textwrap
import time

# Stop Qt from re-scaling the window when it's dragged across monitors with different DPI
# (the "overscales until it's cut off by the screen edge" bug). Must be set before Qt loads.
os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "0")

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


def _acc_key(hist):
    """Keras may name it 'accuracy' or 'binary_accuracy' -- find it either way."""
    return next((k for k in hist if "acc" in k.lower() and not k.startswith("val_")), None)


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
        # Put the label on the INWARD side of its marker line: when the best epoch is in the
        # right half of the panel, anchor the text to the left so it can't run off the edge or
        # bleed into the neighbouring plot; otherwise keep it to the right.
        right_half = (idx + 1) > (len(vals) + 1) / 2
        dx, halign = (-6, "right") if right_half else (6, "left")
        ax.annotate(f"best {vals[idx]:.3f}", (idx + 1, vals[idx]),
                    textcoords="offset points", xytext=(dx, 8), ha=halign,
                    color=INK2, fontsize=8, fontweight="bold")

    ax.set_title(title, color=INK, fontsize=12, fontweight="bold", loc="left", pad=10)
    ax.set_xlabel("epoch", color=INK2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    _style_ax(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2)


# --------------------------------------------------------------------------- #
# Parameter panels: quantile bands, per-class lines, and backbone drift.
# --------------------------------------------------------------------------- #
# The 9 percentiles the training callback ships for each weight/bias tensor. Kept here so
# the callback (visualize.py) and the plotter agree on one definition.
QUANTILE_LEVELS = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)


def _empty_params():
    """Accumulators the child fills from ("params", ...) messages -- one list per line."""
    return {
        "x":  [],                                   # fractional-epoch x for the head panels
        "hw": [[] for _ in QUANTILE_LEVELS],        # head hidden-layer weight quantiles
        "hb": [[] for _ in QUANTILE_LEVELS],        # head hidden-layer bias quantiles
        "ow": [[] for _ in QUANTILE_LEVELS],        # head output-layer weight quantiles
        "ob": [[] for _ in range(8)],               # head output-layer biases, one per class
        "bx": [], "bw": [[] for _ in QUANTILE_LEVELS],   # backbone weight change/step quantiles (phase 2)
        "bbx": [], "bb": [[] for _ in QUANTILE_LEVELS],  # backbone bias change/step quantiles (phase 2)
    }


def _finish_param_ax(ax, title, ylabel, n_epochs=None):
    # Titles WRAP rather than run into the neighbouring panel. At 8 panels across a 2x4 grid there
    # is roughly 34 characters of room per column at this font size; anything longer used to spill
    # over its neighbour's title and render both unreadable ("...LR health (~3e-02)oss split...").
    ax.set_title(textwrap.fill(title, 34), color=INK, fontsize=9.5, fontweight="bold",
                 loc="left", pad=6, linespacing=1.15)
    ax.set_xlabel("epoch", color=INK2, fontsize=8.5)
    ax.set_ylabel(ylabel, color=INK2, fontsize=8.5)
    ax.tick_params(labelsize=8)
    # PIN the x-axis to the current epoch count. The band panels (claims / gap / update-ratio) draw
    # an axhspan+axhline reference band and set no explicit limits, so they relied on autoscale after
    # ax.clear(). The band artist's extent persists across the clear, and autoscale then fails to
    # shrink x back down when a new fold restarts at epoch 1 -- so those panels kept showing the
    # PREVIOUS fold's full width. Pinning x here forces the reset every redraw (val_recall dodged the
    # bug only because it pins set_ylim; confusions is rebuilt fresh). Callers pass len(xs).
    if n_epochs:
        ax.set_xlim(0.5, n_epochs + 0.5)
    _style_ax(ax)


def _placeholder(ax, title, ylabel, note):
    """An empty, styled panel with a centred note (used before data arrives)."""
    _finish_param_ax(ax, title, ylabel)
    ax.text(0.5, 0.5, note, transform=ax.transAxes, ha="center", va="center",
            color=MUTED, fontsize=9, style="italic")


def _quantile_colors(base, n):
    """n alpha-graded shades of `base`: faint at the extreme percentiles, opaque at the median."""
    import matplotlib.colors as mcolors
    r, g, b = mcolors.to_rgb(base)
    mid = (n - 1) / 2
    return [(r, g, b, 0.25 + 0.65 * (1 - abs(i - mid) / mid)) for i in range(n)]


def _plot_quantiles(ax, xs, series, title, ylabel, base, empty_note="waiting for first step"):
    """Draw the 9 percentile lines (a 'band of lines') for one weight/bias tensor over training."""
    if not xs:
        _placeholder(ax, title, ylabel, empty_note)
        return
    colors = _quantile_colors(base, len(series))
    mid = len(series) // 2
    for i, ys in enumerate(series):
        pct = int(QUANTILE_LEVELS[i] * 100)
        ax.plot(xs, ys, color=colors[i], linewidth=2.0 if i == mid else 1.0,
                label=(f"p{pct}" if i in (0, mid, len(series) - 1) else None))
    _finish_param_ax(ax, title, ylabel)
    ax.legend(frameon=False, fontsize=6, labelcolor=INK2, loc="best", ncol=3)


def _plot_class_lines(ax, xs, series, labels, title, ylabel):
    """One labelled line per output class -- the 8 aircraft output biases."""
    if not xs:
        _placeholder(ax, title, ylabel, "waiting for first step")
        return
    cmap = plt.get_cmap("tab10")
    for i, ys in enumerate(series):
        name = labels[i] if labels and i < len(labels) else f"class {i}"
        ax.plot(xs, ys, color=cmap(i % 10), linewidth=1.3, label=name)
    _finish_param_ax(ax, title, ylabel)
    ax.legend(frameon=False, fontsize=6, labelcolor=INK2, loc="best", ncol=2)


# --------------------------------------------------------------------------- #
# DIAGNOSTIC PANELS -- the five that replaced the weight/bias percentile bands.
#
# The old panels showed the DISTRIBUTION of weights and biases, which looks scientific and tells
# you almost nothing: you cannot read "this class is being sacrificed" or "the learning rate is
# wrong" off a percentile band. Each panel below answers a question that has actually cost us a
# run, and each is a KILL SIGNAL you can act on while the run is still going.
#
# Every one is computed from data PerClassStats already collects -- no extra forward passes.
# --------------------------------------------------------------------------- #
BAND_OK = "#1e8449"       # healthy
BAND_WARN = "#c0392b"     # danger


def _classrow_series(rows, key):
    """rows: list of per-epoch dicts {class: {...}}. Returns (epochs, {class: [values]})."""
    if not rows:
        return [], {}
    names = sorted(rows[0].keys())
    xs = list(range(1, len(rows) + 1))
    return xs, {n: [r[n].get(key) for r in rows] for n in names}


def _plot_claims(ax, rows):
    """CLAIMS = predicted / actual, per class. THE dumping-ground detector.

    A class at 1.20 is predicting 20% more jets than exist -- it is hoovering up other classes'
    images, and its own recall looks good only because it is stealing. A class at 0.85 is starving:
    the model has quietly decided not to bet on it. Both are invisible in overall accuracy.

    This is how we found that F-15 (claims 1.17) was a dumping ground whose "good" recall was
    bought with F-16's and F-18's errors -- and that fixing it was where the grayscale gain came
    from. Watch for any line leaving the 0.85-1.15 band and STAYING out.
    """
    xs, series = _classrow_series(rows, "claims")
    if not xs:
        _placeholder(ax, "Claims (predicted / actual)", "ratio", "waiting for first epoch")
        return
    ax.axhspan(0.85, 1.15, color=BAND_OK, alpha=0.07, zorder=0)
    ax.axhline(1.0, color=INK2, lw=0.9, ls=(0, (3, 3)), alpha=0.7)
    cmap = plt.get_cmap("tab10")
    for i, (n, ys) in enumerate(sorted(series.items())):
        bad = ys[-1] is not None and not (0.85 <= ys[-1] <= 1.15)
        ax.plot(xs, ys, color=cmap(i % 10), lw=2.0 if bad else 1.2,
                label=f"{n}{' !' if bad else ''}")
    _finish_param_ax(ax, "Claims (predicted / actual)  --  dumping-ground detector", "ratio", len(xs))
    ax.legend(frameon=False, fontsize=6, labelcolor=INK2, loc="best", ncol=2)


def _plot_update_ratio(ax, rows, steps_per_epoch=None):
    """||dW|| / ||W|| per class, LOG scale. The scale-free learning-rate health check.

    The classic rule of thumb is a healthy update ratio of ~1e-3: weights should move about a tenth
    of a percent PER OPTIMIZER STEP. Far below and the layer is frozen in all but name -- exactly how
    FINETUNE_LR=1e-5 was caught doing nothing while pretending to fine-tune, the "unfrozen" backbone
    drifting ~1e-4 against its own scale. Far above and it is thrashing.

    THE UNIT TRAP: weight_delta is measured per EPOCH, not per step, and an epoch is ~33 steps. The
    first version of this panel drew the per-STEP band (3e-4..3e-3) under per-EPOCH data and painted
    a perfectly healthy run bright red. Scale the band by steps_per_epoch so the comparison is
    like-for-like; if the step count is unknown, fall back to 33 (1026 train images / batch 32).

    Raw ||dW|| is useless here because it scales with the LR and with how big the weights happen to
    be; dividing by ||W|| removes both, which is the only reason a fixed band means anything.
    """
    xs, dw = _classrow_series(rows, "weight_delta")
    _, wn = _classrow_series(rows, "weight_norm")
    if not xs:
        _placeholder(ax, "Update ratio ||dW||/||W||", "ratio (log)", "waiting for first epoch")
        return
    k = steps_per_epoch or 33
    lo, hi, mid = 3e-4 * k, 3e-3 * k, 1e-3 * k
    ax.axhspan(lo, hi, color=BAND_OK, alpha=0.08, zorder=0)
    ax.axhline(mid, color=BAND_OK, lw=0.9, ls=(0, (3, 3)), alpha=0.8)
    cmap = plt.get_cmap("tab10")
    for i, n in enumerate(sorted(dw)):
        ys = [(d / w) if (d is not None and w) else None for d, w in zip(dw[n], wn[n])]
        ax.plot(xs, ys, color=cmap(i % 10), lw=1.2, label=n)
    ax.set_yscale("log")
    _finish_param_ax(ax, f"Update ratio ||dW||/||W|| per EPOCH  --  LR health (~{mid:.0e})",
                     "ratio (log)", len(xs))
    ax.legend(frameon=False, fontsize=6, labelcolor=INK2, loc="best", ncol=2)


def _plot_gap(ax, rows):
    """TRAIN recall minus VAL recall, per class. Which class is memorising instead of learning.

    Overall accuracy hides this completely. A class at gap 0.30 has memorised its training images
    and learned nothing transferable -- more data for THAT class is the fix. A class with a small
    gap AND low recall is a different disease entirely (it cannot fit them at all), and the cure is
    the opposite: more capacity, not more data. One panel, two diagnoses.
    """
    xs, tr = _classrow_series(rows, "train_recall")
    _, va = _classrow_series(rows, "val_recall")
    if not xs:
        _placeholder(ax, "Train - Val gap (per class)", "gap", "waiting for first epoch")
        return
    ax.axhspan(-0.05, 0.15, color=BAND_OK, alpha=0.07, zorder=0)
    ax.axhline(0.30, color=BAND_WARN, lw=0.9, ls=(0, (3, 3)), alpha=0.7)
    cmap = plt.get_cmap("tab10")
    for i, n in enumerate(sorted(tr)):
        ys = [(t - v) if (t is not None and v is not None) else None
              for t, v in zip(tr[n], va[n])]
        bad = ys[-1] is not None and ys[-1] > 0.30
        ax.plot(xs, ys, color=cmap(i % 10), lw=2.0 if bad else 1.2,
                label=f"{n}{' !' if bad else ''}")
    _finish_param_ax(ax, "Train - Val gap  --  who is memorising (>0.30 = red line)", "gap", len(xs))
    ax.legend(frameon=False, fontsize=6, labelcolor=INK2, loc="best", ncol=2)


def _plot_val_recall(ax, rows):
    """VAL RECALL per class. The panel that replaces the aux-head loss split.

    Overall accuracy is an average, and an average hides a corpse. ConvNeXt at unfreeze=10 sat at a
    respectable-looking 0.765 while F-18 was at 0.519 -- it had quietly stopped being able to
    identify one of the eight aircraft, and nothing on the old dashboard said so. We only found it
    by running scripts after the fact, twice.

    A line that flattens far below the pack, or peels away downward, is a class the model has given
    up on. Cross-read it with Claims: a collapsing recall + a NEIGHBOUR over-claiming = the two
    classes have merged, and that is a capacity or LR problem, not a data problem.
    """
    xs, series = _classrow_series(rows, "val_recall")
    if not xs:
        _placeholder(ax, "Val recall per class", "recall", "waiting for first epoch")
        return
    cmap = plt.get_cmap("tab10")
    finals = {n: (ys[-1] if ys and ys[-1] is not None else 0) for n, ys in series.items()}
    worst = min(finals, key=finals.get) if finals else None
    for i, (n, ys) in enumerate(sorted(series.items())):
        lowest = (n == worst)
        ax.plot(xs, ys, color=cmap(i % 10), lw=2.2 if lowest else 1.2,
                label=f"{n} {finals[n]:.2f}{' !' if lowest else ''}")
    ax.set_ylim(0, 1)
    _finish_param_ax(ax, "Val recall per class  --  who got abandoned?", "recall", len(xs))
    ax.legend(frameon=False, fontsize=6, labelcolor=INK2, loc="lower right", ncol=2)


def _plot_confusions(ax, rows, top=5):
    """The biggest CONFUSION PAIRS over time: which two aircraft is it merging?

    Replaces the structure panel, which measured a CONSTANT. Structure-violation rate came out at
    ~56% in seven independent measurements across two architectures and never moved, because it is a
    property of the label geometry, not of the model -- and pooled over all 1462 images the errors
    break engine/tail count LESS often than random guessing would. There was never a signal there.

    This is the signal we actually chased by hand, three times. ConvNeXt sends 60% of its exclusive
    F-18 losses to F-14 (24 of 40) and over-claims F-14 at 1.14-1.42 -- a systematic MERGE of two
    classes, not scattered noise. A pair line that climbs and stays up is two aircraft collapsing
    into one; a flat spread of small lines is ordinary difficulty. Those need different fixes.
    """
    if not rows:
        _placeholder(ax, "Top confusions", "images", "waiting for first epoch")
        return
    xs = list(range(1, len(rows) + 1))
    # rank pairs by their count in the LAST epoch, so the legend tracks what is happening now
    last = rows[-1]
    pairs = []
    for true_c, r in last.items():
        for pred_c, n in (r.get("confusion") or {}).items():
            if pred_c != true_c and n:
                pairs.append(((true_c, pred_c), n))
    if not pairs:
        _placeholder(ax, "Top confusions", "images", "no errors yet")
        return
    pairs.sort(key=lambda kv: -kv[1])
    cmap = plt.get_cmap("tab10")
    for i, ((t, p), _) in enumerate(pairs[:top]):
        ys = [(ep.get(t, {}).get("confusion") or {}).get(p, 0) for ep in rows]
        ax.plot(xs, ys, color=cmap(i % 10), lw=1.6, label=f"{t}→{p}")
    _finish_param_ax(ax, "Top confusions  --  which pair is merging?", "images", len(xs))
    ax.legend(frameon=False, fontsize=7, labelcolor=INK2, loc="best", ncol=2)


# --------------------------------------------------------------------------- #
# System monitor: a SECOND window with live per-core + RAM/GPU/VRAM bars.
# Self-samples on its own ~1s timer; needs psutil, GPU stats via nvidia-smi.
# --------------------------------------------------------------------------- #
MON_P = "#2a78d6"     # Performance cores (blue)
MON_E = "#e8a33d"     # Efficient cores (amber)
MON_LPE = "#3f9e5a"   # Low Power Efficient cores (green)
MON_RES = {"RAM": "#7b61c4", "GPU": "#d94f6a", "VRAM": "#2aa6a6"}
MON_NA = "#c9c7c0"    # greyed bar / legend swatch


def _tier_names(cfg):
    """Intel P/E/LP-E tier names, or a generic scheme on AMD/other, per the detected vendor."""
    if "intel" in (cfg.get("cpu_vendor") or "").lower():
        return ("Performance", "Efficient", "Low Power Efficient")
    return ("Performance", "Efficient", "Low-power")


def _gpu_stats():
    """(gpu_util%, vram_used_gb, vram_total_gb, temp_C, power_W) via nvidia-smi, or None.

    Temperature matters on a laptop: a GPU that is thermally throttling silently halves your
    throughput, and the only symptom is that epochs get slower for no reason you can see. Watching
    it live is the difference between "the run is slow" and "the run is slow BECAUSE it is at 87C".
    """
    import subprocess
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2)
        parts = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
        util, used, total = float(parts[0]), float(parts[1]), float(parts[2])
        temp = float(parts[3]) if len(parts) > 3 and parts[3] not in ("", "N/A") else None
        power = float(parts[4]) if len(parts) > 4 and parts[4] not in ("", "N/A") else None
        return util, used / 1024.0, total / 1024.0, temp, power   # MiB -> GiB
    except Exception:
        return None


def _cpu_temp():
    """Hottest CPU core in C, or None. psutil exposes this on Linux; on Windows it usually does
    not (no WMI thermal zone without admin), so this is best-effort and simply hides if absent."""
    try:
        import psutil
        temps = psutil.sensors_temperatures() if hasattr(psutil, "sensors_temperatures") else {}
        vals = [t.current for entries in temps.values() for t in entries if t.current]
        return max(vals) if vals else None
    except Exception:
        return None


def _draw_cpu_bars(ax, cfg, per):
    """One bar per logical CPU, grouped into tier blocks; workers hatched, plot core outlined."""
    from matplotlib.patches import Patch
    names = _tier_names(cfg)
    workers = set(cfg.get("worker_affinity") or [])
    plotc = set(cfg.get("plot_affinity") or [])
    flat = lambda k: sorted(c for g in cfg.get(k, []) for c in g)
    if cfg.get("is_hybrid"):
        tiers = [(names[0], flat("p_core_groups"), MON_P),
                 (names[1], flat("e_core_groups"), MON_E),
                 (names[2], flat("lpe_core_groups"), MON_LPE)]
    else:
        tiers = [("Cores", flat("p_core_groups") or list(range(len(per))), MON_P)]
    tiers = [(n, cpus, col) for (n, cpus, col) in tiers if cpus]

    pos = 0.0
    xticks, xlabels = [], []
    for name, cpus, color in tiers:
        start = pos
        for cpu in cpus:
            val = per[cpu] if cpu < len(per) else 0.0
            is_worker, is_plot = cpu in workers, cpu in plotc
            # Hatch is drawn in the edgecolor, so worker bars need a CONTRASTING edge (white)
            # for the hatch to show even at 100%; plot cores get a thick ink outline instead.
            ax.bar(pos, val, width=0.86, color=color, zorder=2,
                   hatch="////" if is_worker else None,
                   edgecolor=(INK if is_plot else ("white" if is_worker else color)),
                   linewidth=(1.8 if is_plot else (0.8 if is_worker else 0.6)))
            xticks.append(pos); xlabels.append(str(cpu))
            pos += 1.0
        ax.text((start + pos - 1) / 2, 104, name, ha="center", va="bottom",
                color=INK2, fontsize=9, fontweight="bold")
        pos += 1.4   # gap between tier blocks

    ax.set_xlim(-0.8, max(pos - 0.6, 1))
    ax.set_ylim(0, 116)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks(xticks); ax.set_xticklabels(xlabels, fontsize=7, color=MUTED)
    ax.set_ylabel("CPU %", color=INK2, fontsize=9)
    ax.set_title("Per-core utilization  (logical CPU id below each bar)",
                 color=INK, fontsize=12, fontweight="bold", loc="left", pad=18)
    _style_ax(ax)
    handles = [Patch(facecolor=MON_NA, hatch="////", label="DataLoader worker"),
               Patch(facecolor=MON_NA, edgecolor=INK, linewidth=1.8, label="live-plot core")]
    # Anchor OUTSIDE the axes (top-right, above the plot) so it never collides with the tier
    # headers or the bars; constrained_layout reserves the margin for it.
    ax.legend(handles=handles, frameon=False, fontsize=7, labelcolor=INK2,
              loc="lower right", bbox_to_anchor=(1.0, 1.005), ncol=2, borderaxespad=0.0)


def _draw_mem_bars(ax, ram, gpu, cpu_t=None):
    """RAM / GPU / VRAM / TEMP bars (anything unavailable shows 'n/a' rather than a fake zero).

    The temp bar is scaled so 100 on the axis == 100 C, and it turns red past 83 C -- the point
    where a laptop GPU starts clocking itself down. A run that quietly halves in speed is almost
    always this.
    """
    labels, vals, texts, cols = ["RAM"], [ram], [f"{ram:.0f}%"], [MON_RES["RAM"]]
    if gpu is not None:
        util, used, total, temp, power = gpu
        labels += ["GPU", "VRAM"]
        vals += [util, 100.0 * used / total if total else 0.0]
        texts += [f"{util:.0f}%", f"{used:.1f}/{total:.1f}GB"]
        cols += [MON_RES["GPU"], MON_RES["VRAM"]]
        if temp is not None:
            labels += ["GPU degC"]
            vals += [temp]                      # axis is 0-116, so C reads directly
            texts += [f"{temp:.0f}C" + (f"  {power:.0f}W" if power else "")]
            cols += ["#c0392b" if temp >= 83 else MON_RES["GPU"]]   # 83C = throttle territory
    else:
        labels += ["GPU", "VRAM"]; vals += [0.0, 0.0]; texts += ["n/a", "n/a"]
        cols += [MON_NA, MON_NA]
    if cpu_t is not None:
        labels += ["CPU degC"]; vals += [cpu_t]
        texts += [f"{cpu_t:.0f}C"]
        cols += ["#c0392b" if cpu_t >= 90 else MON_RES["RAM"]]
    xs = list(range(len(labels)))
    ax.bar(xs, vals, width=0.62, color=cols, zorder=2)
    for x, v, t in zip(xs, vals, texts):
        ax.text(x, min(v, 100) + 2, t, ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xlim(-0.7, len(labels) - 0.3)
    ax.set_ylim(0, 116); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8, color=INK2)
    ax.set_title("Memory / GPU", color=INK, fontsize=12, fontweight="bold", loc="left", pad=18)
    _style_ax(ax)


def _plotter_loop(q, save_path, figsize, redraw_interval, affinity):
    """Runs in a CHILD process: owns the matplotlib window and its own Qt event loop.

    The training process only ships small per-step summaries through the queue (epoch metrics
    plus reduced weight/bias statistics), so nothing the training loop or the DataLoader
    workers do can stall the window -- dragging stays smooth because this loop services the
    GUI continuously, independent of training. The process is pinned to `affinity` (a spare
    core no worker uses) so it never competes with the P-cores (GPU feed) or the E-cores
    (the data-loader workers).

    The window is a 2x4 grid: loss, accuracy, backbone weight-change / bias-change, then the
    head's hidden weights / output weights / hidden biases / output biases. (The system monitor
    is a SEPARATE process -- see _monitor_loop -- so it renders in parallel and can't stutter
    these redraws, nor they it.)

    Messages (tuples on the queue):
      ("epoch", logs) | ("phase",) | ("new_fold", i, n) | ("labels", names) |
      ("params", x, hw9, hb9, ow9, ob8, bw9|None, bb9|None) | ("save", path) | ("close",).
    """
    import queue as _queue

    try:
        import psutil
        psutil.Process().cpu_affinity(list(affinity))
    except Exception:
        pass  # affinity is best-effort; the separate event loop is what fixes the lag

    hist = {}
    CR = []          # per-epoch per-class rows, from PerClassStats
    phase_boundary = None
    suptitle = None
    labels = None
    P = _empty_params()

    plt.ion()
    # constrained_layout auto-arranges the 8 panels and reflows them on resize. It costs a
    # little per draw, but that's fine now the plot has its own process and throttled redraws.
    fig, axgrid = plt.subplots(2, 4, figsize=figsize, facecolor=SURFACE, layout="constrained")
    axes = axgrid.ravel()

    def redraw():
        for ax in axes:
            ax.clear()
        # The three panels that were actually readable are kept: loss, accuracy, output biases.
        # The five weight/bias PERCENTILE BANDS that used to fill the rest are gone -- they looked
        # scientific and told you nothing you could act on. Each replacement answers a question
        # that has cost us a run, and each is a signal to KILL a run early rather than a postmortem.
        if hist.get("loss"):
            _plot_metric(axes[0], hist, "loss", "val_loss", "Loss", "loss", best="min")
        else:
            _placeholder(axes[0], "Loss", "loss", "waiting for first epoch")
        acc = _acc_key(hist)
        if acc:
            _plot_metric(axes[1], hist, acc, "val_" + acc, "Accuracy", "accuracy", best="max")
        else:
            _placeholder(axes[1], "Accuracy", "accuracy", "waiting for first epoch")
        _plot_claims(axes[2], CR)             # a class hoovering up / starving
        _plot_gap(axes[3], CR)                # who is memorising
        _plot_update_ratio(axes[4], CR)       # is the LR actually doing anything
        _plot_val_recall(axes[5], CR)         # WHICH class got abandoned (an average hides a corpse)
        _plot_confusions(axes[6], CR)         # WHICH pair is merging (F-18 -> F-14 was 60% of them)
        _plot_class_lines(axes[7], P["x"], P["ob"], labels, "Head output biases", "bias")
        if phase_boundary:  # dashed line marking where fine-tuning began
            for i, ax in enumerate(axes):
                # Metric panels (0,1) use 1-indexed epochs, so the line sits BETWEEN the two
                # epoch markers (+0.5). The param panels (2-7) use a continuous fractional-epoch
                # x where fine-tuning begins exactly at `phase_boundary` -- which is where the
                # backbone-drift curves start -- so no +0.5 there.
                xb = phase_boundary + 0.5 if i < 2 else phase_boundary
                ax.axvline(xb, color=INK2, linewidth=1.0, linestyle=(0, (2, 2)), alpha=0.6)
        fig.suptitle(suptitle or "Training", color=INK, fontsize=13, fontweight="bold")
        fig.canvas.draw_idle()

    def save(path):
        redraw()
        if path:
            try:
                # bbox_inches="tight" so edge annotations aren't clipped. Only runs on save.
                fig.savefig(path, dpi=130, facecolor=SURFACE, bbox_inches="tight")
            except Exception:
                pass  # a failed screenshot must never take the plot process down

    last_draw, dirty = 0.0, False
    while True:
        try:  # drain everything queued without blocking the event loop
            while True:
                msg = q.get_nowait()
                kind = msg[0]
                if kind == "epoch":
                    for k, v in (msg[1] or {}).items():
                        hist.setdefault(k, []).append(float(v))
                    dirty = True
                elif kind == "params":
                    _, x, hw, hb, ow, ob, bw, bb = msg
                    P["x"].append(x)
                    for i in range(len(QUANTILE_LEVELS)):
                        P["hw"][i].append(hw[i]); P["hb"][i].append(hb[i]); P["ow"][i].append(ow[i])
                    for i in range(len(P["ob"])):
                        P["ob"][i].append(ob[i] if i < len(ob) else float("nan"))
                    if bw is not None:            # backbone weight change/step quantiles (phase 2)
                        P["bx"].append(x)
                        for i in range(len(QUANTILE_LEVELS)):
                            P["bw"][i].append(bw[i])
                    if bb is not None:            # backbone bias change/step quantiles (phase 2)
                        P["bbx"].append(x)
                        for i in range(len(QUANTILE_LEVELS)):
                            P["bb"][i].append(bb[i])
                    dirty = True
                elif kind == "classrows":
                    # One dict per epoch: {class: {claims, val_recall, train_recall,
                    # weight_delta, weight_norm, confusion}}. Sent by PerClassStats
                    # via the live callback -- costs no extra forward pass.
                    CR.append(msg[1])
                    dirty = True
                elif kind == "labels":
                    labels = msg[1]
                elif kind == "phase":
                    phase_boundary = len(hist.get("loss", []))
                    dirty = True
                elif kind == "new_fold":
                    hist, phase_boundary = {}, None
                    CR = []                      # fresh per-class curves too
                    P = _empty_params()          # fresh model each fold -> fresh curves
                    suptitle = f"Cross-validation -- fold {msg[1]}/{msg[2]}"
                    dirty = True
                elif kind == "save":
                    save(msg[1])
                elif kind == "close":
                    save(save_path)          # final flush of the PNG before we exit
                    return
        except _queue.Empty:
            pass

        now = time.monotonic()
        if dirty and now - last_draw >= redraw_interval:
            redraw()
            last_draw, dirty = now, False

        plt.pause(0.03)                       # service the GUI -> smooth dragging
        if not plt.fignum_exists(fig.number):
            return                            # user closed the (training) window


def _monitor_loop(affinity=None, interval=0.5):
    """The live system-monitor window on its own event loop.

    Runs as a SEPARATE process from the training dashboard (spawned by LivePlotCallback), pinned
    to its own `affinity` cores, so a heavy dashboard redraw can never stutter the monitor and the
    two render in parallel. Also the `python liveplot_proc.py` entry point.

    Reads the cached hardware config for the tier layout (regenerate hardware_config.json to
    update it). Refreshes every `interval` seconds; GPU is polled at most once per second. Close
    the window to exit.
    """
    import time
    try:
        import psutil
        import hardware
    except Exception as exc:
        print("System monitor needs psutil:", exc)
        return
    try:
        if affinity:
            psutil.Process().cpu_affinity(list(affinity))
    except Exception:
        pass  # affinity is best-effort

    cfg = hardware.read() or {}
    psutil.cpu_percent(percpu=True)           # prime the baseline
    plt.ion()
    fig, (ax_cpu, ax_mem) = plt.subplots(
        1, 2, figsize=(13, 4.2), facecolor=SURFACE, layout="constrained",
        gridspec_kw={"width_ratios": [6, 1]})
    try:
        fig.canvas.manager.set_window_title("System monitor")
    except Exception:
        pass

    gpu_cache = [None, 0.0]
    while plt.fignum_exists(fig.number):
        now = time.monotonic()
        per = psutil.cpu_percent(percpu=True)
        ram = psutil.virtual_memory().percent
        if cfg.get("has_cuda", True) and now - gpu_cache[1] >= 1.0:
            gpu_cache[0], gpu_cache[1] = _gpu_stats(), now
        ax_cpu.clear()
        ax_mem.clear()
        _draw_cpu_bars(ax_cpu, cfg, per)
        _draw_mem_bars(ax_mem, ram, gpu_cache[0], _cpu_temp())
        fig.suptitle(cfg.get("cpu_name") or "System monitor",
                     color=INK, fontsize=11, fontweight="bold")
        fig.canvas.draw_idle()
        plt.pause(interval)


if __name__ == "__main__":
    # `python liveplot_proc.py` -- open the monitor standalone, pinned to the plot cores.
    import hardware
    _monitor_loop((hardware.read() or {}).get("plot_affinity"))
