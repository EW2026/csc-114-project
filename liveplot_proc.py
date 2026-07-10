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


def _finish_param_ax(ax, title, ylabel):
    ax.set_title(title, color=INK, fontsize=11, fontweight="bold", loc="left", pad=8)
    ax.set_xlabel("epoch", color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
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
    """(gpu_util%, vram_used_gb, vram_total_gb) via nvidia-smi, or None if unavailable."""
    import subprocess
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2)
        util, used, total = (float(x) for x in out.stdout.strip().splitlines()[0].split(","))
        return util, used / 1024.0, total / 1024.0   # MiB -> GiB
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


def _draw_mem_bars(ax, ram, gpu):
    """RAM / GPU / VRAM utilization bars (GPU+VRAM show 'n/a' when nvidia-smi is unavailable)."""
    labels, vals, texts, cols = ["RAM"], [ram], [f"{ram:.0f}%"], [MON_RES["RAM"]]
    if gpu is not None:
        util, used, total = gpu
        labels += ["GPU", "VRAM"]
        vals += [util, 100.0 * used / total if total else 0.0]
        texts += [f"{util:.0f}%", f"{used:.1f}/{total:.1f}GB"]
        cols += [MON_RES["GPU"], MON_RES["VRAM"]]
    else:
        labels += ["GPU", "VRAM"]; vals += [0.0, 0.0]; texts += ["n/a", "n/a"]
        cols += [MON_NA, MON_NA]
    xs = list(range(len(labels)))
    ax.bar(xs, vals, width=0.62, color=cols, zorder=2)
    for x, v, t in zip(xs, vals, texts):
        ax.text(x, min(v, 100) + 2, t, ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xlim(-0.7, len(labels) - 0.3)
    ax.set_ylim(0, 116); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8, color=INK2)
    ax.set_title("Memory / GPU", color=INK, fontsize=12, fontweight="bold", loc="left", pad=18)
    _style_ax(ax)


def _plotter_loop(q, save_path, figsize, redraw_interval, affinity,
                  show_monitor=True, monitor_interval=1.0):
    """Runs in a CHILD process: owns the matplotlib window and its own Qt event loop.

    The training process only ships small per-step summaries through the queue (epoch metrics
    plus reduced weight/bias statistics), so nothing the training loop or the DataLoader
    workers do can stall the window -- dragging stays smooth because this loop services the
    GUI continuously, independent of training. The process is pinned to `affinity` (a spare
    core no worker uses) so it never competes with the P-cores (GPU feed) or the E-cores
    (the data-loader workers).

    The main window is a 2x4 grid: loss, accuracy, backbone weight-drift / bias-drift, then the
    head's hidden weights / output weights / hidden biases / output biases. A second, optional
    window (show_monitor) shows live per-core CPU bars grouped by tier plus RAM/GPU/VRAM.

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
    phase_boundary = None
    suptitle = None
    labels = None
    P = _empty_params()

    plt.ion()
    # constrained_layout auto-arranges the 8 panels and reflows them on resize. It costs a
    # little per draw, but that's fine now the plot has its own process and throttled redraws.
    fig, axgrid = plt.subplots(2, 4, figsize=figsize, facecolor=SURFACE, layout="constrained")
    axes = axgrid.ravel()

    # Optional SECOND window: live system monitor. Self-samples on its own ~1s timer and needs
    # only psutil (+ nvidia-smi for GPU), so it stays independent of the training queue.
    mon = None
    if show_monitor:
        try:
            import psutil
            import hardware
            mon_cfg = hardware.read() or {}
            psutil.cpu_percent(percpu=True)          # prime the baseline for the next call
            mon_fig, (mon_cpu, mon_mem) = plt.subplots(
                1, 2, figsize=(13, 4.2), facecolor=SURFACE, layout="constrained",
                gridspec_kw={"width_ratios": [6, 1]})
            try:
                mon_fig.canvas.manager.set_window_title("System monitor")
            except Exception:
                pass
            mon = (mon_fig, mon_cpu, mon_mem, mon_cfg, psutil)
        except Exception:
            mon = None                               # psutil missing -> just skip the monitor
    mon_last = 0.0
    gpu_cache = [None, 0.0]   # [last (util,used,total), last sample time]

    def redraw_monitor(now):
        mon_fig, mon_cpu, mon_mem, mon_cfg, psutil = mon
        per = psutil.cpu_percent(percpu=True)   # averaged since the previous call (~monitor_interval)
        ram = psutil.virtual_memory().percent
        # nvidia-smi is a ~50-100ms subprocess, so sample the GPU at most once per second and
        # reuse it between the faster CPU refreshes (its util barely resolves sub-second anyway).
        if mon_cfg.get("has_cuda", True) and now - gpu_cache[1] >= 1.0:
            gpu_cache[0], gpu_cache[1] = _gpu_stats(), now
        gpu = gpu_cache[0]
        mon_cpu.clear(); mon_mem.clear()
        _draw_cpu_bars(mon_cpu, mon_cfg, per)
        _draw_mem_bars(mon_mem, ram, gpu)
        mon_fig.suptitle(mon_cfg.get("cpu_name") or "System monitor",
                         color=INK, fontsize=11, fontweight="bold")
        mon_fig.canvas.draw_idle()

    def redraw():
        for ax in axes:
            ax.clear()
        # Row 1 (top): loss, accuracy, backbone weight drift, backbone bias drift.
        if hist.get("loss"):
            _plot_metric(axes[0], hist, "loss", "val_loss", "Loss", "loss", best="min")
        else:
            _placeholder(axes[0], "Loss", "loss", "waiting for first epoch")
        acc = _acc_key(hist)
        if acc:
            _plot_metric(axes[1], hist, acc, "val_" + acc, "Accuracy", "accuracy", best="max")
        else:
            _placeholder(axes[1], "Accuracy", "accuracy", "waiting for first epoch")
        _plot_quantiles(axes[2], P["bx"], P["bw"], "Backbone weight change/step", "|change| per step",
                        TRAIN, empty_note="starts at fine-tuning")
        _plot_quantiles(axes[3], P["bbx"], P["bb"], "Backbone bias change/step", "|change| per step",
                        VAL, empty_note="starts at fine-tuning")
        # Row 2 (bottom): head hidden weights, head output weights, head hidden biases, head output biases.
        _plot_quantiles(axes[4], P["x"], P["hw"], "Head hidden weights", "weight", TRAIN)
        _plot_quantiles(axes[5], P["x"], P["ow"], "Head output weights", "weight", TRAIN)
        _plot_quantiles(axes[6], P["x"], P["hb"], "Head hidden biases", "bias", VAL)
        _plot_class_lines(axes[7], P["x"], P["ob"], labels, "Head output biases (per class)", "bias")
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
                elif kind == "labels":
                    labels = msg[1]
                elif kind == "phase":
                    phase_boundary = len(hist.get("loss", []))
                    dirty = True
                elif kind == "new_fold":
                    hist, phase_boundary = {}, None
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

        # System monitor ticks on its own cadence (default 0.5s), independent of training redraws.
        if mon is not None and plt.fignum_exists(mon[0].number) and now - mon_last >= monitor_interval:
            try:
                redraw_monitor(now)
            except Exception:
                pass
            mon_last = now

        plt.pause(0.03)                       # service the GUI -> smooth dragging
        if not plt.fignum_exists(fig.number):
            return                            # user closed the (training) window


def _run_standalone_monitor(interval=0.5):
    """`python liveplot_proc.py` -- open just the live system monitor (no training run).

    Reads the cached hardware config for the tier layout, so it shows whatever tiers were
    detected last (regenerate hardware_config.json to pick up the LP-E split). Refreshes every
    `interval` seconds; GPU is polled at most once per second. Close the window to exit.
    """
    import time
    try:
        import psutil
        import hardware
    except Exception as exc:
        print("System monitor needs psutil:", exc)
        return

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
        _draw_mem_bars(ax_mem, ram, gpu_cache[0])
        fig.suptitle(cfg.get("cpu_name") or "System monitor",
                     color=INK, fontsize=11, fontweight="bold")
        fig.canvas.draw_idle()
        plt.pause(interval)


if __name__ == "__main__":
    _run_standalone_monitor()
