"""
run_picker.py -- interactively browse saved training runs.

Opens one window: a selectable list of runs (newest first) on the left; clicking
a run renders its loss + accuracy curves on the right. Reads the runs saved by
machine_learning.py's DBLogger (see db.py / view_runs.py).

    python run_picker.py

Uses the same plotting as visualize.py, so the charts match the live ones.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons

from db import TrainingRun, get_session, init_db
from visualize import INK, INK2, SURFACE, _plot_metric

MAX_LISTED = 15  # keep the radio list readable; shows the most recent runs


def _fmt(x):
    return f"{x:.3f}" if isinstance(x, (int, float)) else "-"


def _load_runs():
    """Return [(id, list_label, datetime_label, history_dict), ...], newest first."""
    with get_session() as session:
        runs = session.query(TrainingRun).order_by(TrainingRun.finished_at.desc()).all()
        entries = []
        for r in runs:
            if not r.epochs:
                continue
            hist = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
            for e in r.epochs:
                hist["loss"].append(e.loss)
                hist["accuracy"].append(e.accuracy)
                hist["val_loss"].append(e.val_loss)
                hist["val_accuracy"].append(e.val_accuracy)
            list_label = (f"#{r.id}  {r.finished_at.strftime('%m-%d %H:%M')}  "
                          f"val_acc={_fmt(r.best_val_accuracy)}")
            entries.append((r.id, list_label, r.label, hist))
    return entries


def _render(ax_loss, ax_acc, entry):
    """Draw one run's curves into the two right-hand axes."""
    _, _, dt_label, hist = entry
    ax_loss.clear()
    ax_acc.clear()
    _plot_metric(ax_loss, hist, "loss", "val_loss",
                 f"Loss  --  run {dt_label}", "binary cross-entropy", best="min")
    _plot_metric(ax_acc, hist, "accuracy", "val_accuracy",
                 "Accuracy", "accuracy", best="max")


def run_picker() -> None:
    init_db()
    entries = _load_runs()
    if not entries:
        print("No training runs recorded yet. Run:  python machine_learning.py")
        return

    shown = entries[:MAX_LISTED]
    if len(entries) > MAX_LISTED:
        print(f"Showing the {MAX_LISTED} most recent of {len(entries)} runs.")

    fig = plt.figure(figsize=(13, 7), facecolor=SURFACE)
    fig.suptitle("F-14 classifier -- training runs", color=INK,
                 fontsize=14, fontweight="bold", x=0.02, ha="left")

    # Left: selectable list of runs.
    rax = fig.add_axes([0.02, 0.08, 0.30, 0.82], facecolor=SURFACE)
    rax.set_title("select a run", color=INK2, fontsize=10, loc="left", pad=8)
    radio = RadioButtons(rax, [e[1] for e in shown])
    for lbl in radio.labels:
        lbl.set_fontsize(9)
        lbl.set_color(INK)

    # Right: the selected run's charts.
    ax_loss = fig.add_axes([0.40, 0.56, 0.56, 0.33])
    ax_acc = fig.add_axes([0.40, 0.10, 0.56, 0.33])

    label_to_index = {e[1]: i for i, e in enumerate(shown)}

    def on_select(label):
        _render(ax_loss, ax_acc, shown[label_to_index[label]])
        fig.canvas.draw_idle()

    radio.on_clicked(on_select)
    _render(ax_loss, ax_acc, shown[0])  # newest by default
    # Keep a reference so the widget isn't garbage-collected.
    fig._run_radio = radio
    plt.show()


if __name__ == "__main__":
    run_picker()
