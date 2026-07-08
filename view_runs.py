"""
view_runs.py -- browse the training runs saved in the database.

    python view_runs.py                 # list every run (id, finished, epochs, best metrics)
    python view_runs.py 3               # print every epoch's metrics for run #3
    python view_runs.py 3 --plot        # chart run #3 from the stored data
    python view_runs.py latest          # detail for the most recent run
    python view_runs.py latest --plot

Runs are recorded automatically each time machine_learning.py finishes training.
"""

from __future__ import annotations

import argparse

from db import TrainingRun, get_session, init_db


def _fmt(x, nd=4):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else "-"


def list_runs() -> None:
    with get_session() as session:
        runs = session.query(TrainingRun).order_by(TrainingRun.finished_at).all()
        if not runs:
            print("No training runs recorded yet. Run:  python machine_learning.py")
            return
        print(f"{'id':>3}  {'finished':<19}  {'epochs':>6}  {'early':>5}  "
              f"{'best_val_loss':>13}  {'best_val_acc':>12}")
        print("-" * 74)
        for r in runs:
            print(f"{r.id:>3}  {r.label:<19}  {r.epochs_completed:>6}  "
                  f"{('yes' if r.stopped_early else 'no'):>5}  "
                  f"{_fmt(r.best_val_loss):>13}  {_fmt(r.best_val_accuracy):>12}")


def _resolve(session, which: str) -> TrainingRun | None:
    if which == "latest":
        return session.query(TrainingRun).order_by(TrainingRun.finished_at.desc()).first()
    return session.get(TrainingRun, int(which))


def show_run(which: str) -> None:
    with get_session() as session:
        run = _resolve(session, which)
        if run is None:
            print(f"No run found for {which!r}.")
            return
        print(f"Run #{run.id}  finished {run.label}  "
              f"(batch_size={run.batch_size}, img_size={run.img_size}, "
              f"stopped_early={'yes' if run.stopped_early else 'no'})")
        print(f"{'epoch':>5}  {'loss':>9}  {'accuracy':>9}  {'val_loss':>9}  {'val_acc':>9}")
        print("-" * 50)
        for e in run.epochs:
            print(f"{e.epoch:>5}  {_fmt(e.loss):>9}  {_fmt(e.accuracy):>9}  "
                  f"{_fmt(e.val_loss):>9}  {_fmt(e.val_accuracy):>9}")


def plot_run(which: str) -> None:
    from visualize import plot_history  # imported lazily (pulls in matplotlib/keras)

    with get_session() as session:
        run = _resolve(session, which)
        if run is None:
            print(f"No run found for {which!r}.")
            return
        hist = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
        for e in run.epochs:
            hist["loss"].append(e.loss)
            hist["accuracy"].append(e.accuracy)
            hist["val_loss"].append(e.val_loss)
            hist["val_accuracy"].append(e.val_accuracy)
        label = run.label
    plot_history(hist, save_path=f"run_{label.replace(':', '').replace(' ', '_')}.png")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="View saved training runs.")
    parser.add_argument("run", nargs="?", help="run id or 'latest' (omit to list all runs)")
    parser.add_argument("--plot", action="store_true", help="chart the run instead of printing epochs")
    parser.add_argument("--list", action="store_true", help="just print the run table, no chart")
    args = parser.parse_args(argv)

    init_db()
    if args.run is None:
        # No run given: show the table AND pop up the latest run's chart, so running
        # the file directly produces something visual. Use --list to skip the chart.
        list_runs()
        if not args.list:
            with get_session() as session:
                has_runs = session.query(TrainingRun.id).first() is not None
            if has_runs:
                print("\nOpening the latest run's chart...  (--list to skip, '<id> --plot' for a specific run)")
                plot_run("latest")
    elif args.plot:
        plot_run(args.run)
    else:
        show_run(args.run)


if __name__ == "__main__":
    main()
