"""
db.py -- SQLAlchemy storage for candidate F-14 images the search agent finds.

The image bytes live on disk in staging/; this DB only tracks metadata and the
review status. Nothing enters the training set automatically: every row starts
'pending' and must be moved to 'approved' by a human (review.py) before promote.py
copies it into data/.

Status lifecycle:  pending -> approved -> promoted
                   pending -> rejected
"""

from __future__ import annotations

import datetime as dt
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import String, Integer, DateTime, Float, Boolean, ForeignKey, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker, relationship

HERE = Path(__file__).parent
DB_PATH = HERE / "candidates.db"

# Review states
PENDING = "pending"
APPROVED = "approved"
REJECTED = "rejected"
PROMOTED = "promoted"

# The aircraft classes the multi-class identifier covers (US combat jets in the HF set),
# plus a sentinel for "this isn't an aircraft at all".
AIRCRAFT_TYPES = ["F4", "F14", "F15", "F16", "F18", "F22", "F35", "A10"]
NOT_AIRCRAFT = "not_aircraft"


class Base(DeclarativeBase):
    pass


class CandidateImage(Base):
    __tablename__ = "candidate_images"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    # Which class this candidate is being collected for: "F14" or "Other".
    # Set by whichever agent found it; drives where promote.py copies it.
    target_class: Mapped[str] = mapped_column(String, default="F14", index=True)

    # Provenance -- the whole point of the manual review: where did this come from?
    query: Mapped[str] = mapped_column(String)                      # search query used
    image_url: Mapped[str] = mapped_column(String, unique=True)     # direct image URL
    source_page_url: Mapped[str | None] = mapped_column(String, nullable=True)  # page it appeared on
    source_title: Mapped[str | None] = mapped_column(String, nullable=True)     # caption/title

    # Local staged copy + content identity (dedupe by exact bytes)
    staging_path: Mapped[str] = mapped_column(String)
    sha256: Mapped[str] = mapped_column(String, unique=True)
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)

    # Advisory F-14 score (legacy binary tooling in f14_binary/), 0..1.
    ai_f14_score: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Advisory multi-class prediction from the identifier (set by the agent):
    # ai_type/ai_type_score = the single top guess (used for grouping/ordering);
    # ai_scores = JSON dict {type: probability} across ALL classes, shown in review.
    # Advisory only -- never auto-decides anything.
    ai_type: Mapped[str | None] = mapped_column(String, nullable=True)
    ai_type_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    ai_scores: Mapped[str | None] = mapped_column(String, nullable=True)

    # Human ground truth from review: does the image actually contain an F-14?
    # Approved => True; rejected-but-F14 (watermark/poster/art/etc.) => True;
    # rejected-not-F14 => False; unreviewed => None. Used as the accuracy-test label.
    is_f14: Mapped[bool | None] = mapped_column(Boolean, nullable=True)

    # Multi-class label set during review: which aircraft type it is (one of
    # AIRCRAFT_TYPES), or NOT_AIRCRAFT, or None if unreviewed. Drives where
    # promote.py copies approved images (data/<aircraft_type>/).
    aircraft_type: Mapped[str | None] = mapped_column(String, nullable=True, index=True)

    # Review workflow
    status: Mapped[str] = mapped_column(String, default=PENDING, index=True)
    note: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime, default=dt.datetime.utcnow)
    reviewed_at: Mapped[dt.datetime | None] = mapped_column(DateTime, nullable=True)

    def __repr__(self) -> str:
        return f"<CandidateImage id={self.id} {self.status} {self.width}x{self.height} {self.image_url!r}>"


class TrainingRun(Base):
    """One row per completed run of machine_learning.py, stamped with its finish time."""
    __tablename__ = "training_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    finished_at: Mapped[dt.datetime] = mapped_column(DateTime, default=dt.datetime.now)
    epochs_completed: Mapped[int] = mapped_column(Integer)
    stopped_early: Mapped[bool] = mapped_column(Boolean, default=False)

    # Hyperparameters, so a run's numbers are interpretable later.
    batch_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    img_size: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Run-level summary (best = the epoch EarlyStopping would restore to).
    best_val_loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    best_val_accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)
    final_train_loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    final_train_accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)

    epochs: Mapped[list["TrainingEpoch"]] = relationship(
        back_populates="run", cascade="all, delete-orphan", order_by="TrainingEpoch.epoch"
    )

    @property
    def label(self) -> str:
        return self.finished_at.strftime("%Y-%m-%d %H:%M:%S")

    def __repr__(self) -> str:
        return f"<TrainingRun #{self.id} {self.label} epochs={self.epochs_completed}>"


class TrainingEpoch(Base):
    """One row per epoch within a run -- the full per-epoch metric history."""
    __tablename__ = "training_epochs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("training_runs.id"), index=True)
    epoch: Mapped[int] = mapped_column(Integer)

    loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)
    val_loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    val_accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)

    run: Mapped["TrainingRun"] = relationship(back_populates="epochs")


class ManualTest(Base):
    """One row per image you hand-tested in test_image.py, with the model's guess
    and your ground-truth answer -- so you can measure accuracy on your own images."""
    __tablename__ = "manual_tests"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    image_path: Mapped[str] = mapped_column(String)
    ai_f14_score: Mapped[float] = mapped_column(Float)   # model's P(F-14)
    true_is_f14: Mapped[bool] = mapped_column(Boolean)   # your answer: is it really an F-14?
    tested_at: Mapped[dt.datetime] = mapped_column(DateTime, default=dt.datetime.now)

    @property
    def correct(self) -> bool:
        return (self.ai_f14_score >= 0.5) == self.true_is_f14

    def __repr__(self) -> str:
        return f"<ManualTest #{self.id} score={self.ai_f14_score:.2f} true_f14={self.true_is_f14}>"


_engine = create_engine(f"sqlite:///{DB_PATH}")
SessionLocal = sessionmaker(bind=_engine)


def _acc(logs: dict):
    """Keras names binary accuracy 'accuracy' or 'binary_accuracy' depending on version."""
    return logs.get("accuracy", logs.get("binary_accuracy"))


def _val_acc(logs: dict):
    return logs.get("val_accuracy", logs.get("val_binary_accuracy"))


def save_training_run(epoch_rows, *, batch_size=None, img_size=None, stopped_early=False) -> str:
    """
    Persist a finished run and its per-epoch metrics.

    epoch_rows: list of (epoch_number, logs_dict) captured during fit(), where
    logs_dict is Keras's per-epoch metrics (loss, accuracy, val_loss, ...).
    Returns the run's datetime label.
    """
    init_db()
    if not epoch_rows:
        print("No epochs recorded; nothing saved to the database.")
        return ""

    val_losses = [logs.get("val_loss") for _, logs in epoch_rows if logs.get("val_loss") is not None]
    val_accs = [_val_acc(logs) for _, logs in epoch_rows if _val_acc(logs) is not None]
    _, last = epoch_rows[-1]

    run = TrainingRun(
        finished_at=dt.datetime.now(),
        epochs_completed=len(epoch_rows),
        stopped_early=stopped_early,
        batch_size=batch_size,
        img_size=img_size,
        best_val_loss=min(val_losses) if val_losses else None,
        best_val_accuracy=max(val_accs) if val_accs else None,
        final_train_loss=last.get("loss"),
        final_train_accuracy=_acc(last),
    )
    for epoch_num, logs in epoch_rows:
        run.epochs.append(TrainingEpoch(
            epoch=epoch_num,
            loss=logs.get("loss"),
            accuracy=_acc(logs),
            val_loss=logs.get("val_loss"),
            val_accuracy=_val_acc(logs),
        ))

    with get_session() as session:
        session.add(run)
        session.flush()  # populate run.id / label before the session closes
        run_id, label = run.id, run.label

    print(f"Saved training run #{run_id} ({label}) with {len(epoch_rows)} epochs to the database.")
    return label


def init_db() -> None:
    """Create tables if they don't exist, and add any missing columns. Safe to call repeatedly."""
    Base.metadata.create_all(_engine)
    _ensure_columns()


def _ensure_columns() -> None:
    """Lightweight migration: ALTER TABLE to add columns missing from an older DB."""
    from sqlalchemy import inspect, text

    insp = inspect(_engine)
    if "candidate_images" not in insp.get_table_names():
        return
    existing = {c["name"] for c in insp.get_columns("candidate_images")}
    with _engine.begin() as conn:
        if "ai_f14_score" not in existing:
            conn.execute(text("ALTER TABLE candidate_images ADD COLUMN ai_f14_score FLOAT"))
        if "is_f14" not in existing:
            conn.execute(text("ALTER TABLE candidate_images ADD COLUMN is_f14 BOOLEAN"))
        if "target_class" not in existing:
            conn.execute(text("ALTER TABLE candidate_images ADD COLUMN target_class VARCHAR DEFAULT 'F14'"))
        if "aircraft_type" not in existing:
            conn.execute(text("ALTER TABLE candidate_images ADD COLUMN aircraft_type VARCHAR"))
        if "ai_type" not in existing:
            conn.execute(text("ALTER TABLE candidate_images ADD COLUMN ai_type VARCHAR"))
        if "ai_type_score" not in existing:
            conn.execute(text("ALTER TABLE candidate_images ADD COLUMN ai_type_score FLOAT"))
        if "ai_scores" not in existing:
            conn.execute(text("ALTER TABLE candidate_images ADD COLUMN ai_scores VARCHAR"))


@contextmanager
def get_session():
    """Session context manager that commits on success, rolls back on error."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


if __name__ == "__main__":
    init_db()
    print(f"Initialized database at {DB_PATH}")
