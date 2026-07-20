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

from sqlalchemy import String, Integer, DateTime, Float, Boolean, Text, ForeignKey, create_engine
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
    class_stats: Mapped[list["ClassEpochStat"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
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


class ClassEpochStat(Base):
    """Per-epoch, per-class prediction-vs-actual on BOTH splits. Tiny (8 rows/epoch).

    Feeds class_pred_vs_actual.png (bias/recall/precision) and class_learning.png
    ("can't learn" vs "can't generalize", plus how hard the model is still tuning each class).
    Exactly one of run_id (a single train.py run) or fold (a --kfold fold) is set; fold-keyed
    rows are wiped by reset_kfold() alongside the other k-fold tables.
    """
    __tablename__ = "class_epoch_stats"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int | None] = mapped_column(ForeignKey("training_runs.id"), index=True, nullable=True)
    fold: Mapped[int | None] = mapped_column(Integer, index=True, nullable=True)
    epoch: Mapped[int] = mapped_column(Integer)
    aircraft_class: Mapped[str] = mapped_column(String)

    # how many images ACTUALLY are this class / the model PREDICTED as it / it got RIGHT
    val_actual: Mapped[int] = mapped_column(Integer)
    val_predicted: Mapped[int] = mapped_column(Integer)
    val_correct: Mapped[int] = mapped_column(Integer)
    train_actual: Mapped[int] = mapped_column(Integer)
    train_predicted: Mapped[int] = mapped_column(Integer)
    train_correct: Mapped[int] = mapped_column(Integer)

    # Mean cross-entropy on THIS class's images. The direct "has the optimizer stopped
    # reducing error here?" signal: a class whose TRAIN loss plateaus high while other classes'
    # keep falling has been abandoned -- no proxy needed.
    train_loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    val_loss: Mapped[float | None] = mapped_column(Float, nullable=True)

    # L2 change in THIS class's own output-layer row (its 128 weights + bias) this epoch --
    # the output layer has exactly one row per class, so this is cleanly attributable:
    # "how hard is the model still tuning its detector for this class?"
    weight_delta: Mapped[float | None] = mapped_column(Float, nullable=True)

    # WHERE this class's val images actually went, as JSON {"F18": 14, "F14": 5, ...} -- i.e. one
    # row of the confusion matrix. The counts above say a class was missed; only this says what it
    # was mistaken FOR, and the misses are not symmetric: F-16 was called F-18 fourteen times while
    # F-18 was called F-16 once. Without this the leak is invisible and you end up guessing at
    # causes (background? paint? too little data?) instead of reading the pair off the matrix.
    val_confusion: Mapped[str | None] = mapped_column(Text, nullable=True)

    # The class's own output-layer bias and weight norm, per epoch. The live GUI has always PLOTTED
    # these and then thrown them away, so nothing could be compared across runs -- when the bias
    # curves looked different from previous runs there was no way to check, because no previous run
    # had recorded them. weight_delta above says how FAST the row is moving; these say where it
    # actually IS. Read them with the scale in mind: the whole bias spread is ~0.05 while the median
    # top-2 logit margin is ~5.8, so biases are a direction-of-travel signal, not a mechanism -- a
    # 0.05 bias swing cannot flip a prediction. The weight norm is the load-bearing one.
    output_bias: Mapped[float | None] = mapped_column(Float, nullable=True)
    output_weight_norm: Mapped[float | None] = mapped_column(Float, nullable=True)

    run: Mapped["TrainingRun"] = relationship(back_populates="class_stats")

    def __repr__(self) -> str:
        return f"<ClassEpochStat ep{self.epoch} {self.aircraft_class} val {self.val_correct}/{self.val_actual}>"


class KFoldRun(Base):
    """One row per fold of the MOST RECENT `train.py --kfold` run. Mirrors TrainingRun's
    per-run summary, keyed by the CV fold number -- that fold number is the link to
    KFoldImage. Both k-fold tables are wiped at the start of every --kfold run (see
    reset_kfold), so they always describe only the latest cross-validation and never
    grow without bound."""
    __tablename__ = "kfold_runs"

    fold: Mapped[int] = mapped_column(Integer, primary_key=True)   # 1-indexed CV fold = link key
    folds_total: Mapped[int] = mapped_column(Integer)
    finished_at: Mapped[dt.datetime] = mapped_column(DateTime, default=dt.datetime.now)
    epochs_completed: Mapped[int] = mapped_column(Integer)
    head_epochs: Mapped[int | None] = mapped_column(Integer, nullable=True)
    finetune_epochs: Mapped[int | None] = mapped_column(Integer, nullable=True)
    stopped_early: Mapped[bool] = mapped_column(Boolean, default=False)
    batch_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    img_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    n_train: Mapped[int | None] = mapped_column(Integer, nullable=True)
    n_val: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # this fold's held-out score (model.evaluate on the best-restored weights)
    val_loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    val_accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)
    # same run-level summary fields TrainingRun keeps
    best_val_loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    best_val_accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)
    final_train_loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    final_train_accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)

    images: Mapped[list["KFoldImage"]] = relationship(
        back_populates="run", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<KFoldRun fold={self.fold}/{self.folds_total} val_acc={self.val_accuracy}>"


class KFoldImage(Base):
    """One row per image per fold: the CV fold (FK to KFoldRun.fold), the image filename,
    its aircraft class, and whether the image was in that fold's 'train' or held-out
    'val' split."""
    __tablename__ = "kfold_images"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    fold: Mapped[int] = mapped_column(ForeignKey("kfold_runs.fold"), index=True)  # link key
    filename: Mapped[str] = mapped_column(String)
    aircraft_class: Mapped[str] = mapped_column(String)
    split: Mapped[str] = mapped_column(String)   # "train" | "val"

    run: Mapped["KFoldRun"] = relationship(back_populates="images")

    def __repr__(self) -> str:
        return f"<KFoldImage fold={self.fold} {self.split} {self.filename}>"


_engine = create_engine(f"sqlite:///{DB_PATH}")
SessionLocal = sessionmaker(bind=_engine)


def _acc(logs: dict):
    """Keras names binary accuracy 'accuracy' or 'binary_accuracy' depending on version."""
    return logs.get("accuracy", logs.get("binary_accuracy"))


def _val_acc(logs: dict):
    return logs.get("val_accuracy", logs.get("val_binary_accuracy"))


def _class_stat_rows(rows, *, run_id=None, fold=None):
    """Build ClassEpochStat ORM rows from the callback's list of dicts."""
    return [ClassEpochStat(run_id=run_id, fold=fold, epoch=r["epoch"],
                           aircraft_class=r["aircraft_class"],
                           val_actual=r["val_actual"], val_predicted=r["val_predicted"],
                           val_correct=r["val_correct"], train_actual=r["train_actual"],
                           train_predicted=r["train_predicted"], train_correct=r["train_correct"],
                           train_loss=r.get("train_loss"), val_loss=r.get("val_loss"),
                           weight_delta=r.get("weight_delta"),
                           val_confusion=r.get("val_confusion"),
                           output_bias=r.get("output_bias"),
                           output_weight_norm=r.get("output_weight_norm"))
            for r in rows]


def save_kfold_class_stats(fold: int, rows) -> None:
    """Persist one CV fold's per-epoch/per-class stats (keyed by fold, wiped by reset_kfold)."""
    if not rows:
        return
    init_db()
    with get_session() as session:
        session.query(ClassEpochStat).filter_by(fold=fold).delete()  # idempotent per fold
        session.add_all(_class_stat_rows(rows, fold=fold))
    print(f"  DB: saved {len(rows)} per-class epoch stats for fold {fold}")


def save_training_run(epoch_rows, *, batch_size=None, img_size=None, stopped_early=False,
                      class_stats=None) -> str:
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
    # per-class prediction-vs-actual history (run_id is set by the relationship on flush)
    run.class_stats.extend(_class_stat_rows(class_stats or []))

    with get_session() as session:
        session.add(run)
        session.flush()  # populate run.id / label before the session closes
        run_id, label = run.id, run.label

    print(f"Saved training run #{run_id} ({label}) with {len(epoch_rows)} epochs to the database.")
    return label


def reset_kfold() -> None:
    """Wipe both k-fold tables. Called at the START of every --kfold run so the stored
    cross-validation always reflects only the most recent run (keeps the DB bounded)."""
    init_db()
    with get_session() as session:
        session.query(ClassEpochStat).filter(ClassEpochStat.fold.isnot(None)).delete()
        session.query(KFoldImage).delete()
        session.query(KFoldRun).delete()


def save_kfold_fold(fold_data: dict) -> None:
    """Persist one completed CV fold: its run-level summary (one KFoldRun row) plus one
    KFoldImage row per image tagged 'train'/'val'. Idempotent per fold (re-saving a fold
    replaces it). `fold_data` keys: fold, folds_total, epochs_completed, head_epochs,
    finetune_epochs, stopped_early, batch_size, img_size, n_train, n_val, val_loss,
    val_accuracy, best_val_loss, best_val_accuracy, final_train_loss, final_train_accuracy,
    train_files [(filename, class), ...], val_files [(filename, class), ...]."""
    init_db()
    run = KFoldRun(
        fold=fold_data["fold"], folds_total=fold_data["folds_total"],
        epochs_completed=fold_data["epochs_completed"],
        head_epochs=fold_data.get("head_epochs"), finetune_epochs=fold_data.get("finetune_epochs"),
        stopped_early=fold_data.get("stopped_early", False),
        batch_size=fold_data.get("batch_size"), img_size=fold_data.get("img_size"),
        n_train=fold_data.get("n_train"), n_val=fold_data.get("n_val"),
        val_loss=fold_data.get("val_loss"), val_accuracy=fold_data.get("val_accuracy"),
        best_val_loss=fold_data.get("best_val_loss"), best_val_accuracy=fold_data.get("best_val_accuracy"),
        final_train_loss=fold_data.get("final_train_loss"),
        final_train_accuracy=fold_data.get("final_train_accuracy"),
    )
    for fn, cls in fold_data.get("train_files", []):
        run.images.append(KFoldImage(fold=run.fold, filename=fn, aircraft_class=cls, split="train"))
    for fn, cls in fold_data.get("val_files", []):
        run.images.append(KFoldImage(fold=run.fold, filename=fn, aircraft_class=cls, split="val"))
    with get_session() as session:
        session.query(KFoldImage).filter_by(fold=run.fold).delete()  # replace if fold re-saved
        session.query(KFoldRun).filter_by(fold=run.fold).delete()
        session.add(run)
    print(f"  DB: saved fold {fold_data['fold']}/{fold_data['folds_total']} to kfold tables "
          f"({fold_data.get('n_train')} train / {fold_data.get('n_val')} val images)")


def init_db() -> None:
    """Create tables if they don't exist, and add any missing columns. Safe to call repeatedly."""
    Base.metadata.create_all(_engine)
    _ensure_columns()


def _ensure_columns() -> None:
    """Lightweight migration: ALTER TABLE to add columns missing from an older DB."""
    from sqlalchemy import inspect, text

    insp = inspect(_engine)
    tables = insp.get_table_names()

    # class_epoch_stats gained per-class train_loss/val_loss after it was first created;
    # create_all() only adds missing TABLES, never missing COLUMNS, so patch them in here.
    if "class_epoch_stats" in tables:
        cols = {c["name"] for c in insp.get_columns("class_epoch_stats")}
        with _engine.begin() as conn:
            if "train_loss" not in cols:
                conn.execute(text("ALTER TABLE class_epoch_stats ADD COLUMN train_loss FLOAT"))
            if "val_loss" not in cols:
                conn.execute(text("ALTER TABLE class_epoch_stats ADD COLUMN val_loss FLOAT"))
            if "val_confusion" not in cols:
                conn.execute(text("ALTER TABLE class_epoch_stats ADD COLUMN val_confusion TEXT"))
            if "output_bias" not in cols:
                conn.execute(text("ALTER TABLE class_epoch_stats ADD COLUMN output_bias FLOAT"))
            if "output_weight_norm" not in cols:
                conn.execute(text("ALTER TABLE class_epoch_stats ADD COLUMN output_weight_norm FLOAT"))

    if "candidate_images" not in tables:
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
