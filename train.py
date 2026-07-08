"""
train.py -- train the "which US fighter is this?" classifier.

A softmax model over the 8 aircraft classes in data/ (built by
prepare_dataset.py). Reuses the exact preprocessing, augmentation, GPU, and
class-balancing from the binary machine_learning.py -- only the head and loss
change (Dense(N, softmax) + sparse categorical cross-entropy).

Saves the model to aircraft_classifier.keras and the class names to
aircraft_classes.json (so identify.py knows the labels).

    python train.py            # full training
    python train.py --quick    # 3 epochs, smoke test
    python train.py --no-balance
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import argparse
import csv
import json
import random
from pathlib import Path

import keras
import numpy as np
from keras import layers
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision import datasets

# Shared preprocessing / augmentation / balancing / logging.
from common import IMG_SIZE, BATCH_SIZE, SEED, augmentation_layers, transform, balanced_indices
from db import save_training_run
from visualize import LivePlotCallback, plot_kfold

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
MODEL_PATH = HERE / "aircraft_classifier.keras"
CLASSES_PATH = HERE / "aircraft_classes.json"

# DataLoader parallelism for the (augmented, shuffled) TRAIN loaders: 5 workers -- about one
# per P-core, leaving cores for the main/transfer thread + GPU feeding -- so CPU image prep
# (letterbox + augment) doesn't starve the GPU. persistent_workers avoids respawning the
# torch/keras import every epoch (Windows spawn); pin_memory speeds the CPU->GPU copy.
LOADER_KWARGS = dict(num_workers=5, persistent_workers=True, pin_memory=True)


def int_target(label: int) -> np.int64:
    return np.int64(label)  # sparse categorical wants integer labels


def load_datasets(batch_size: int = BATCH_SIZE, balance: bool = True):
    train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=transform, target_transform=int_target)
    val_ds = datasets.ImageFolder(DATA_DIR / "val", transform=transform, target_transform=int_target)
    print("Classes:", train_ds.classes)

    if balance:
        print("Balancing classes for training:")
        train_ds = Subset(train_ds, balanced_indices(train_ds))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **LOADER_KWARGS)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=True)
    return train_loader, val_loader


# Swappable ImageNet backbones. Each entry is (constructor, needs_rescale):
# needs_rescale=True  -> feed pixels scaled to [-1, 1] (MobileNetV2).
# needs_rescale=False -> the model normalizes 0-255 pixels internally (EfficientNetV2, ConvNeXt),
# so we feed raw pixels. Either way the preprocessing lives INSIDE the saved model, so
# evaluate.py / identify.py stay identical regardless of which backbone was trained.
BACKBONES = {
    "mobilenetv2": (keras.applications.MobileNetV2, True),
    "efficientnetv2b0": (keras.applications.EfficientNetV2B0, False),
    "convnext_tiny": (keras.applications.ConvNeXtTiny, False),
}
# Best default for this dataset size (~79 images/class): stronger features than
# MobileNetV2, still light enough not to overfit a small set.
DEFAULT_BACKBONE = "efficientnetv2b0"


def get_model(num_classes: int, backbone: str = DEFAULT_BACKBONE, augment: bool = True):
    if backbone not in BACKBONES:
        raise ValueError(f"unknown backbone {backbone!r}; choose from {sorted(BACKBONES)}")
    constructor, needs_rescale = BACKBONES[backbone]

    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = inputs
    if augment:
        for layer in augmentation_layers():
            x = layer(x)
    if needs_rescale:
        x = layers.Rescaling(scale=1 / 127.5, offset=-1)(x)

    base = constructor(
        include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3), pooling="avg"
    )
    base.trainable = False
    x = base(x, training=False)

    x = layers.Dropout(0.4)(x)  # stronger regularization: small dataset overfits easily
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)  # one probability per aircraft

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",  # integer labels, single class per image
        metrics=["accuracy"],
    )
    return model


# Fine-tuning: after the head has learned on frozen features, unfreeze the top of the
# backbone and keep training at a much lower LR so the features specialize to aircraft.
BACKBONE_UNFREEZE = 30   # how many of the backbone's top layers become trainable
FINETUNE_LR = 1e-5       # low LR so pretrained weights nudge, not lurch


def _find_backbone(model):
    """The functional ImageNet submodel embedded in our model (MobileNetV2/EfficientNet/...)."""
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            return layer
    raise ValueError("no backbone submodel found in the model")


def enable_finetuning(model, unfreeze: int = BACKBONE_UNFREEZE, lr: float = FINETUNE_LR) -> int:
    """Unfreeze the top `unfreeze` backbone layers and recompile at a low LR for phase 2.

    BatchNorm layers stay frozen (in inference mode) -- updating their running stats on a
    small dataset/batch would wreck the pretrained features. Returns the new trainable
    parameter count.
    """
    base = _find_backbone(model)
    base.trainable = True
    for layer in base.layers[:-unfreeze]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return sum(int(np.prod(w.shape)) for w in model.trainable_weights)


def _write_history_csv(hist: dict, path: Path) -> None:
    """Write a merged (head + fine-tune) history to the CSVLogger-style log file."""
    keys = [k for k in ("accuracy", "loss", "val_accuracy", "val_loss") if k in hist]
    n = len(hist.get("loss", []))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch"] + keys)
        for i in range(n):
            w.writerow([i] + [hist[k][i] for k in keys])


def _balanced_pool(targets):
    """Return indices using an equal number of images from each class (undersample majority)."""
    random.seed(SEED)
    per_class: dict[int, list[int]] = {}
    for idx, label in enumerate(targets):
        per_class.setdefault(int(label), []).append(idx)
    smallest = min(len(v) for v in per_class.values())
    pool = []
    for label in sorted(per_class):
        idxs = per_class[label][:]
        random.shuffle(idxs)
        pool.extend(idxs[:smallest])
    return np.array(pool), smallest


def _param_snapshot(model) -> list[tuple[str, np.ndarray]]:
    """Copy the classifier head's weights/biases (the two Dense layers) to numpy.

    Snapshots the head specifically -- captured identically before and after a run even
    though fine-tuning changes *which* weights are trainable -- so the head's movement is
    comparable across the head+fine-tune phases. (Backbone has no Dense; include_top=False.)
    """
    snaps = []
    for layer in model.layers:
        if isinstance(layer, layers.Dense):
            for w in layer.weights:
                snaps.append((getattr(w, "path", w.name), keras.ops.convert_to_numpy(w)))
    return snaps


def _weight_bias_report(pre, post) -> dict[str, float]:
    """Summarize the head's parameters before vs after a run.

    Splits kernels (>=2-D, "weights") from bias vectors (1-D, "biases"); reports the
    mean magnitude |value| pre/post and the mean absolute change |post-pre| for each.
    """
    w_pre, w_post, w_d, b_pre, b_post, b_d = [], [], [], [], [], []
    for (_, a), (_, p) in zip(pre, post):
        if a.ndim == 1:  # bias vector
            b_pre.append(a.ravel()); b_post.append(p.ravel()); b_d.append(np.abs(p - a).ravel())
        else:            # weight kernel
            w_pre.append(a.ravel()); w_post.append(p.ravel()); w_d.append(np.abs(p - a).ravel())

    cat = lambda arrs: np.concatenate(arrs) if arrs else np.array([0.0])
    return {
        "w_pre": float(np.abs(cat(w_pre)).mean()), "w_post": float(np.abs(cat(w_post)).mean()),
        "w_delta": float(cat(w_d).mean()),
        "b_pre": float(np.abs(cat(b_pre)).mean()), "b_post": float(np.abs(cat(b_post)).mean()),
        "b_delta": float(cat(b_d).mean()),
    }


def choose_folds(n_images: int) -> int:
    """Pick 3 or 4 folds -- whichever splits the image count more evenly.

    4 folds -> ~25% held out per fold; 3 folds -> ~33%. We compare how far the count
    is from a clean division by each (distance to the nearest multiple) and pick the
    tighter fit; a tie prefers 4 (more training data per fold).
    """
    def distance(f: int) -> int:
        r = n_images % f
        return min(r, f - r)  # steps to the nearest evenly-divisible count

    return min((4, 3), key=distance)


def cross_validate(folds: int | None = None, quick: bool = False, backbone: str = DEFAULT_BACKBONE,
                   show: bool = True):
    """Stratified k-fold CV on the whole dataset (train+val pooled), classes balanced equally.

    folds=4 -> ~25% of images validated per fold; folds=3 -> ~33%. When folds is None it is
    chosen automatically from the balanced image count (whichever divides more evenly). Each
    fold trains a fresh model through BOTH phases (head, then fine-tune the top backbone
    layers) -- matching the shipped model -- and validates on its held-out slice, giving a
    mean +/- std accuracy. Fine-tuning every fold is slower but, with <100 images/class, the
    honest estimate is worth it.
    """
    train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=transform, target_transform=int_target)
    val_ds = datasets.ImageFolder(DATA_DIR / "val", transform=transform, target_transform=int_target)
    classes = train_ds.classes
    full = ConcatDataset([train_ds, val_ds])
    targets = np.array(train_ds.targets + val_ds.targets)

    pool, per_class_n = _balanced_pool(targets)
    pool_labels = targets[pool]
    if folds is None:
        folds = choose_folds(len(pool))
        print(f"Auto-selected {folds} folds for {len(pool)} balanced images "
              f"(divides more evenly by {folds} than by {3 if folds == 4 else 4}).")
    print(f"{folds}-fold CV on {backbone} -- classes balanced to {per_class_n} each "
          f"({len(pool)} images, ~{100 // folds}% held out per fold):\n")

    head_epochs = 2 if quick else 40
    ft_epochs = 2 if quick else 100  # match the shipped model's cap so CV reflects the real run
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    accuracies, losses, epochs_each, reports = [], [], [], []
    # Live per-fold curves so you can watch CV progress. save_path=None so cross-validation
    # doesn't clobber the shipped model's multiclass_curves.png.
    live = LivePlotCallback(save_path=None) if (show and LivePlotCallback) else None
    for fold, (tr_i, va_i) in enumerate(skf.split(np.zeros(len(pool)), pool_labels), start=1):
        train_idx = pool[tr_i].tolist()
        val_idx = pool[va_i].tolist()
        train_loader = DataLoader(Subset(full, train_idx), batch_size=BATCH_SIZE, shuffle=True, **LOADER_KWARGS)
        val_loader = DataLoader(Subset(full, val_idx), batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)

        model = get_model(num_classes=len(classes), backbone=backbone)  # fresh weights each fold
        pre = _param_snapshot(model)  # head at init, before this run

        # Phase 1: train the head on frozen features.
        if live:
            live.new_fold(fold, folds)
        es1 = keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
        h1 = model.fit(train_loader, validation_data=val_loader,
                       epochs=head_epochs, callbacks=[es1] + ([live] if live else []), verbose=1)
        # Phase 2: fine-tune the top backbone layers -- exactly what the real model does,
        # so this CV estimate reflects the shipped model, not a head-only proxy.
        enable_finetuning(model)
        if live:
            live.mark_phase()
        start = len(h1.history["loss"])
        es2 = keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
        h2 = model.fit(train_loader, validation_data=val_loader,
                       initial_epoch=start, epochs=start + ft_epochs,
                       callbacks=[es2] + ([live] if live else []), verbose=1)
        post = _param_snapshot(model)  # head after fine-tune (best epoch restored)

        head_e, ft_e = len(h1.history["loss"]), len(h2.history["loss"])
        epochs_run = head_e + ft_e
        seen = len(train_idx) * epochs_run  # augmented views the model actually trained on
        rep = _weight_bias_report(pre, post)
        loss, acc = model.evaluate(val_loader, verbose=0)

        print(f"  Fold {fold}/{folds}: val_acc={acc:.3f}  val_loss={loss:.3f}  "
              f"(train {len(train_idx)} unique / val {len(val_idx)})")
        print(f"      epochs: {head_e} head + {ft_e} fine-tune = {epochs_run}   "
              f"augmented views seen: {seen:,}")
        print(f"      head weights |w|: {rep['w_pre']:.4f} -> {rep['w_post']:.4f}   avg |change|: {rep['w_delta']:.4f}")
        print(f"      head biases  |b|: {rep['b_pre']:.4f} -> {rep['b_post']:.4f}   avg |change|: {rep['b_delta']:.4f}")
        accuracies.append(acc)
        losses.append(loss)
        epochs_each.append(epochs_run)
        reports.append(rep)

    accuracies, losses = np.array(accuracies), np.array(losses)
    mean_epochs = float(np.mean(epochs_each))
    w_delta = float(np.mean([r["w_delta"] for r in reports]))
    b_delta = float(np.mean([r["b_delta"] for r in reports]))
    print(f"\nCV over {folds} folds: acc {accuracies.mean():.3f} +/- {accuracies.std():.3f}  |  "
          f"loss {losses.mean():.3f} +/- {losses.std():.3f}")
    print(f"Averaged per run: {mean_epochs:.1f} epochs   "
          f"avg |change| weights {w_delta:.4f} / biases {b_delta:.4f}")
    plot_kfold(accuracies, save_path=str(HERE / "kfold_results.png"))
    return accuracies, losses


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the multi-class aircraft identifier.")
    parser.add_argument("--quick", action="store_true", help="smoke test: 2 head + 2 fine-tune epochs")
    parser.add_argument("--no-balance", action="store_true", help="use all images, don't equalize classes")
    parser.add_argument("--no-show", action="store_true",
                        help="don't open the live training-curves window (still saves the PNG)")
    parser.add_argument("--kfold", action="store_true",
                        help="run stratified k-fold cross-validation instead of a single-split train")
    parser.add_argument("--folds", type=int, default=None, choices=(3, 4),
                        help="force folds for --kfold: 4 = 25%% held out, 3 = 33%% "
                             "(default: auto-pick whichever divides the image count more evenly)")
    parser.add_argument("--backbone", default=DEFAULT_BACKBONE, choices=sorted(BACKBONES),
                        help=f"ImageNet feature extractor (default {DEFAULT_BACKBONE})")
    args = parser.parse_args(argv)

    if not (DATA_DIR / "train").exists():
        print("No data/ found. Build it first:  python prepare_dataset.py")
        return

    if args.kfold:
        cross_validate(folds=args.folds, quick=args.quick, backbone=args.backbone,
                       show=not args.no_show)
        return

    train_loader, val_loader = load_datasets(balance=not args.no_balance)
    # Class names in index order, saved so the identifier can label predictions.
    classes = datasets.ImageFolder(DATA_DIR / "train").classes
    CLASSES_PATH.write_text(json.dumps(classes), encoding="utf-8")

    print(f"Backbone: {args.backbone}  (phase 1: head on frozen features, "
          f"phase 2: fine-tune top {BACKBONE_UNFREEZE} backbone layers)")
    model = get_model(num_classes=len(classes), backbone=args.backbone)

    # One live-plot instance spans both phases so the curve is continuous (with a
    # "fine-tune" boundary line). EarlyStopping is fresh per phase.
    live = None if args.no_show else LivePlotCallback(save_path=str(HERE / "multiclass_curves.png"))
    head_epochs = 2 if args.quick else 40
    ft_epochs = 2 if args.quick else 100  # raised from 40: let EarlyStopping stop it, not the cap

    def phase_callbacks():
        cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)]
        if live:
            cb.insert(0, live)
        return cb

    print("\nPhase 1/2 -- training the classifier head (backbone frozen):")
    h1 = model.fit(train_loader, validation_data=val_loader,
                   epochs=head_epochs, callbacks=phase_callbacks())

    n_trainable = enable_finetuning(model)
    if live:
        live.mark_phase()  # draw the head -> fine-tune boundary on the live curve
    print(f"\nPhase 2/2 -- fine-tuning the top {BACKBONE_UNFREEZE} backbone layers "
          f"({n_trainable:,} trainable params) at LR {FINETUNE_LR:g}:")
    start = len(h1.history["loss"])  # continue epoch numbering for a seamless curve/log
    h2 = model.fit(train_loader, validation_data=val_loader,
                   initial_epoch=start, epochs=start + ft_epochs, callbacks=phase_callbacks())

    # Merge both phases -> one CSV + one DB run + one saved model.
    combined = {k: list(h1.history.get(k, [])) + list(h2.history.get(k, []))
                for k in set(h1.history) | set(h2.history)}
    _write_history_csv(combined, HERE / "multiclass_training_log.csv")
    epoch_rows = [(i + 1, {k: combined[k][i] for k in combined if i < len(combined[k])})
                  for i in range(len(combined["loss"]))]
    save_training_run(epoch_rows, batch_size=BATCH_SIZE, img_size=IMG_SIZE,
                      stopped_early=len(epoch_rows) < head_epochs + ft_epochs)

    model.save(MODEL_PATH)
    print(f"\nSaved model to {MODEL_PATH.name} and classes to {CLASSES_PATH.name}  "
          f"({len(h1.history['loss'])} head + {len(h2.history['loss'])} fine-tune epochs)")
    print("Identify a jet with:  python identify.py path/to/jet.jpg")


if __name__ == "__main__":
    main()
