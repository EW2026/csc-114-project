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

# Detect this machine's hardware ONCE (hardware.ensure() runs hardware.py in a subprocess on
# first run to write hardware_config.json; afterwards it's a cheap JSON read). Do this and
# apply the device policy BEFORE importing keras/torch: hiding an unsuitable GPU with
# CUDA_VISIBLE_DEVICES only works before torch initializes CUDA. Every other module just
# reads the cached JSON -- they never import torch/psutil to re-detect.
import hardware

HW = hardware.ensure()
if not HW["use_gpu"]:
    # No CUDA GPU, or it doesn't meet the minimum specs (VRAM / compute capability) ->
    # hide it so keras-torch trains on the CPU instead of a slow/fragile GPU. "-1" (not "")
    # is the value CUDA reliably reads as "no visible devices" -- an empty string is treated
    # as unset on some torch/CUDA builds and the GPU stays visible.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# NB: the summary is printed from main(), NOT here -- module-level code re-runs in every
# spawned DataLoader worker on Windows, which would print it once per worker.

import argparse
import csv
import json
import time
from pathlib import Path

import keras
import numpy as np
import torch
from keras import layers
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from torchvision import datasets

# Shared preprocessing / augmentation / balancing / logging.
from common import IMG_SIZE, SEED, augmentation_layers, transform, class_weights
from db import save_training_run, reset_kfold, save_kfold_fold, save_kfold_class_stats
from visualize import (LivePlotCallback, plot_kfold, plot_class_pred_vs_actual,
                       plot_class_learning)

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
MODEL_PATH = HERE / "aircraft_classifier.keras"
CLASSES_PATH = HERE / "aircraft_classes.json"

# Batch size + DataLoader parallelism come from hardware detection now, not hardcoded numbers.
BATCH_SIZE = HW["batch_size"]


def int_target(label: int) -> np.int64:
    return np.int64(label)  # sparse categorical wants integer labels


# --------------------------------------------------------------------------- #
# In-RAM image cache: run the letterbox ONCE, then feed the GPU from RAM.
# --------------------------------------------------------------------------- #
class _CachedImages(Dataset):
    """Preprocessed images held in RAM as uint8, yielded as float32 0-255 to match `transform`.

    uint8 keeps the cache ~1/4 the size of float32 and halves the CPU->GPU copy; the per-item
    .float() is trivial. Because each item is byte-for-byte what `transform` produced, the model,
    evaluate.py and identify.py are all unchanged -- only *when* the resize happens moves.
    """

    def __init__(self, images_u8: torch.Tensor, targets: torch.Tensor):
        self.images = images_u8          # (N, IMG_SIZE, IMG_SIZE, 3) uint8
        self.targets = targets           # (N,) int64

    def __len__(self):
        return self.images.shape[0]

    def __getitem__(self, i):
        return self.images[i].float(), self.targets[i]


def build_cache(base_ds, desc: str = "dataset") -> _CachedImages:
    """Run the letterbox transform over `base_ds` ONCE (in parallel) into an in-RAM uint8 cache.

    This is the fix for the input-bound pipeline: the expensive Lanczos letterbox runs a single
    time here instead of being redone every epoch, so the GPU stops waiting on CPU image prep.
    Built with the pinned worker pool for speed; training then reads from RAM (num_workers=0).
    """
    n = len(base_ds)
    images = torch.empty((n, IMG_SIZE, IMG_SIZE, 3), dtype=torch.uint8)
    targets = torch.empty(n, dtype=torch.int64)
    # num_workers=0: this is a ONE-SHOT pass, and on Windows spawn each worker would re-import
    # train.py (importing keras/torch) -- that startup tax dwarfs the few seconds of resizing.
    loader = DataLoader(base_ds, batch_size=64, shuffle=False, num_workers=0)
    t0, pos = time.perf_counter(), 0
    for xb, yb in loader:
        b = xb.shape[0]
        images[pos:pos + b] = xb.to(torch.uint8)   # 0-255 floats -> uint8, lossless
        targets[pos:pos + b] = yb
        pos += b
    mb = images.element_size() * images.nelement() / 1e6
    print(f"  cached {n} {desc} images in {time.perf_counter() - t0:.1f}s ({mb:.0f} MB in RAM)")
    return _CachedImages(images, targets)


class _Weighted(Dataset):
    """Wrap a (image, label) dataset to also yield a per-sample loss weight = weight_vec[label].

    keras-torch doesn't accept `class_weight` with a DataLoader, so dynamic class balancing is
    delivered as `sample_weight`: the loader yields 3-tuples (x, y, w) and keras scales each
    sample's loss by w. Only the TRAIN loader is wrapped -- validation stays unweighted.
    """

    def __init__(self, base, weight_vec: np.ndarray):
        self.base = base
        self.weight_vec = weight_vec.astype("float32")

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        return x, y, torch.tensor(self.weight_vec[int(y)])


def _cached_loader(cached_ds, indices=None, shuffle=True, class_weight=None) -> DataLoader:
    """DataLoader over the in-RAM cache. num_workers=0 on purpose: the images are already resized
    in RAM, so worker subprocesses would only add IPC and copy the whole cache into each worker
    (Windows spawn) for no gain. pin_memory still overlaps the host->device copy. When
    class_weight is given, samples carry that class's loss weight (dynamic balancing)."""
    ds = cached_ds if indices is None else Subset(cached_ds, indices)
    if class_weight is not None:
        vec = np.array([class_weight[i] for i in range(len(class_weight))])
        ds = _Weighted(ds, vec)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle,
                      num_workers=0, pin_memory=HW["pin_memory"])


def _report_class_weights(classes, targets, weights) -> None:
    counts = np.bincount([int(t) for t in targets], minlength=len(classes))
    print("Dynamic class weights (all images kept; loss reweighted by inverse frequency):")
    for i, name in enumerate(classes):
        print(f"  {name:<6} {counts[i]:>4} imgs   weight {weights[i]:.3f}")


def load_datasets(balance: bool = True):
    """Cache train+val to RAM once, return (train_loader, val_loader).

    balance=True -> keep every image and reweight the loss by inverse class frequency (dynamic
    balancing, carried as per-sample weights on the train loader). balance=False -> no weighting.
    Either way NO images are dropped. Validation is always unweighted.
    """
    train_base = datasets.ImageFolder(DATA_DIR / "train", transform=transform, target_transform=int_target)
    val_base = datasets.ImageFolder(DATA_DIR / "val", transform=transform, target_transform=int_target)
    classes = train_base.classes
    print("Classes:", classes)

    print("Caching images to RAM (one-time letterbox; no per-epoch resize afterwards):")
    train_cache = build_cache(train_base, "train")
    val_cache = build_cache(val_base, "val")

    weights = None
    if balance:
        weights = class_weights(train_base.targets, len(classes))
        _report_class_weights(classes, train_base.targets, weights)
    train_loader = _cached_loader(train_cache, shuffle=True, class_weight=weights)
    val_loader = _cached_loader(val_cache, shuffle=False)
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

    # 0.4/0.5 assumed "small dataset overfits easily". It doesn't: best TRAIN accuracy is ~66%
    # on 1124 images (a 6M-param net should be able to memorize those) with only a ~5pt train/val
    # gap -- that is underfitting, so the heavy dropout was throttling capacity we actually need.
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)  # one probability per aircraft

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",  # integer labels, single class per image
        metrics=["accuracy"],
    )
    return model


# Fine-tuning: after the head has learned on frozen features, unfreeze the top of the
# backbone and keep training at a lower LR so the features specialize to aircraft.
# 30 -> 60 -> 120 layers, and LR 1e-5 -> 1e-4. The underfitting suspected above is now measured:
# best TRAIN accuracy is only ~66% on 1124 images, i.e. the model cannot fit even what it is
# shown, with a mere ~5pt train/val gap. And at 1e-5 the backbone moved ~1e-5/step -- a ratio of
# ~1e-4 against its weight scale, roughly 10x below the healthy ~1e-3 -- so the features were
# effectively frozen even where they were nominally "unfrozen". More depth + 10x LR is the fix.
BACKBONE_UNFREEZE = 120  # how many of the backbone's top layers become trainable
FINETUNE_LR = 1e-4       # 10x: at 1e-5 the "unfrozen" layers barely budged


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


class PerClassStats(keras.callbacks.Callback):
    """Per-epoch, per-class prediction-vs-actual on BOTH splits, plus per-class learning pressure.

    After each epoch it runs the model over train and val in INFERENCE mode (no dropout, no
    augmentation -- so train numbers are a true fit measure, not the noisy running average Keras
    prints) and records, for every class: how many images ACTUALLY are that class, how many the
    model PREDICTED as it, and how many it got RIGHT.

    It also records the L2 change in that class's own output-layer row (its 128 weights + 1 bias).
    The output layer has exactly one row per class, so that movement is cleanly attributable:
    "how hard is the model still tuning its detector for this class?" A class whose recall is low
    while its delta has decayed to ~0 has been given up on (settled into a wrong answer); one whose
    delta stays high is still being fought over (a separability problem).

    Pure reporting -- no gradients, no RNG draws -- so it cannot perturb training. Costs one extra
    forward pass over each split per epoch.
    """

    def __init__(self, train_loader, val_loader, classes):
        super().__init__()
        self.train_loader, self.val_loader, self.classes = train_loader, val_loader, classes
        self.rows: list[dict] = []
        self._prev = None  # previous epoch's output-layer [kernel; bias], column per class

    def _counts(self, loader):
        """One inference pass -> per-class actual/predicted/correct counts AND mean cross-entropy.
        The loss comes free from the same softmax outputs we already need for the argmax."""
        n = len(self.classes)
        actual, pred, corr = (np.zeros(n, dtype=int) for _ in range(3))
        loss_sum = np.zeros(n, dtype=float)
        for batch in loader:
            x, y = batch[0], batch[1]  # train loader yields (x, y, sample_weight); val (x, y)
            p = np.asarray(self.model.predict_on_batch(x), dtype=np.float64)  # softmax probs
            yh = np.argmax(p, axis=1)
            yt = keras.ops.convert_to_numpy(y).astype(int).ravel()
            ce = -np.log(np.clip(p[np.arange(len(yt)), yt], 1e-12, 1.0))  # CE of the TRUE class
            for c in range(n):
                m = (yt == c)
                actual[c] += int(m.sum())
                pred[c] += int((yh == c).sum())
                corr[c] += int((m & (yh == c)).sum())
                loss_sum[c] += float(ce[m].sum())
        mean_loss = np.divide(loss_sum, actual, out=np.zeros(n), where=actual > 0)
        return actual, pred, corr, mean_loss

    def on_epoch_end(self, epoch, logs=None):
        va, vp, vc, vl = self._counts(self.val_loader)
        ta, tp, tc, tl = self._counts(self.train_loader)

        out = [l for l in self.model.layers if isinstance(l, layers.Dense)][-1]  # softmax layer
        kernel = keras.ops.convert_to_numpy(out.kernel)          # (128, n_classes)
        bias = keras.ops.convert_to_numpy(out.bias)              # (n_classes,)
        cur = np.vstack([kernel, bias[None, :]])                 # column c == class c's row
        deltas = (np.linalg.norm(cur - self._prev, axis=0) if self._prev is not None
                  else np.zeros(len(self.classes)))
        self._prev = cur

        for c, name in enumerate(self.classes):
            self.rows.append(dict(
                epoch=epoch + 1, aircraft_class=name,
                val_actual=int(va[c]), val_predicted=int(vp[c]), val_correct=int(vc[c]),
                train_actual=int(ta[c]), train_predicted=int(tp[c]), train_correct=int(tc[c]),
                train_loss=float(tl[c]), val_loss=float(vl[c]),
                weight_delta=float(deltas[c]),
            ))


def _write_history_csv(hist: dict, path: Path) -> None:
    """Write a merged (head + fine-tune) history to the CSVLogger-style log file."""
    keys = [k for k in ("accuracy", "loss", "val_accuracy", "val_loss") if k in hist]
    n = len(hist.get("loss", []))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch"] + keys)
        for i in range(n):
            w.writerow([i] + [hist[k][i] for k in keys])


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
                   show: bool = True, balance: bool = True):
    """Stratified k-fold CV on the whole dataset (train+val pooled), ALL images kept.

    folds=4 -> ~25% of images validated per fold; folds=3 -> ~33%. When folds is None it is
    chosen automatically from the image count (whichever divides more evenly). Each fold trains
    a fresh model through BOTH phases (head, then fine-tune the top backbone layers) -- matching
    the shipped model -- and validates on its held-out slice, giving a mean +/- std accuracy.
    balance=True reweights the loss by inverse class frequency (dynamic balancing, no images
    dropped); the class weights are recomputed per fold from that fold's training split.
    """
    train_base = datasets.ImageFolder(DATA_DIR / "train", transform=transform, target_transform=int_target)
    val_base = datasets.ImageFolder(DATA_DIR / "val", transform=transform, target_transform=int_target)
    classes = train_base.classes
    # (filename, class) per pooled index, in ConcatDataset order (train samples then val) so it
    # lines up with the fold indices below -- used to record each fold's train/val membership.
    pooled_names = [(os.path.basename(p), classes[c]) for p, c in (train_base.samples + val_base.samples)]
    targets = np.array([int(t) for t in (train_base.targets + val_base.targets)])

    # Cache the pooled dataset to RAM ONCE and reuse it across every fold (previously each fold
    # re-read and re-resized all images). Folds just index into the cached tensor.
    print("Caching the pooled dataset to RAM once (reused across all folds):")
    cache = build_cache(ConcatDataset([train_base, val_base]), "pooled")

    if folds is None:
        folds = choose_folds(len(targets))
        print(f"Auto-selected {folds} folds for {len(targets)} images "
              f"(divides more evenly by {folds} than by {3 if folds == 4 else 4}).")
    print(f"{folds}-fold CV on {backbone} -- ALL {len(targets)} images, ~{100 // folds}% held "
          f"out per fold{', loss reweighted by class frequency' if balance else ''}:\n")

    head_epochs = 2 if quick else 40
    ft_epochs = 2 if quick else 100  # match the shipped model's cap so CV reflects the real run
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    accuracies, losses, epochs_each, reports = [], [], [], []
    reset_kfold()  # wipe any previous CV record; this run is re-persisted fold-by-fold below
    # Live per-fold curves so you can watch CV progress. save_path=None so cross-validation
    # doesn't clobber the shipped model's multiclass_curves.png.
    live = (LivePlotCallback(save_path=None, affinity=HW["plot_affinity"], class_names=classes)
            if (show and LivePlotCallback) else None)
    for fold, (tr_i, va_i) in enumerate(skf.split(np.zeros(len(targets)), targets), start=1):
        cw = class_weights(targets[tr_i], len(classes)) if balance else None
        train_loader = _cached_loader(cache, tr_i.tolist(), shuffle=True, class_weight=cw)
        val_loader = _cached_loader(cache, va_i.tolist(), shuffle=False)

        model = get_model(num_classes=len(classes), backbone=backbone)  # fresh weights each fold
        pre = _param_snapshot(model)  # head at init, before this run

        # Phase 1: train the head on frozen features.
        if live:
            live.new_fold(fold, folds)
        perclass = PerClassStats(train_loader, val_loader, classes)  # this fold's per-class history
        es1 = keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
        h1 = model.fit(train_loader, validation_data=val_loader, epochs=head_epochs,
                       callbacks=[es1, perclass] + ([live] if live else []), verbose=1)
        # Phase 2: fine-tune the top backbone layers -- exactly what the real model does,
        # so this CV estimate reflects the shipped model, not a head-only proxy.
        enable_finetuning(model)
        if live:
            live.mark_phase()
        start = len(h1.history["loss"])
        es2 = keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
        h2 = model.fit(train_loader, validation_data=val_loader,
                       initial_epoch=start, epochs=start + ft_epochs,
                       callbacks=[es2, perclass] + ([live] if live else []), verbose=1)
        post = _param_snapshot(model)  # head after fine-tune (best epoch restored)

        head_e, ft_e = len(h1.history["loss"]), len(h2.history["loss"])
        epochs_run = head_e + ft_e
        seen = len(tr_i) * epochs_run  # augmented views the model actually trained on
        rep = _weight_bias_report(pre, post)
        loss, acc = model.evaluate(val_loader, verbose=0)

        # Persist this fold to the DB: run-level summary + per-image train/val membership.
        hist_vl = list(h1.history.get("val_loss", [])) + list(h2.history.get("val_loss", []))
        hist_va = (list(h1.history.get("val_accuracy", h1.history.get("val_binary_accuracy", [])))
                   + list(h2.history.get("val_accuracy", h2.history.get("val_binary_accuracy", []))))
        tr_acc_hist = h2.history.get("accuracy", h2.history.get("binary_accuracy", []))
        save_kfold_fold({
            "fold": fold, "folds_total": folds,
            "epochs_completed": epochs_run, "head_epochs": head_e, "finetune_epochs": ft_e,
            "stopped_early": (head_e < head_epochs) or (ft_e < ft_epochs),
            "batch_size": BATCH_SIZE, "img_size": IMG_SIZE,
            "n_train": len(tr_i), "n_val": len(va_i),
            "val_loss": float(loss), "val_accuracy": float(acc),
            "best_val_loss": min(hist_vl) if hist_vl else None,
            "best_val_accuracy": max(hist_va) if hist_va else None,
            "final_train_loss": (h2.history.get("loss") or [None])[-1],
            "final_train_accuracy": tr_acc_hist[-1] if tr_acc_hist else None,
            "train_files": [pooled_names[int(i)] for i in tr_i],
            "val_files": [pooled_names[int(i)] for i in va_i],
        })
        save_kfold_class_stats(fold, perclass.rows)
        plot_class_pred_vs_actual(perclass.rows, classes, show=False,
                                  save_path=str(HERE / f"class_pred_vs_actual_fold{fold}.png"))
        plot_class_learning(perclass.rows, classes, show=False,
                            save_path=str(HERE / f"class_learning_fold{fold}.png"))

        print(f"  Fold {fold}/{folds}: val_acc={acc:.3f}  val_loss={loss:.3f}  "
              f"(train {len(tr_i)} unique / val {len(va_i)})")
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
    parser.add_argument("--no-balance", action="store_true",
                        help="train unweighted (default: keep all images and reweight the loss by "
                             "inverse class frequency -- dynamic balancing)")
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

    print(hardware.summary(HW))   # printed here (not at import) so it runs once, not per worker

    if not (DATA_DIR / "train").exists():
        print("No data/ found. Build it first:  python prepare_dataset.py")
        return

    if args.kfold:
        cross_validate(folds=args.folds, quick=args.quick, backbone=args.backbone,
                       show=not args.no_show, balance=not args.no_balance)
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
    live = (None if args.no_show else
            LivePlotCallback(save_path=str(HERE / "multiclass_curves.png"),
                             affinity=HW["plot_affinity"], class_names=classes))
    head_epochs = 2 if args.quick else 40
    ft_epochs = 2 if args.quick else 100  # raised from 40: let EarlyStopping stop it, not the cap

    # Per-class prediction-vs-actual on both splits, spanning both phases (one instance, so the
    # epoch numbering is continuous). Pure reporting; costs one forward pass per split per epoch.
    perclass = PerClassStats(train_loader, val_loader, classes)

    def phase_callbacks():
        cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
              perclass]
        if live:
            cb.insert(0, live)
        return cb

    print("\nPhase 1/2 -- training the classifier head (backbone frozen):")
    h1 = model.fit(train_loader, validation_data=val_loader, epochs=head_epochs,
                   callbacks=phase_callbacks())

    n_trainable = enable_finetuning(model)
    if live:
        live.mark_phase()  # draw the head -> fine-tune boundary on the live curve
    print(f"\nPhase 2/2 -- fine-tuning the top {BACKBONE_UNFREEZE} backbone layers "
          f"({n_trainable:,} trainable params) at LR {FINETUNE_LR:g}:")
    start = len(h1.history["loss"])  # continue epoch numbering for a seamless curve/log
    h2 = model.fit(train_loader, validation_data=val_loader, initial_epoch=start,
                   epochs=start + ft_epochs, callbacks=phase_callbacks())

    # Merge both phases -> one CSV + one DB run + one saved model.
    combined = {k: list(h1.history.get(k, [])) + list(h2.history.get(k, []))
                for k in set(h1.history) | set(h2.history)}
    _write_history_csv(combined, HERE / "multiclass_training_log.csv")
    epoch_rows = [(i + 1, {k: combined[k][i] for k in combined if i < len(combined[k])})
                  for i in range(len(combined["loss"]))]
    save_training_run(epoch_rows, batch_size=BATCH_SIZE, img_size=IMG_SIZE,
                      stopped_early=len(epoch_rows) < head_epochs + ft_epochs,
                      class_stats=perclass.rows)
    plot_class_pred_vs_actual(perclass.rows, classes,
                              save_path=str(HERE / "class_pred_vs_actual.png"), show=False)
    plot_class_learning(perclass.rows, classes,
                        save_path=str(HERE / "class_learning.png"), show=False)

    model.save(MODEL_PATH)
    print(f"\nSaved model to {MODEL_PATH.name} and classes to {CLASSES_PATH.name}  "
          f"({len(h1.history['loss'])} head + {len(h2.history['loss'])} fine-tune epochs)")
    print("Identify a jet with:  python identify.py path/to/jet.jpg")


if __name__ == "__main__":
    main()
