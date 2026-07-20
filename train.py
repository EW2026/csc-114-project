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

import gc
import os

os.environ.setdefault("KERAS_BACKEND", "torch")

# Production defaults for the convnext_tiny backbone. The empirically-best convnext config is
# Muon @ 512px, batch 8, jet-crop on -- the only convnext setup whose F18 recall RIDES resolution
# (2-fold CV 0.854; adam tops out at 0.849 @384 and its F18 is frozen at 0.709 regardless of how
# many pixels it gets). Locked in as DEFAULTS so `python train.py --backbone convnext_tiny`
# reproduces it without hand-setting six env vars. setdefault, NOT assignment: an explicitly
# exported JET_* still wins, so sweeps/A-Bs override freely and efficientnet is untouched. Must run
# before `from common import IMG_SIZE, JET_CROP` (both are import-time) and before
# configure_for_backbone() reads JET_BATCH. NB: Muon's F18 is init-sensitive per fold in CV, but a
# final single model trains on ALL data (no held-out fold to collapse), so the resolution win applies.
import sys as _sys
if "convnext_tiny" in _sys.argv:
    os.environ.setdefault("JET_OPT", "muon")
    os.environ.setdefault("JET_IMG_SIZE", "512")
    os.environ.setdefault("JET_BATCH", "8")
    os.environ.setdefault("JET_CROP", "1")
# Production defaults for inceptionv3, the third ensemble backbone (the F18 anchor). Its config is
# adam @ 512px, batch 8, jet-crop on, unfreeze-200 -- 512 is where its multi-scale branches finally
# resolve the confusable teens (flat 320/384 ~0.735, JUMPS to 0.804 at 512). adam only (muon craters
# it -- Inception is nearly all Conv2D, which muon can't orthogonalize), unfreeze stays at its
# BACKBONE_TUNING default of 200 (full unfreeze diverges). Same setdefault/overridable contract.
if "inceptionv3" in _sys.argv:
    os.environ.setdefault("JET_OPT", "adam")
    os.environ.setdefault("JET_IMG_SIZE", "512")
    os.environ.setdefault("JET_BATCH", "8")
    os.environ.setdefault("JET_CROP", "1")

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
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from torchvision import datasets

# Shared preprocessing / augmentation / balancing / logging.
from attributes import attribute_matrix
from common import (IMG_SIZE, JET_CROP, SEED, augmentation_layers, class_weights, jet_loader,
                    transform)
from db import save_training_run, reset_kfold, save_kfold_fold, save_kfold_class_stats
from perceptual import build_index, group_ids
from visualize import (LivePlotCallback, plot_kfold, plot_class_pred_vs_actual,
                       plot_class_learning)

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"
MODEL_PATH = HERE / "aircraft_classifier.keras"
CLASSES_PATH = HERE / "aircraft_classes.json"

# Batch size: hardware detection sets the ceiling, but we CAP it rather than scale it with
# IMG_SIZE. Fitting a VRAM model on two measured runs (224@48 -> 4287MB, 288@32 -> 4585MB):
#
#     VRAM_MB ~= 1367 + 1213 * (batch * pixels / 1e6)        [predicted 4700, actual peak 4697]
#
# ...says 320@32 lands near 5.3GB on this 8GB card -- comfortable. An earlier version scaled the
# batch down as resolution rose, which was safe but wrong for the experiment: batch size changes
# gradient noise, so letting it drift with IMG_SIZE confounds every resolution comparison with a
# regularization change. Holding it CONSTANT is what makes 288-vs-320 a single-variable test.
# min() so a weaker machine (CPU tier = 16) still gets its own smaller batch.
#
# CAUTION: 384@32 would need ~7.1GB -- too close to the ceiling with a display on the same card.
# Going past 320 means dropping this cap and re-introducing the confound. Measure, don't guess.
#
# The VRAM model above is fitted for EFFICIENTNETV2B0 (~7M params). It does NOT transfer to a
# bigger backbone: ConvNeXt-Tiny is ~28M params and stores far larger activations, so 320@32 will
# not fit in 8GB. Override the cap for those runs rather than editing this line:
#
#     $env:JET_BATCH=12 ; python train.py --kfold --backbone convnext_tiny
#
# Note this DOES change gradient noise, so a convnext run at a smaller batch is not a clean
# single-variable comparison against efficientnet. That is fine for its purpose -- it is an
# ENSEMBLE MEMBER, where architectural diversity is the point, not a controlled A/B.
MAX_BATCH = int(os.environ.get("JET_BATCH", "32"))
BATCH_SIZE = min(HW["batch_size"], MAX_BATCH)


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


class _DualTarget(Dataset):
    """Yield the class label TWICE, once per model head.

    Keras needs one target per output. Both heads take the same integer class: the classifier uses
    it directly, and the auxiliary head's loss looks the attribute row up from it (see _aux_loss).
    So no image is relabelled -- the second target is literally the same number.
    """

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        out = self.base[i]
        if len(out) == 3:                       # (x, y, sample_weight) -- the train loader
            x, y, w = out
            return x, (y, y), w
        x, y = out                              # (x, y) -- validation
        return x, (y, y)


def _cached_loader(cached_ds, indices=None, shuffle=True, class_weight=None,
                   dual_target: bool = False) -> DataLoader:
    """DataLoader over the in-RAM cache. num_workers=0 on purpose: the images are already resized
    in RAM, so worker subprocesses would only add IPC and copy the whole cache into each worker
    (Windows spawn) for no gain. pin_memory still overlaps the host->device copy. When
    class_weight is given, samples carry that class's loss weight (dynamic balancing)."""
    ds = cached_ds if indices is None else Subset(cached_ds, indices)
    if class_weight is not None:
        vec = np.array([class_weight[i] for i in range(len(class_weight))])
        ds = _Weighted(ds, vec)
    if dual_target:
        ds = _DualTarget(ds)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle,
                      num_workers=0, pin_memory=HW["pin_memory"])


def _report_class_weights(classes, targets, weights) -> None:
    counts = np.bincount([int(t) for t in targets], minlength=len(classes))
    print("Dynamic class weights (all images kept; loss reweighted by inverse frequency):")
    for i, name in enumerate(classes):
        print(f"  {name:<6} {counts[i]:>4} imgs   weight {weights[i]:.3f}")


VAL_FRACTION = 0.18  # matches the on-disk split (246 val / 1369 total) so --reshuffle is comparable


def load_datasets(balance: bool = True, reshuffle: bool = False,
                  dual_target: bool = False):
    """Cache train+val to RAM once, return (train_loader, val_loader).

    balance=True -> keep every image and reweight the loss by inverse class frequency (dynamic
    balancing, carried as per-sample weights on the train loader). balance=False -> no weighting.
    Either way NO images are dropped. Validation is always unweighted.

    reshuffle=True -> IGNORE the data/train vs data/val directories, pool every image and draw a
    fresh stratified split. The on-disk val set was hand-curated to hold the cleanest, best-framed
    planforms, which makes it EASIER than the data the model will actually meet: the same weights
    scored ~64% against curated val but only ~54% under k-fold, and the whole gap was that
    optimism. So the default split flatters the model and understates its confusions. Reshuffling
    costs the curation but buys an honest number -- and, unlike --kfold, still ships a saved model.
    """
    train_base = datasets.ImageFolder(DATA_DIR / "train", transform=transform,
                                      target_transform=int_target, loader=jet_loader)
    val_base = datasets.ImageFolder(DATA_DIR / "val", transform=transform,
                                    target_transform=int_target, loader=jet_loader)
    classes = train_base.classes
    print("Classes:", classes)

    if reshuffle:
        targets = np.array([int(t) for t in (train_base.targets + val_base.targets)])
        print(f"Reshuffling: pooling all {len(targets)} images and drawing a fresh stratified "
              f"{100 * (1 - VAL_FRACTION):.0f}/{100 * VAL_FRACTION:.0f} split "
              f"(the curated data/val directories are ignored).")
        cache = build_cache(ConcatDataset([train_base, val_base]), "pooled")
        sss = StratifiedShuffleSplit(n_splits=1, test_size=VAL_FRACTION, random_state=SEED)
        tr_i, va_i = next(sss.split(np.zeros(len(targets)), targets))
        weights = class_weights(targets[tr_i], len(classes)) if balance else None
        if weights is not None:
            _report_class_weights(classes, targets[tr_i].tolist(), weights)
        return (_cached_loader(cache, tr_i.tolist(), shuffle=True, class_weight=weights,
                               dual_target=dual_target),
                _cached_loader(cache, va_i.tolist(), shuffle=False, dual_target=dual_target))

    print("Caching images to RAM (one-time letterbox; no per-epoch resize afterwards):")
    train_cache = build_cache(train_base, "train")
    val_cache = build_cache(val_base, "val")

    weights = None
    if balance:
        weights = class_weights(train_base.targets, len(classes))
        _report_class_weights(classes, train_base.targets, weights)
    train_loader = _cached_loader(train_cache, shuffle=True, class_weight=weights,
                                  dual_target=dual_target)
    val_loader = _cached_loader(val_cache, shuffle=False, dual_target=dual_target)
    return train_loader, val_loader


# =================================================================================================
# EXPERIMENT ARC -- how we got from the first honest baseline to the production configs below.
# Kept in-source as the project's own record (the write-up/deck is built from it). Every number is
# MEASURED, 2-fold CV on the leak-free grouped split unless noted; pre-fix scores were discarded.
#
#   1. LEAKAGE (perceptual.py).  sha256 dedup missed re-encoded/resized re-scrapes and sibling crops
#      of one photograph, so ~15% of the set could sit in both train and val. Fix: dHash near-dup
#      detection + StratifiedGroupKFold, grouping by source photograph. 1469 -> 1415 images, 1318
#      unique photographs. This reset every baseline; everything below is post-fix.
#
#   2. CROP is the biggest single lever (common.py, JET_CROP).  Cropping to the detected jet deletes
#      the background shortcut ("carrier deck => F-14") and halves the scale range. convnext's
#      production default; efficientnet's response is under test.
#
#   3. RESOLUTION is backbone-specific (common.py, IMG_SIZE).  convnext rides pixels up to 512;
#      efficientnet peaks at 320. adam's F18 is frozen at 0.709 regardless of resolution.
#
#   4. OPTIMIZER (_make_optimizer).  adam == muon within noise at 384; muon only pulls ahead at HIGH
#      resolution and ONLY on F18. But muon -- and SOAP (soap.py), its principled eigenbasis cousin
#      -- suffer INIT ROULETTE: F18 collapses on one CV fold and WHICH fold flips with the seed,
#      while overall CV barely moves. adam is init-robust. -> muon@512 for the peak single model,
#      adam for a reproducible one. SOAP: wired and correct, but no edge and ~25% slower -> shelved.
#
#   5. F18 is the bottleneck, and the two backbones fail on it OPPOSITELY.  convnext UNDER-claims F18
#      (precision 0.86, misses hard angles = a RECALL problem); efficientnet OVER-claims it
#      (precision 0.66, 73 non-F18 dumped in = a PRECISION problem). F18 is human-distinguishable, so
#      this is a model limit, not a data one.
#
#   6. THIRD BACKBONE = InceptionV3, and it reshaped the result.  ResNet50 was rejected first --
#      weakest (0.72), BatchNorm-unstable at the batch-8 the 8GB card forces (per-class recall swings
#      ~4x convnext's, high fold variance), and it DRAGS F18. InceptionV3 is the winner: flat at
#      320/384 (~0.735), then JUMPS at 512 to 0.804 -- the same flatten-then-jump convnext showed,
#      but plain ADAM unlocked it (no muon needed). The whole jump is the confusable teens (F14
#      0.53->0.84, F22, F15): the multi-scale branches resolving fine tail/intake cues once given the
#      pixels. Inception@512 F18 = 0.806, HIGHER than convnext's 0.709 -- it is the F18 anchor (4).
#
#   7. INCEPTION@512 CEILING mapped -- three levers, all dead ends.  muon HURTS (Inception is nearly
#      all Conv2D; muon only orthogonalizes 2-D tensors, so it routes the whole backbone to its
#      internal AdamW and cratered F18 0.806->0.55). full-unfreeze DIVERGES (all 311 layers at ft_lr
#      1e-4 collapse to random -- adam AND muon; an optimization blowup, resolution-independent, whose
#      fix is a lower ft_lr not more capacity). resolution PLATEAUS (576 <= 512; data ceiling ~640,
#      where crops start upscaling). So Inception = adam / 512 / crop / unfreeze-200.
#
#   8. ENSEMBLE -- the payoff.  Backbones miss DIFFERENT F18 images, so averaging their softmax on the
#      shared fold split recovers F18 none gets alone. Arc: convnext+efficientnet 0.859 / F18 0.771
#      (where this started) -> +Inception@512 0.897 / 0.849 -> weight-tuned [cnx 1.5, enet 1, inc 1.5]
#      0.902 / 0.859.  A clean 2-model convnext+Inception@512 alone = 0.878 / 0.829 (the original
#      "two models" goal, best-ever F18 for a pair).
#
# PRODUCTION CONFIGS (hardcoded per backbone -- see the setdefault block at the top of this file and
# BACKBONE_TUNING below).  FINAL ENSEMBLE = convnext + efficientnet + Inception@512, weighted
# 1.5/1/1.5 -> 0.902 overall / F18 0.859 (2-fold CV; +4.3 overall, +8.8 F18 vs the 0.859/0.771 start):
#   convnext_tiny     muon, 512px, batch 8, crop           CV 0.854  (peak single-model config)  ~5.8GB
#   efficientnetv2b0  adam, 320px, batch 32, NO crop       CV 0.761 / 0.799 (2-/4-fold)          ~5.3GB
#         crop A/B'd at 320: +0.006 (noise) but LOWERS F18 0.693->0.663 -- no-crop kept. Backbone-
#         specific: crop is convnext's biggest lever and efficientnet's non-event.
#   inceptionv3       adam, 512px, batch 8, crop, unfreeze-200   CV 0.804  (the F18 anchor)       ~5.2GB
#         resnet50 was the other candidate: rejected (0.72, BatchNorm-unstable at batch 8, drags F18).
#
# VRAM (8GB card, ~7.8GB usable; the driver reserves ~370MB of the 8188). Measured peaks above. SOAP
# costs ~+0.9GB over adam/muon (it stores the G G^T / G^T G covariances + their eigenbases per 2-D
# weight): convnext-SOAP@512 was ~6.2GB, SOAP@384 @batch16 ~7.7GB (near ceiling, still no spill).
# Counter-intuitively 512 @batch8 uses LESS activation memory than 384 @batch16 -- halving the batch
# beats the bigger frame. SPILL SIGNATURE: past the ceiling torch spills to shared system RAM over
# PCIe (a soft-OOM, not a crash) -- step time jumps ~0.4s -> ~2s and GPU util DROPS. Whole-second
# steps while VRAM is below ~7.6GB are the SOAP eigh spike, NOT a spill.
# =================================================================================================

# Swappable ImageNet backbones. Each entry is (constructor, preprocess_mode). The mode is the input
# normalization the backbone was PRETRAINED with -- get_model() applies it to 0-255 RGB, and it lives
# INSIDE the saved model so evaluate.py / identify.py stay identical regardless of backbone:
#   "raw"   -> feed 0-255; the model normalizes internally      (EfficientNetV2, ConvNeXt)
#   "tf"    -> scale to [-1, 1]                                  (MobileNetV2, InceptionV3)
#   "caffe" -> RGB->BGR + ImageNet mean-subtract                (ResNet50; via its preprocess_input)
# Using the WRONG mode mostly costs the frozen-head phase (the head trains on mis-scaled features and
# fine-tuning has to undo it), so each backbone gets the mode it was trained with.
BACKBONES = {
    "mobilenetv2":      (keras.applications.MobileNetV2, "tf"),
    "efficientnetv2b0": (keras.applications.EfficientNetV2B0, "raw"),
    "convnext_tiny":    (keras.applications.ConvNeXtTiny, "raw"),
    "resnet50":         (keras.applications.ResNet50, "caffe"),
    "inceptionv3":      (keras.applications.InceptionV3, "tf"),
}
# Best default for this dataset size (~79 images/class): stronger features than
# MobileNetV2, still light enough not to overfit a small set.
DEFAULT_BACKBONE = "efficientnetv2b0"

# PER-BACKBONE TUNING. batch and unfreeze depth are NOT portable across architectures, and using one
# backbone's numbers on another silently ruins the run:
#
#   batch    -- VRAM is dominated by ACTIVATIONS (batch x pixels), so a heavier backbone needs a
#               smaller batch. Measured on the 8GB card at 320px: efficientnet fits 32, convnext
#               does not (32 overflows at every unfreeze depth; 24 is the ceiling).
#
#   unfreeze -- counts LAYERS, but what matters is TRAINABLE PARAMETERS, and the two only line up
#               for the backbone the number was tuned on:
#                   efficientnetv2b0  270 layers,  5.9M params -> top 120 = 4.45M (75% of backbone)
#                   convnext_tiny     133 layers, 27.8M params -> top 120 = 27.7M (ALL of it)
#               Running convnext at 120 would full-fine-tune 28M params on 1462 images.
#
# The convnext numbers are MEASURED, not guessed. At unfreeze=10 (4.77M, matching efficientnet's
# plasticity) it could not fit the training set at all -- peak train 0.954, and F-18 stuck at 0.88
# train / 0.52 val while every other class trained to 0.96+. Unfreezing 4 blocks instead of 2
# (15.47M) took peak train to 0.988, F-18 val 0.52 -> 0.72, and fold accuracy 0.765 -> 0.828.
# Train is now SATURATED, so going deeper (uf=32 is only +1.2M params) has nothing left to fit.
BACKBONE_TUNING = {
    "efficientnetv2b0": {"batch": 32, "unfreeze": 120},   # 4.45M trainable; 32 is its production batch
    "convnext_tiny":    {"batch": 24, "unfreeze": 25},    # 15.47M trainable (4 blocks)
    "mobilenetv2":      {"batch": 32, "unfreeze": 120},
    # Third-backbone candidates (batches are VRAM-MEASURED on the 8GB card; unfreeze is an UNTUNED
    # starting point, not a measured knee like convnext's -- to be tuned once accuracy is in):
    "resnet50":         {"batch": 8,  "unfreeze": 100},   # ~25M params, activation-HEAVY: 16 spills
    "inceptionv3":      {"batch": 16, "unfreeze": 200},   # ~24M params, moderate: 16 fits to 384
}
# NB: convnext's batch=24 here is the 320px fallback (batch 32 overflows 8GB at 320). The PRODUCTION
# convnext run is 512px @ batch 8 -- the setdefault block at the top of this file forces JET_BATCH=8,
# which configure_for_backbone() reads BEFORE this dict, so the 24 only applies to a 320px convnext
# experiment. unfreeze=25 (top 4 blocks) is the measured knee for BOTH resolutions.


def configure_for_backbone(backbone: str) -> None:
    """Rebind BATCH_SIZE / BACKBONE_UNFREEZE for the backbone actually being trained.

    Must run BEFORE any DataLoader is built (they read BATCH_SIZE at call time) and before
    enable_finetuning() runs. An explicit env var still wins, so a sweep needs no code edit:

        $env:JET_BATCH=16 ; $env:JET_UNFREEZE=32 ; python train.py --backbone convnext_tiny
    """
    global BATCH_SIZE, BACKBONE_UNFREEZE
    tuning = BACKBONE_TUNING.get(backbone, {"batch": 32, "unfreeze": 120})
    batch = int(os.environ["JET_BATCH"]) if os.environ.get("JET_BATCH") else tuning["batch"]
    BATCH_SIZE = min(HW["batch_size"], batch)
    BACKBONE_UNFREEZE = (int(os.environ["JET_UNFREEZE"]) if os.environ.get("JET_UNFREEZE")
                         else tuning["unfreeze"])


# Weight on the auxiliary structural loss. Small on purpose: this head exists to APPLY PRESSURE on
# the shared representation, not to compete with the real objective. Too large and the model spends
# capacity nailing "2 engines" -- a fact worth almost nothing on its own, since 6 of 8 classes have
# two -- at the expense of naming the jet.
AUX_WEIGHT = 0.3

# Set by get_model() when the auxiliary head is enabled; _aux_loss() reads them at graph time.
ATTR_TABLE: np.ndarray | None = None
ATTR_FLAGS: list[str] = []


def get_model(num_classes: int, backbone: str = DEFAULT_BACKBONE, augment: bool = True,
              aux_classes: list[str] | None = None):
    """aux_classes: class names, in label order, to enable the structural attribute head."""
    global ATTR_TABLE, ATTR_FLAGS
    if backbone not in BACKBONES:
        raise ValueError(f"unknown backbone {backbone!r}; choose from {sorted(BACKBONES)}")
    constructor, preprocess = BACKBONES[backbone]

    if aux_classes:
        ATTR_TABLE, ATTR_FLAGS = attribute_matrix(aux_classes)

    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = inputs
    if augment:
        for layer in augmentation_layers():
            x = layer(x)
    if preprocess == "tf":
        x = layers.Rescaling(scale=1 / 127.5, offset=-1)(x)          # -> [-1, 1]
    elif preprocess == "caffe":
        x = keras.applications.resnet.preprocess_input(x)            # RGB->BGR + ImageNet mean-subtract
    # "raw": the backbone normalizes 0-255 internally, so feed x unchanged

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
    outputs = layers.Dense(num_classes, activation="softmax", name="class")(x)

    if not aux_classes:
        model = keras.Model(inputs, outputs)
        _compile(model, None, aux_classes)
        return model

    # Auxiliary structural head: predicts fuselage width / wing / cant / engines / tails / shape
    # off the SAME 128-d the classifier reads. Its targets are a lookup from the class label, so no
    # image is relabelled and no information is added -- the point is PRESSURE, not data. Gradient
    # from this loss flows back through the shared 128-d into the backbone and forces it to build a
    # width-sensitive feature it currently skips (the model reaches 98% on clean train images
    # without one, so plain cross-entropy gives it no reason to bother).
    attrs = layers.Dense(len(ATTR_FLAGS), activation="sigmoid", name="attrs")(x)
    model = keras.Model(inputs, [outputs, attrs])
    _compile(model, None, aux_classes)
    return model


def _aux_loss(y_true, y_pred):
    """Binary cross-entropy against the attribute row implied by the class label.

    y_true is the ordinary integer class (both heads are handed the same target); the attribute
    vector is looked up from ATTR_TABLE, so this needs no extra columns in the dataset.
    """
    idx = keras.ops.cast(keras.ops.reshape(y_true, (-1,)), "int32")
    target = keras.ops.take(keras.ops.convert_to_tensor(ATTR_TABLE), idx, axis=0)
    return keras.ops.mean(keras.losses.binary_crossentropy(target, y_pred))


# Weight decay must only ever touch WEIGHT MATRICES (conv/dense kernels). Decaying a bias just
# shifts the decision boundary for no regularization benefit; decaying a norm gain/offset, or
# ConvNeXt's LayerScale, shrinks the network's own scaling toward zero -- that DAMAGES the model
# rather than regularizing it. Measured, not theoretical: with decay hitting these, convnext's
# train->val GAP got WORSE (0.186 -> 0.202) while accuracy fell 1.9pt. Decay that *increases*
# overfitting is the signature of decaying the wrong tensors.
#
# The rule is DIMENSIONAL, not name-based, and that is deliberate. Keras's ConvNeXt creates its
# LayerScale via add_weight() with NO name= (applications/convnext.py), so those 18 tensors are
# auto-named "variable", "variable_1", ... and a ["bias","gamma","beta"] anchor list silently
# MISSES every one of them -- while they are the most damaging thing to decay in the whole model:
# they init at 1e-6 and gate each block's residual branch, so decaying them toward zero switches
# the block off. Every no-decay tensor (bias, norm gain/offset, LayerScale) is <=1-D and every
# kernel is >=2-D, so selecting on rank catches them all regardless of naming. Anchors are still
# passed as a belt-and-braces second net.
NO_DECAY_ANCHORS = ["bias", "gamma", "beta"]


def _make_optimizer(lr, model=None):
    """Build the optimizer from JET_OPT (adam|adamw|muon) so an A/B can swap ONLY the update rule.

    The SAME learning rate is handed to every optimizer -- a controlled comparison isolates the
    optimizer, not the LR. JET_WD sets the decoupled weight decay for adamw/muon (ignored by adam).
    Note: at a fixed LR tuned for Adam, Muon (normalized updates) may be under-stepped -- read its
    result with that in mind, not as a verdict on the optimizer in isolation.

    JET_WD_EXCLUDE=1 (default) keeps weight decay off every <=1-D tensor (see NO_DECAY_ANCHORS).
    Set it to 0 only to reproduce the older, deliberately-naive runs. Muon needs this just as much
    as AdamW: it only orthogonalizes EXACTLY-2D variables and routes everything else -- every conv
    kernel, every bias, every norm gain -- through its internal AdamW, decay included.
    """
    # RESULTS (2-fold CV, convnext_tiny, crop, leak-free grouped split):
    #   adam  384 = 0.849  -- adam's resolution knee; its F18 is FROZEN at 0.709 at every resolution.
    #   muon  384 = 0.837   416 = 0.840   512 = 0.854  -- muon only beats adam at HIGH resolution, and
    #         only through F18, whose recall it rides up with pixels (fold-1 F18 0.767 -> 0.806 -> 0.854).
    #   soap  512 = 0.832 (seed42) / 0.862 (seed1)  -- SOAP (soap.py), the principled eigenbasis
    #         preconditioner. No accuracy edge over muon, ~25% slower (per-step eigendecomposition).
    # INIT ROULETTE -- why muon/soap are NOT used for a reproducible model. Both are init-sensitive on
    #   F18: reseeding muon@384 flipped which fold collapses (F18 s42 0.767/0.686 -> s1 0.680/0.716);
    #   soap@512 did the same (s42 fold-2-high 0.728/0.755 -> s1 fold-1-high 0.854/0.725). Overall CV
    #   is unmoved; only F18 sloshes between folds. adam is stable (CV +/-0.002 across seeds).
    #   VERDICT: adam = reproducible leg; muon@512 = peak SINGLE model (a final all-data train has no
    #   held-out fold to collapse, so the resolution win applies cleanly). soap = correct but shelved.
    name = os.environ.get("JET_OPT", "adam").lower()
    # Phase 1 (frozen head) calls with lr=None -> use JET_HEAD_LR (default 1e-3, Keras Adam's
    # default). Phase 2 passes FINETUNE_LR explicitly, so this only ever affects the head phase.
    # Lowering it (e.g. 3e-4) is the lever for convnext's oscillating head -- bouncing rather than
    # climbing is the classic too-high-LR signature.
    lr = lr or float(os.environ.get("JET_HEAD_LR", "1e-3"))
    wd = float(os.environ.get("JET_WD", "1e-4"))
    if name == "adam":
        return keras.optimizers.Adam(lr)          # no weight decay at all; wd is not applicable
    if name == "adamw":
        opt = keras.optimizers.AdamW(lr, weight_decay=wd)
    elif name == "muon":
        # adam_weight_decay MUST be set too, not just weight_decay. Muon overrides
        # _apply_weight_decay and picks the constant per variable: `weight_decay` for the 2-D
        # tensors it orthogonalises, `adam_weight_decay` for everything routed to its internal
        # AdamW. Leaving the latter at its 0.004 default means the value passed here only ever
        # reaches the 2-D tensors -- on efficientnet that is 3.6% of the trainable parameters, so
        # 96% of the model silently trained at 0.004 regardless of JET_WD. Same knob, both paths.
        opt = keras.optimizers.Muon(learning_rate=lr, weight_decay=wd, adam_weight_decay=wd)
    elif name == "soap":
        # SOAP (Adam in the Shampoo eigenbasis). Same 2-D-vs-rest routing as Muon, so the A/B
        # isolates the update rule. weight_decay flows through the base optimizer's decoupled decay
        # and the rank-based exclusion below, exactly like adamw/muon -- no per-tensor handling here.
        from soap import SOAP
        opt = SOAP(learning_rate=lr, weight_decay=wd,
                   precondition_frequency=int(os.environ.get("JET_SOAP_FREQ", "10")),
                   max_precond_dim=int(os.environ.get("JET_SOAP_MAXDIM", "10000")))
    else:
        raise ValueError(f"unknown JET_OPT={name!r}; choose adam|adamw|muon|soap")
    if os.environ.get("JET_WD_EXCLUDE", "1") == "1":
        # Must happen BEFORE the optimizer builds. Rank-based selection is the load-bearing net
        # (it catches ConvNeXt's unnamed LayerScale); the anchors are a fallback for the
        # model=None path. Recomputed per compile, so phase 2's newly-unfrozen tensors are covered.
        if model is not None:
            no_decay = [v for v in model.trainable_variables if len(v.shape) <= 1]
            opt.exclude_from_weight_decay(var_list=no_decay, var_names=NO_DECAY_ANCHORS)
        else:
            opt.exclude_from_weight_decay(var_names=NO_DECAY_ANCHORS)
    return opt


def _compile(model, lr, aux_classes):
    """Single place that knows the loss config -- enable_finetuning() recompiles, and if the two
    call sites disagreed the auxiliary head would silently stop training at phase 2."""
    opt = _make_optimizer(lr, model)
    if not aux_classes:
        model.compile(optimizer=opt, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return
    model.compile(
        optimizer=opt,
        loss={"class": "sparse_categorical_crossentropy", "attrs": _aux_loss},
        loss_weights={"class": 1.0, "attrs": AUX_WEIGHT},
        metrics={"class": ["accuracy"]},
    )


# Fine-tuning: after the head has learned on frozen features, unfreeze the top of the
# backbone and keep training at a lower LR so the features specialize to aircraft.
# 30 -> 60 -> 120 layers, and LR 1e-5 -> 1e-4. The underfitting suspected above is now measured:
# best TRAIN accuracy is only ~66% on 1124 images, i.e. the model cannot fit even what it is
# shown, with a mere ~5pt train/val gap. And at 1e-5 the backbone moved ~1e-5/step -- a ratio of
# ~1e-4 against its weight scale, roughly 10x below the healthy ~1e-3 -- so the features were
# effectively frozen even where they were nominally "unfrozen". More depth + 10x LR is the fix.
#
# THIS NUMBER IS ARCHITECTURE-SPECIFIC AND DOES NOT TRANSFER. It counts LAYERS, but what matters is
# TRAINABLE PARAMETERS, and the two only line up for the backbone it was tuned on:
#
#     efficientnetv2b0   270 layers,  5.92M params -> top 120 = 4.45M trainable (75% of backbone)
#     convnext_tiny      133 layers, 27.82M params -> top 120 = 27.7M trainable (100% -- ALL of it)
#
# So running convnext with this default full-fine-tunes a 28M-parameter model on 1462 images: an OOM
# on an 8GB card, and overfitting if it fit. The right match is by PLASTICITY, not by percentage --
# convnext's top 10 layers are 4.77M params, almost exactly efficientnet's 4.45M. Override per run:
#
#     $env:JET_UNFREEZE=10 ; $env:JET_BATCH=12 ; python train.py --kfold --backbone convnext_tiny
BACKBONE_UNFREEZE = int(os.environ.get("JET_UNFREEZE", "120"))
#
# 1e-4 IS AN EFFICIENTNET NUMBER. ConvNeXt is a transformer-style architecture (LayerNorm, GELU,
# 7x7 depthwise blocks) and is known to be more LR-sensitive than a plain CNN -- it is normally
# fine-tuned with AdamW at a LOWER rate with layer-wise decay. At 1e-4 it merges F-18 into F-14:
# 24 of its 40 exclusive F-18 losses (60%) land on F-14, and it over-claims F-14 at 1.14-1.42 in
# every fold. Neighbouring classes collapsing into one is a classic too-high-LR signature -- the
# optimizer never settles into a boundary fine enough to separate them.
#
# Override per run (this is the last untested knob on that backbone):
#     $env:JET_FT_LR=3e-5 ; python train.py --kfold --backbone convnext_tiny
FINETUNE_LR = float(os.environ.get("JET_FT_LR", "1e-4"))  # 10x 1e-5: there the layers barely budged

# 4 -> 8 for both phases. val_loss is noisy enough that patience 4 was quitting on plateaus the
# model would have climbed out of. Two 320px runs with identical data and config made the case:
# one head ran 40 epochs down to val_loss 1.07 and its fold scored 0.808; the other tripped
# patience at epoch 11 on loss 1.33 and scored only 0.778 -- phase 2 does NOT wash out a
# badly-warmed-up head.
#
# Raising patience cannot make the RESULT worse, only the runtime: restore_best_weights=True means
# the extra epochs are pure lookahead, and the best epoch is what gets kept regardless. The cost is
# up to 4 extra epochs per phase; the benefit is not mistaking a plateau for a ceiling.
HEAD_PATIENCE = 8
FINETUNE_PATIENCE = 8

# 80 -> 10. The head phase was eating 58 epochs PER FOLD (234 across a 4-fold run = 70 of the
# 111 minutes) to reach ~0.65 on frozen features -- and then fine-tuning unfreezes the backbone and
# largely rewrites that work anyway. The evidence that a short head is harmless is accidental but
# direct: three 320px runs whose heads stopped at 40, 11 and 40 epochs scored 0.808, 0.778 and 0.752.
# The 11-epoch head landed in the MIDDLE. Head length did not predict the outcome.
#
# The theoretical risk is real -- an undertrained head sends big noisy gradients into the backbone
# the moment it unfreezes, which is what the two-phase design exists to prevent -- but FINETUNE_LR
# is 1e-4, BatchNorm stays frozen, and the 11-epoch run came out fine.
#
# Payoff: a k-fold drops from ~111 min to ~53 min. That does not buy accuracy; it buys twice as many
# experiments, and experiments are what have actually been buying accuracy.
#
# CAVEAT the 10-cap was only ever validated on EFFICIENTNET (the 40/11/40 runs above are all effnet).
# On convnext the frozen-feature head is measurably NOT converged at 10 -- it sits at ~0.30 val_acc,
# oscillating +/-8pt epoch to epoch, while effnet's head has smoothly reached ~0.50. So the cap may be
# amputating convnext's head phase and handing phase 2 an undertrained, unstable starting point.
# JET_HEAD_EPOCHS raises the cap so HEAD_PATIENCE (8) can actually decide when the head is done.
HEAD_EPOCHS = int(os.environ.get("JET_HEAD_EPOCHS", "10"))



class _NormalizeAuxMetrics(keras.callbacks.Callback):
    """Rename the two-head metric keys back to the single-head names, in place, FIRST.

    Attaching a second output makes keras rename every metric: accuracy -> class_accuracy,
    loss -> class_loss, and `loss` becomes the WEIGHTED TOTAL (class + AUX_WEIGHT*attrs). Every
    consumer in this project was written against the single-head names and they all fail SILENTLY:

      EarlyStopping(monitor="val_loss")  selects on the total, so the model can be kept because it
                                         got better at guessing fuselage width -- observed live:
                                         epoch 33 had a WORSE class loss than epoch 26 but a better
                                         total, reset patience, and became the restored "best".
      history.get("val_accuracy")        returns [] -> best_val_accuracy silently becomes None
      _write_history_csv                 drops the accuracy columns
      visualize.py                       plots an EMPTY accuracy chart

    Running first in the callback list means EarlyStopping, History and the live plot all see the
    corrected dict. The real total is preserved as total_loss/val_total_loss for anyone who wants it.
    """

    MAP = {"class_accuracy": "accuracy", "class_loss": "loss",
           "val_class_accuracy": "val_accuracy", "val_class_loss": "val_loss"}

    def on_epoch_end(self, epoch, logs=None):
        if not logs or "class_loss" not in logs:
            return
        logs["total_loss"] = logs.get("loss")
        logs["val_total_loss"] = logs.get("val_loss")
        for src, dst in self.MAP.items():
            if src in logs:
                logs[dst] = logs[src]


def _find_backbone(model):
    """The functional ImageNet submodel embedded in our model (MobileNetV2/EfficientNet/...)."""
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            return layer
    raise ValueError("no backbone submodel found in the model")


def enable_finetuning(model, unfreeze: int | None = None, lr: float = FINETUNE_LR) -> int:
    """Unfreeze the top `unfreeze` backbone layers and recompile at a low LR for phase 2.

    unfreeze=None resolves to BACKBONE_UNFREEZE **at call time**. It must NOT be a default argument:
    Python binds defaults at import, so `unfreeze=BACKBONE_UNFREEZE` in the signature would freeze
    in the value from before configure_for_backbone() ran -- and a convnext run would silently
    fine-tune 120 layers (its ENTIRE 28M-param backbone) while the log printed 25.

    BatchNorm layers stay frozen (in inference mode) -- updating their running stats on a small
    dataset/batch would wreck the pretrained features. This is a no-op on ConvNeXt, which has no
    BatchNorm at all (19 LayerNorm instead); that is correct, since LayerNorm carries no running
    stats and training its affine params during fine-tuning is standard.

    Returns the new trainable parameter count.
    """
    if unfreeze is None:
        unfreeze = BACKBONE_UNFREEZE
    base = _find_backbone(model)
    base.trainable = True
    for layer in base.layers[:-unfreeze]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    # Recompile through the SAME helper get_model() used. If this hardcoded the plain loss, the
    # auxiliary head would silently stop training the moment phase 2 began -- the run would look
    # fine and the experiment would be measuring nothing.
    _compile(model, lr, aux_classes=bool(len(model.outputs) > 1))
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

    def __init__(self, train_loader, val_loader, classes, live_csv=None, fold=None,
                 val_names=None, val_pred_csv=None):
        super().__init__()
        self.train_loader, self.val_loader, self.classes = train_loader, val_loader, classes
        self.rows: list[dict] = []
        self._prev = None  # previous epoch's output-layer [kernel; bias], column per class
        # These rows only reached the DB when a FOLD FINISHED, so for ~25 minutes at a stretch
        # the per-class numbers existed nowhere but this process's memory and the plot window.
        # Nobody outside could answer "is F-18 recovering?" while there was still time to act on
        # the answer. Flush each epoch to a CSV so the run is inspectable WHILE it runs.
        self.live_csv = Path(live_csv) if live_csv else None
        self.fold = fold
        self._csv_header_written = False
        self.val_names = val_names          # [(filename, class)] in VAL LOADER ORDER
        self.val_pred_csv = Path(val_pred_csv) if val_pred_csv else None

    def _counts(self, loader):
        """One inference pass -> per-class actual/predicted/correct counts, mean cross-entropy,
        AND the full confusion matrix. All of it falls out of the same softmax outputs we already
        need for the argmax, so the matrix costs one extra increment per image."""
        n = len(self.classes)
        actual, pred, corr = (np.zeros(n, dtype=int) for _ in range(3))
        loss_sum = np.zeros(n, dtype=float)
        cm = np.zeros((n, n), dtype=int)          # cm[true, predicted]
        # Per-IMAGE records. The counts say 19 F-16s were lost; they cannot say WHICH 19, nor
        # whether the model lost them by a hair or by a mile. Both questions are answerable --
        # the val loader is shuffle=False over a known index list, so position i in this list is
        # val_names[i]. Costs nothing: these numbers are already computed for the argmax.
        per_image = []
        for batch in loader:
            x, y = batch[0], batch[1]  # train loader yields (x, y, sample_weight); val (x, y)
            p = self.model.predict_on_batch(x)
            # With the auxiliary head the model has TWO outputs and this returns a list; the class
            # softmax is the first. Without the guard the argmax would silently run over the wrong
            # tensor and every per-class number would be garbage.
            if isinstance(p, (list, tuple)):
                p = p[0]
            p = np.asarray(p, dtype=np.float64)
            yh = np.argmax(p, axis=1)
            # y is (class, class) when dual-target; either element is the same integer label.
            if isinstance(y, (list, tuple)):
                y = y[0]
            yt = keras.ops.convert_to_numpy(y).astype(int).ravel()
            ce = -np.log(np.clip(p[np.arange(len(yt)), yt], 1e-12, 1.0))  # CE of the TRUE class
            np.add.at(cm, (yt, yh), 1)            # every image lands in exactly one cell
            rows_ = np.arange(len(yt))
            for i in rows_:
                # The FULL softmax row is carried, not just p_true/p_pred. Two numbers are enough to
                # ask "was it right, and by how much"; they are not enough to AVERAGE two models.
                # Ensembling is done offline from these CSVs, so the whole distribution has to survive.
                per_image.append((int(yt[i]), int(yh[i]),
                                  float(p[i, yt[i]]), float(p[i, yh[i]]), p[i].copy()))
            for c in range(n):
                m = (yt == c)
                actual[c] += int(m.sum())
                pred[c] += int((yh == c).sum())
                corr[c] += int((m & (yh == c)).sum())
                loss_sum[c] += float(ce[m].sum())
        mean_loss = np.divide(loss_sum, actual, out=np.zeros(n), where=actual > 0)
        return actual, pred, corr, mean_loss, cm, per_image

    def on_epoch_end(self, epoch, logs=None):
        # THE END-OF-EPOCH PAUSE lives here: two clean-inference passes (val AND the bigger train
        # loader) run every epoch. At 512px over ~1400 images that is ~25s/epoch -- negligible on a
        # 2-fold sweep, but it dominates a 4-fold run's wall clock. JET_PCS_STRIDE>1 runs these
        # passes every Nth epoch instead. It does NOT affect the CV number or model selection: both
        # val_loss (for restore_best_weights) and the final accuracy come from Keras's own
        # validation / model.evaluate(), not from here -- only the per-epoch diagnostic panels and
        # the per-class CSV refresh less often. Default 1 = every epoch (unchanged).
        stride = int(os.environ.get("JET_PCS_STRIDE", "1"))
        if stride > 1 and (epoch + 1) % stride != 0:
            return
        va, vp, vc, vl, vcm, val_imgs = self._counts(self.val_loader)
        ta, tp, tc, tl, _, _ = self._counts(self.train_loader)
        self._flush_val_predictions(epoch + 1, val_imgs)

        # Select the CLASSIFIER head by name. With the auxiliary head attached, "the last Dense
        # layer" may well be `attrs`, and we would silently be reporting the attribute head's
        # weights as if they were the class detectors.
        dense = [l for l in self.model.layers if isinstance(l, layers.Dense)]
        out = next((l for l in dense if l.name == "class"), dense[-1])
        kernel = keras.ops.convert_to_numpy(out.kernel)          # (128, n_classes)
        bias = keras.ops.convert_to_numpy(out.bias)              # (n_classes,)
        cur = np.vstack([kernel, bias[None, :]])                 # column c == class c's row
        deltas = (np.linalg.norm(cur - self._prev, axis=0) if self._prev is not None
                  else np.zeros(len(self.classes)))
        self._prev = cur
        # The live GUI plots these every run and then discards them, so a "the bias curves look
        # different this time" observation could never be checked -- no previous run had kept them.
        # They cost nothing to store: kernel and bias are already in hand for the delta above.
        w_norm = np.linalg.norm(kernel, axis=0)                  # ||w_c|| per class

        for c, name in enumerate(self.classes):
            # This class's row of the val confusion matrix: what its images were predicted AS.
            # Stored as JSON so the row count stays 8/epoch instead of 64. Correct predictions are
            # included (the diagonal) so a row is self-contained and sums to val_actual.
            confusion = {self.classes[j]: int(vcm[c, j]) for j in range(len(self.classes))
                         if vcm[c, j] > 0}
            self.rows.append(dict(
                epoch=epoch + 1, aircraft_class=name,
                val_actual=int(va[c]), val_predicted=int(vp[c]), val_correct=int(vc[c]),
                train_actual=int(ta[c]), train_predicted=int(tp[c]), train_correct=int(tc[c]),
                train_loss=float(tl[c]), val_loss=float(vl[c]),
                weight_delta=float(deltas[c]),
                val_confusion=json.dumps(confusion),
                output_bias=float(bias[c]),
                output_weight_norm=float(w_norm[c]),
            ))
        self._flush_live_csv(len(self.classes))

    def _flush_val_predictions(self, epoch, per_image):
        """One row per validation IMAGE per epoch: filename, truth, prediction, the probability on
        each, and THE FULL SOFTMAX (one p_<CLASS> column per class).

        p_true vs p_pred is the MARGIN -- it separates 'lost by a hair' (a boundary/calibration
        problem) from 'lost by a mile' (a feature problem). Counts alone cannot tell those apart.

        The full softmax is here so that ENSEMBLING costs no GPU time. Two models trained on the
        same fold fail on largely DIFFERENT images (measured: only 33 of ~60 fold-1 errors are
        shared, so a 2-model oracle scores 0.910 against 0.842 for one model). Averaging their
        probability vectors is the way to cash that in -- and with the distributions on disk it is
        an offline join over CSVs, not another training run. Every extra backbone or seed becomes
        one k-fold run, after which any combination of models can be scored for free.
        """
        if not self.val_pred_csv or not self.val_names:
            return
        if len(per_image) != len(self.val_names):
            return   # ordering assumption broken (loader shuffled?) -- write nothing rather than lie
        try:
            new = not self.val_pred_csv.exists()
            with self.val_pred_csv.open("a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["fold", "epoch", "filename", "true", "pred",
                                "p_true", "p_pred", "margin"]
                               + [f"p_{c}" for c in self.classes])
                for (fn, _), rec in zip(self.val_names, per_image):
                    yt, yh, pt, pp = rec[0], rec[1], rec[2], rec[3]
                    probs = rec[4] if len(rec) > 4 else []
                    w.writerow([self.fold, epoch, fn, self.classes[yt], self.classes[yh],
                                f"{pt:.4f}", f"{pp:.4f}", f"{pp - pt:.4f}"]
                               + [f"{v:.5f}" for v in probs])
        except Exception:
            pass

    def _flush_live_csv(self, n):
        """Append this epoch's 8 class rows. Best-effort: a failed write must never kill a run."""
        if not self.live_csv:
            return
        latest = self.rows[-n:]
        try:
            new = not self._csv_header_written and not self.live_csv.exists()
            with self.live_csv.open("a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["fold"] + list(latest[0].keys()))
                if new:
                    w.writeheader()
                for r in latest:
                    w.writerow({"fold": self.fold, **r})
            self._csv_header_written = True
        except Exception:
            pass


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
                   show: bool = True, balance: bool = True, aux: bool = False):
    """Stratified k-fold CV on the whole dataset (train+val pooled), ALL images kept.

    folds=4 -> ~25% of images validated per fold; folds=3 -> ~33%. When folds is None it is
    chosen automatically from the image count (whichever divides more evenly). Each fold trains
    a fresh model through BOTH phases (head, then fine-tune the top backbone layers) -- matching
    the shipped model -- and validates on its held-out slice, giving a mean +/- std accuracy.
    balance=True reweights the loss by inverse class frequency (dynamic balancing, no images
    dropped); the class weights are recomputed per fold from that fold's training split.
    """
    # Reproducible weight init + augmentation across runs, so an optimizer A/B differs ONLY by the
    # optimizer. The fold SPLITS are already fixed by StratifiedKFold(random_state=SEED); this pins
    # the head initialization and augmentation draws too, making the comparison truly paired.
    #
    # JET_SEED overrides ONLY this (init + augmentation), never the fold split -- that stays on
    # SEED so every seed sees the identical val images. That separation is the whole point: re-run
    # a config under two JET_SEEDs and the spread between them is the NOISE FLOOR of this setup,
    # measured against the same folds the optimizer A/Bs were measured against. Without it, a seed
    # change would also reshuffle the folds and you could not tell trajectory noise from split luck.
    keras.utils.set_random_seed(int(os.environ.get("JET_SEED", SEED)))
    train_base = datasets.ImageFolder(DATA_DIR / "train", transform=transform,
                                      target_transform=int_target, loader=jet_loader)
    val_base = datasets.ImageFolder(DATA_DIR / "val", transform=transform,
                                    target_transform=int_target, loader=jet_loader)
    classes = train_base.classes
    # (filename, class) per pooled index, in ConcatDataset order (train samples then val) so it
    # lines up with the fold indices below -- used to record each fold's train/val membership.
    pooled_names = [(os.path.basename(p), classes[c]) for p, c in (train_base.samples + val_base.samples)]
    pooled_paths = [p for p, _ in (train_base.samples + val_base.samples)]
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
          f"out per fold{', loss reweighted by class frequency' if balance else ''}:")
    # Record the whole config IN THE LOG. Runs that differ only by an env var are indistinguishable
    # after the fact otherwise, and that is exactly how a paired A/B gets ruined. Ensemble members
    # in particular differ ONLY by these knobs.
    print(f"preprocessing: {'CROP-TO-JET (JET_CROP=1)' if JET_CROP else 'letterbox (baseline)'}"
          f" @ {IMG_SIZE}px")
    print(f"config: backbone={backbone} batch={BATCH_SIZE} unfreeze_top={BACKBONE_UNFREEZE} "
          f"head_epochs(cap)={HEAD_EPOCHS} head_lr={os.environ.get('JET_HEAD_LR', '1e-3')} "
          f"ft_lr={FINETUNE_LR} optimizer={os.environ.get('JET_OPT', 'adam').lower()} "
          f"wd={os.environ.get('JET_WD', '1e-4')}\n")

    head_epochs = 2 if quick else HEAD_EPOCHS
    ft_epochs = 2 if quick else 100  # match the shipped model's cap so CV reflects the real run

    # GROUPED CV. A plain StratifiedKFold splits on IMAGES and has no idea which PHOTOGRAPH an
    # image came from -- so a crop of a photo can train while its sibling crop is validated, and a
    # re-scraped duplicate can sit on both sides at once. Both were measured here, not theorised:
    # 60 source photos supply up to 12 crops each, and 27 clusters of byte-different/perceptually
    # identical re-scrapes exist (several as .jpg in train and .webp in val). 218 of 1449 images
    # (15%) belong to a multi-image group, so the effective sample size is ~1318 photographs, not
    # 1449 images. Validating a photo the model already memorised inflates the score.
    #
    # StratifiedGroupKFold keeps every crop and copy of one photograph inside a single fold, which
    # is what makes the number mean "generalises to an unseen photo" instead of "recognises this
    # photo". JET_GROUP_CV=0 restores the old image-level split to reproduce the earlier (leaky)
    # baselines for comparison -- it is not the honest setting.
    group_cv = os.environ.get("JET_GROUP_CV", "1") == "1"
    if group_cv:
        gmap = group_ids(pooled_paths, build_index(DATA_DIR, cache_path=HERE / "dhash_cache.csv"))
        groups = np.array([gmap[str(Path(p).resolve())] for p in pooled_paths])
        n_groups = len(set(groups.tolist()))
        print(f"grouped CV: {len(targets)} images -> {n_groups} independent photographs "
              f"({len(targets) - n_groups} are crops/duplicates of another)")
        skf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=SEED)
        split_iter = skf.split(np.zeros(len(targets)), targets, groups=groups)
    else:
        print("UNGROUPED CV (JET_GROUP_CV=0): sibling crops/duplicates may span folds -- "
              "the score is optimistic.")
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
        split_iter = skf.split(np.zeros(len(targets)), targets)
    accuracies, losses, epochs_each, reports = [], [], [], []
    reset_kfold()  # wipe any previous CV record; this run is re-persisted fold-by-fold below
    # Live per-fold curves so you can watch CV progress. save_path=None so cross-validation
    # doesn't clobber the shipped model's multiclass_curves.png.
    live = (LivePlotCallback(save_path=None, affinity=HW["plot_affinity"], class_names=classes)
            if (show and LivePlotCallback) else None)
    for fold, (tr_i, va_i) in enumerate(split_iter, start=1):
        cw = class_weights(targets[tr_i], len(classes)) if balance else None
        train_loader = _cached_loader(cache, tr_i.tolist(), shuffle=True, class_weight=cw,
                                     dual_target=bool(aux))
        val_loader = _cached_loader(cache, va_i.tolist(), shuffle=False, dual_target=bool(aux))

        model = get_model(num_classes=len(classes), backbone=backbone,
                          aux_classes=classes if aux else None)  # fresh weights each fold
        pre = _param_snapshot(model)  # head at init, before this run

        # Phase 1: train the head on frozen features.
        if live:
            live.new_fold(fold, folds)
        live_csv = HERE / "live_class_stats.csv"
        val_pred_csv = HERE / "live_val_predictions.csv"
        if fold == 1:
            for f_ in (live_csv, val_pred_csv):
                if f_.exists():
                    f_.unlink()        # fresh files per RUN, appended across folds
        # va_i is the val loader's index list and the loader is shuffle=False, so position i in
        # a prediction batch is pooled_names[va_i[i]]. That is the whole filename mapping.
        perclass = PerClassStats(train_loader, val_loader, classes,
                                 live_csv=live_csv, fold=fold,
                                 val_names=[pooled_names[int(i)] for i in va_i],
                                 val_pred_csv=val_pred_csv)
        if live:
            # One LivePlotCallback spans all folds but PerClassStats is rebuilt per fold, so
            # rebind it -- otherwise the diagnostic panels would keep plotting fold 1's stats.
            live.perclass = perclass
        es1 = keras.callbacks.EarlyStopping(monitor="val_loss", patience=HEAD_PATIENCE,
                                            restore_best_weights=True)
        h1 = model.fit(train_loader, validation_data=val_loader, epochs=head_epochs,
                       callbacks=[_NormalizeAuxMetrics(), es1, perclass]
                                 + ([live] if live else []), verbose=1)
        # Phase 2: fine-tune the top backbone layers -- exactly what the real model does,
        # so this CV estimate reflects the shipped model, not a head-only proxy.
        enable_finetuning(model)
        if live:
            live.mark_phase()
        start = len(h1.history["loss"])
        es2 = keras.callbacks.EarlyStopping(monitor="val_loss", patience=FINETUNE_PATIENCE,
                                            restore_best_weights=True)
        h2 = model.fit(train_loader, validation_data=val_loader,
                       initial_epoch=start, epochs=start + ft_epochs,
                       callbacks=[_NormalizeAuxMetrics(), es2, perclass]
                                 + ([live] if live else []), verbose=1)
        post = _param_snapshot(model)  # head after fine-tune (best epoch restored)

        head_e, ft_e = len(h1.history["loss"]), len(h2.history["loss"])
        epochs_run = head_e + ft_e
        seen = len(tr_i) * epochs_run  # augmented views the model actually trained on
        rep = _weight_bias_report(pre, post)
        ev = model.evaluate(val_loader, verbose=0, return_dict=True)
        # By NAME, never by position. With two heads the order is [total, class_loss,
        # attrs_loss, class_accuracy] and any positional guess silently mixes up a loss with an
        # accuracy. Record the CLASS loss, not the weighted total -- the baseline recorded class
        # loss, and comparing a total against it would be comparing different quantities.
        loss = ev.get("class_loss", ev.get("loss"))
        acc = ev.get("class_accuracy", ev.get("accuracy"))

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

        # Free this fold's model BEFORE the next one is built. Python evaluates the right-hand
        # side of `model = get_model(...)` while the old model is still referenced, so without
        # this the card briefly holds two full models plus both Adam states: measured peak was
        # 7878 MB of 8188 (96%) at fold boundaries, against a ~5.3 GB steady state. That is a
        # 310 MB margin, and an OOM three folds in costs the whole run.
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    accuracies, losses = np.array(accuracies), np.array(losses)
    mean_epochs = float(np.mean(epochs_each))
    w_delta = float(np.mean([r["w_delta"] for r in reports]))
    b_delta = float(np.mean([r["b_delta"] for r in reports]))
    print(f"\nCV over {folds} folds: acc {accuracies.mean():.3f} +/- {accuracies.std():.3f}  |  "
          f"loss {losses.mean():.3f} +/- {losses.std():.3f}")
    print(f"Averaged per run: {mean_epochs:.1f} epochs   "
          f"avg |change| weights {w_delta:.4f} / biases {b_delta:.4f}")
    # plot_kfold ends in a BLOCKING plt.show(), so an unattended sweep would stall here forever
    # waiting on a window nobody is there to close (this is what silently killed an overnight
    # optimizer sweep after run 4). Two separate controls, because they are separate concerns:
    #   --no-show      -> kill the live dashboard too (show=False)
    #   JET_NOBLOCK=1  -> KEEP the live dashboard, but never block on the final summary window
    # The PNG is written either way, so a batch run loses nothing but the popup.
    no_block = os.environ.get("JET_NOBLOCK", "0") == "1"
    plot_kfold(accuracies, save_path=str(HERE / "kfold_results.png"),
               show=show and not no_block)
    return accuracies, losses


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the multi-class aircraft identifier.")
    parser.add_argument("--quick", action="store_true", help="smoke test: 2 head + 2 fine-tune epochs")
    parser.add_argument("--no-balance", action="store_true",
                        help="train unweighted (default: keep all images and reweight the loss by "
                             "inverse class frequency -- dynamic balancing)")
    parser.add_argument("--no-show", action="store_true",
                        help="don't open the live training-curves window (still saves the PNG)")
    parser.add_argument("--attrs", action="store_true",
                        help="add the auxiliary structural head (fuselage width / wing / cant / "
                             "engines / tails / shape). Labels are looked up from the class, so no "
                             "image is relabelled: it adds PRESSURE, not data. Targets the fact that "
                             "64%% of the model's errors break fuselage width while only ~10%% break "
                             "engine or tail count -- it can already count, it just does not look at "
                             "the silhouette")
    parser.add_argument("--reshuffle", action="store_true",
                        help="ignore the curated data/train|val split: pool every image and draw a "
                             "fresh stratified 82/18 split. The on-disk val set is hand-picked "
                             "clean planforms, so it is EASIER than reality and flatters the score; "
                             "this trades that curation for an honest number, and still saves a model")
    parser.add_argument("--kfold", action="store_true",
                        help="run stratified k-fold cross-validation instead of a single-split train")
    parser.add_argument("--folds", type=int, default=None, choices=(2, 3, 4),
                        help="force folds for --kfold: 4 = 25%% held out, 3 = 33%%, 2 = 50%% "
                             "(2 is a fast directional A/B -- half the data trains each fold, so "
                             "absolute scores drop; default: auto-pick what divides more evenly)")
    parser.add_argument("--backbone", default=DEFAULT_BACKBONE, choices=sorted(BACKBONES),
                        help=f"ImageNet feature extractor (default {DEFAULT_BACKBONE})")
    parser.add_argument("--model-out", default=None,
                        help="save the trained model here instead of the default "
                             "aircraft_classifier.keras -- lets the ensemble give each backbone its "
                             "own file (train_ensemble.py uses this). No effect on --kfold.")
    args = parser.parse_args(argv)

    # BEFORE any loader or model is built: batch and unfreeze depth depend on WHICH backbone.
    configure_for_backbone(args.backbone)

    print(hardware.summary(HW))   # printed here (not at import) so it runs once, not per worker
    # hardware.summary() reports the raw VRAM tier, which is NOT what we train at -- the per-backbone
    # cap does. Say so, or the log claims "batch 48" for every run that actually used 32.
    if BATCH_SIZE != HW["batch_size"]:
        print(f"  batch capped: {HW['batch_size']} (VRAM tier) -> {BATCH_SIZE} actually used "
              f"at IMG_SIZE {IMG_SIZE} on {args.backbone}")

    if not (DATA_DIR / "train").exists():
        print("No data/ found. Build it first:  python prepare_dataset.py")
        return

    if args.kfold:
        cross_validate(folds=args.folds, quick=args.quick, backbone=args.backbone, aux=args.attrs,
                       show=not args.no_show, balance=not args.no_balance)
        return

    train_loader, val_loader = load_datasets(balance=not args.no_balance, reshuffle=args.reshuffle,
                                             dual_target=args.attrs)
    # Class names in index order, saved so the identifier can label predictions.
    classes = datasets.ImageFolder(DATA_DIR / "train").classes
    CLASSES_PATH.write_text(json.dumps(classes), encoding="utf-8")

    print(f"Backbone: {args.backbone}  (phase 1: head on frozen features, "
          f"phase 2: fine-tune top {BACKBONE_UNFREEZE} backbone layers)")
    model = get_model(num_classes=len(classes), backbone=args.backbone,
                      aux_classes=classes if args.attrs else None)

    # One live-plot instance spans both phases so the curve is continuous (with a
    # "fine-tune" boundary line). EarlyStopping is fresh per phase.
    live = (None if args.no_show else
            LivePlotCallback(save_path=str(HERE / "multiclass_curves.png"),
                             affinity=HW["plot_affinity"], class_names=classes))
    # 40 -> 80. Same reasoning that raised ft_epochs, applied a phase too late: the cap must never
    # be what ends a phase -- EarlyStopping should be. At 224 and 288 the head converged on its own
    # (17-34 epochs, patience fired). At 320 it ran all 40 and its BEST val_loss was epoch 39, so
    # it was still improving when the ceiling cut it off, and phase 2 inherited an unconverged head.
    # Richer features give the classifier more to extract (the 288 head plateaued near 0.50 val acc,
    # the 320 head was still climbing past 0.62), so higher resolution needs a longer warm-up.
    head_epochs = 2 if args.quick else HEAD_EPOCHS
    ft_epochs = 2 if args.quick else 100  # raised from 40: let EarlyStopping stop it, not the cap

    # Per-class prediction-vs-actual on both splits, spanning both phases (one instance, so the
    # epoch numbering is continuous). Pure reporting; costs one forward pass per split per epoch.
    live_csv = HERE / "live_class_stats.csv"
    if live_csv.exists():
        live_csv.unlink()
    perclass = PerClassStats(train_loader, val_loader, classes, live_csv=live_csv)
    if live:
        live.perclass = perclass

    def phase_callbacks(patience: int):
        cb = [_NormalizeAuxMetrics(),
              keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                            restore_best_weights=True),
              perclass]
        if live:
            cb.insert(0, live)
        return cb

    print("\nPhase 1/2 -- training the classifier head (backbone frozen):")
    h1 = model.fit(train_loader, validation_data=val_loader, epochs=head_epochs,
                   callbacks=phase_callbacks(HEAD_PATIENCE))

    n_trainable = enable_finetuning(model)
    if live:
        live.mark_phase()  # draw the head -> fine-tune boundary on the live curve
    print(f"\nPhase 2/2 -- fine-tuning the top {BACKBONE_UNFREEZE} backbone layers "
          f"({n_trainable:,} trainable params) at LR {FINETUNE_LR:g}:")
    start = len(h1.history["loss"])  # continue epoch numbering for a seamless curve/log
    h2 = model.fit(train_loader, validation_data=val_loader, initial_epoch=start,
                   epochs=start + ft_epochs, callbacks=phase_callbacks(FINETUNE_PATIENCE))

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

    # The auxiliary head is scaffolding for TRAINING only. Save an inference model with just the
    # classifier output, or evaluate.py / identify.py / search_agent -- all of which expect one
    # 8-way softmax -- would get a 2-element list back and break.
    to_save = keras.Model(model.inputs, model.outputs[0]) if len(model.outputs) > 1 else model
    out_path = Path(args.model_out) if args.model_out else MODEL_PATH
    to_save.save(out_path)
    print(f"\nSaved model to {out_path.name} and classes to {CLASSES_PATH.name}  "
          f"({len(h1.history['loss'])} head + {len(h2.history['loss'])} fine-tune epochs)")
    print("Identify a jet with:  python identify.py path/to/jet.jpg")


if __name__ == "__main__":
    main()
