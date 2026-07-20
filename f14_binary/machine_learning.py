"""
machine_learning.py -- the original binary "is it an F-14?" classifier.

This is the earlier version of the project, kept here in f14_binary/ for reference
and still fully runnable. The main project (parent folder) is now the multi-class
aircraft identifier. Shared preprocessing / augmentation / balancing / logging are
imported from the parent's common.py.

    python machine_learning.py            # train F-14-vs-Other, saves f14_classifier.keras
    python machine_learning.py            # (call main(cross_val=True) for k-fold CV)
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")

# Make the parent (main) project's shared modules importable from this subfolder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import keras
import matplotlib.pyplot as plt
import numpy as np
from keras import layers
from torch.utils.data import DataLoader, Subset, ConcatDataset
from torchvision import datasets
from sklearn.model_selection import StratifiedKFold

from common import (BATCH_SIZE, SEED, make_transform, augmentation_layers,
                    balanced_indices, DBLogger)
from visualize import LivePlotCallback

HERE = Path(__file__).parent
DATA_DIR = HERE / "data"

# Pinned, NOT inherited from common.IMG_SIZE. f14_classifier.keras is a saved model whose input
# shape is fixed at the resolution it was trained on; if this followed the main project's
# IMG_SIZE, bumping that would feed the existing checkpoint the wrong shape at inference.
# Retraining this model at a new size means changing this constant and rebuilding the .keras.
IMG_SIZE = 224
transform = make_transform(IMG_SIZE)


def target_transform(label: int) -> np.float32:
    return np.float32(label)  # binary sigmoid label


def load_datasets(batch_size: int = BATCH_SIZE, balance: bool = True):
    train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=transform, target_transform=target_transform)
    val_ds = datasets.ImageFolder(DATA_DIR / "val", transform=transform, target_transform=target_transform)
    print("Class-to-index mapping:", train_ds.class_to_idx)

    if balance:
        print("Balancing classes for training:")
        train_ds = Subset(train_ds, balanced_indices(train_ds))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def load_full_dataset():
    """Pool train+val into a single dataset so k-fold can resplit across all images."""
    train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=transform, target_transform=target_transform)
    val_ds = datasets.ImageFolder(DATA_DIR / "val", transform=transform, target_transform=target_transform)
    print("Class-to-index mapping:", train_ds.class_to_idx)
    full = ConcatDataset([train_ds, val_ds])
    targets = np.array(train_ds.targets + val_ds.targets)
    return full, targets


def get_model(augment: bool = True):
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = inputs
    if augment:
        for layer in augmentation_layers():
            x = layer(x)
    x = layers.Rescaling(scale=1 / 127.5, offset=-1)(x)

    base = keras.applications.MobileNetV2(
        include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3), pooling="avg"
    )
    base.trainable = False
    x = base(x, training=False)

    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)  # P(F-14)

    model = keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def cross_validate(n_splits=5, quick=False):
    """Stratified k-fold CV -- a meaningful mean +/- std on a small dataset."""
    full, targets = load_full_dataset()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

    accuracies, losses = [], []
    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(targets)), targets), start=1):
        train_loader = DataLoader(Subset(full, train_idx), batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(Subset(full, val_idx), batch_size=BATCH_SIZE, shuffle=False)

        model = get_model()  # fresh weights each fold
        early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
        model.fit(train_loader, validation_data=val_loader,
                  epochs=3 if quick else 25, callbacks=[early_stop], verbose=0)

        loss, acc = model.evaluate(val_loader, verbose=0)
        print(f"Fold {fold}/{n_splits}: val_loss={loss:.4f}  val_acc={acc:.4f}")
        accuracies.append(acc)
        losses.append(loss)

    accuracies, losses = np.array(accuracies), np.array(losses)
    print(f"\nCV over {n_splits} folds: acc {accuracies.mean():.4f} +/- {accuracies.std():.4f}  |  "
          f"loss {losses.mean():.4f} +/- {losses.std():.4f}")
    return accuracies, losses


def main(show=False, quick=False, cross_val=False, n_splits=5):
    if cross_val:
        return cross_validate(n_splits=n_splits, quick=quick)

    train_loader, val_loader = load_datasets()
    model = get_model()

    early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    live_plot = LivePlotCallback(save_path=str(HERE / "training_curves.png"))
    csv_logger = keras.callbacks.CSVLogger(str(HERE / "training_log.csv"))
    db_logger = DBLogger()

    history = model.fit(
        train_loader,
        validation_data=val_loader,
        epochs=3 if quick else 25,
        callbacks=[early_stop, live_plot, csv_logger, db_logger],
    )

    model.save(HERE / "f14_classifier.keras")
    print(f"Saved model to {HERE / 'f14_classifier.keras'}")

    if show:
        plt.plot(history.history["loss"], label="train_loss")
        plt.plot(history.history["val_loss"], label="val_loss")
        plt.xlabel("epoch")
        plt.legend()
        plt.title("F14 classifier training")
        plt.show()

    return history


if __name__ == "__main__":
    main()
