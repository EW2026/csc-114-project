"""ConvNeXt-Tiny: the VRAM-vs-CAPACITY tradeoff table. MEASURED, not extrapolated.

The formula in train.py (VRAM ~= 1367 + 1213*batch*pixels/1e6) is fitted on EfficientNetV2B0 and
does NOT transfer to a backbone with 4.7x the parameters and much larger activation maps. Guessing
with a decimal point on it is still guessing.

Sweeps TWO axes, because they trade against each other:
  UNFREEZE -- how many top layers are trainable. More trainable params = more optimizer state (Adam
              keeps 2 moments per param) AND more stored activations for the backward pass.
  BATCH    -- dominates activation memory.

For each cell: peak VRAM, and the TRAINABLE PARAMETER COUNT, which is the number that actually
matters for the overfitting question. EfficientNetV2B0 @ unfreeze=120 trains 4.45M params -- that is
the incumbent's plasticity and the thing to compare against.

RUN ONLY WHEN THE GPU IS FREE.
"""
import os
os.environ.setdefault("KERAS_BACKEND", "torch")
import gc
import numpy as np
import torch
import keras

IMG = int(os.environ.get("JET_IMG_SIZE", "320"))
TOTAL = torch.cuda.get_device_properties(0).total_memory / 1e6
BUDGET = TOTAL * 0.78          # a display shares this card; do not fill it to the brim
print(f"GPU {torch.cuda.get_device_name(0)}   {TOTAL:.0f} MB total, budget {BUDGET:.0f} MB")
print(f"convnext_tiny @ {IMG}px\n")

# the incumbent, for reference
eff = keras.applications.EfficientNetV2B0(include_top=False, weights=None,
                                          input_shape=(IMG, IMG, 3))
eff_trainable = sum(l.count_params() for l in eff.layers[-120:])
print(f"reference: efficientnetv2b0 unfreeze=120 -> {eff_trainable/1e6:.2f}M trainable params")
del eff
gc.collect(); torch.cuda.empty_cache()


def build(unfreeze):
    base = keras.applications.ConvNeXtTiny(include_top=False, weights="imagenet",
                                           input_shape=(IMG, IMG, 3))
    base.trainable = False
    for layer in base.layers[-unfreeze:]:
        layer.trainable = True
    inp = keras.Input((IMG, IMG, 3))
    x = keras.layers.GlobalAveragePooling2D()(base(inp))
    x = keras.layers.Dropout(0.3)(x)
    m = keras.Model(inp, keras.layers.Dense(8, activation="softmax")(x))
    m.compile(optimizer=keras.optimizers.Adam(1e-4),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    trainable = sum(int(np.prod(w.shape)) for w in m.trainable_weights)
    return m, trainable


UNFREEZE = [10, 20, 30, 50]
BATCH = [8, 12, 16, 24, 32]
print(f"\n{'unfreeze':>9}{'trainable':>11}{'vs eff':>8}" + "".join(f"{f'b={b}':>9}" for b in BATCH))
print("-" * (28 + 9 * len(BATCH)))
best = {}
for uf in UNFREEZE:
    line, fits = "", []
    trainable = None
    for b in BATCH:
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            m, trainable = build(uf)
            x = np.random.uniform(0, 255, (b, IMG, IMG, 3)).astype("float32")
            y = np.random.randint(0, 8, (b,)).astype("int64")
            m.train_on_batch(x, y)
            m.train_on_batch(x, y)      # 2nd step: Adam moments are now allocated
            peak = torch.cuda.max_memory_allocated() / 1e6
            if peak < BUDGET:
                line += f"{peak:>9.0f}"
                fits.append(b)
            else:
                line += f"{'OVER':>9}"
            del m; gc.collect(); torch.cuda.empty_cache()
        except torch.OutOfMemoryError:
            line += f"{'OOM':>9}"
            gc.collect(); torch.cuda.empty_cache()
        except Exception as exc:
            line += f"{'ERR':>9}"
            print(f"\n   {type(exc).__name__}: {str(exc)[:70]}")
            gc.collect(); torch.cuda.empty_cache()
    ratio = trainable / eff_trainable if trainable else 0
    print(f"{uf:>9}{trainable/1e6:>10.2f}M{ratio:>7.1f}x{line}")
    if fits:
        best[uf] = max(fits)

print("\nLARGEST SAFE BATCH PER UNFREEZE DEPTH")
for uf, b in best.items():
    m, tr = build(uf)
    del m; gc.collect(); torch.cuda.empty_cache()
    print(f"  unfreeze={uf:<3} ({tr/1e6:.2f}M trainable, {tr/eff_trainable:.1f}x efficientnet)"
          f"  ->  JET_BATCH={b}")

print("""
HOW TO READ THIS
  The batch that fits is a CONSTRAINT, not the goal. The goal is the trainable-parameter column.
  EfficientNet trains 4.45M params and already MEMORISES the training set (train 0.974 / val 0.777,
  a 20-point gap). A model in that regime is not short of capacity, so 3x the parameters usually
  just widens the gap. The reason to run convnext anyway is DIFFERENT features, not MORE of them --
  and different features are what make it a good ensemble partner.

  Note also: a smaller batch changes gradient noise, which is itself a regularizer. So a convnext
  run at batch 12 is NOT a clean single-variable comparison against efficientnet at 32. Read it as
  'is this a good ensemble member', not 'is convnext better'.
""")
