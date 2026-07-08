# Project Brief — Military Aircraft Identifier (facts for the Module 5 charter)

Background for drafting `charter.md`. This describes the project I intend to build.

## One-line summary
A model that looks at a photo of a military aircraft and identifies **which of 8
U.S. aircraft** it is.

## Cohort
**Image** (image classification).

## What it will do
- Input: a single photo containing a military aircraft.
- Output: the predicted aircraft type (with the top few runner-up guesses).
- 8 classes: **F-4, F-14, F-15, F-16, F/A-18, F-22, F-35, A-10**.

## Why it's non-trivial (known challenge)
Several of these aircraft look alike from certain angles — F-14 vs. F-15 (both
twin-tail), F-15 vs. F/A-18 in silhouette, F-16 vs. F-35 at distance. The A-10 is
the easy one. This is a real multi-class visual-similarity problem, which is why
plain accuracy alone won't tell the whole story (see "good enough").

## Planned model / tools
- **Keras 3 on the PyTorch backend**, Python virtual environment.
- **Transfer learning:** a pretrained CNN backbone (e.g. MobileNetV2, frozen) +
  a small trainable classification head; softmax over the 8 classes.
- Images resized to a fixed input (e.g. 224×224) with light data augmentation
  (flips, small rotations/zoom) on the training set only.
- Trained locally on a GPU.

## Planned data
- **Primary source:** Hugging Face — search for existing labeled military-aircraft
  image datasets before assuming I need to build one from scratch. Check
  per-class coverage and **class balance** early (uneven counts, e.g. lots of
  F-16 and few F-4, would bias the model).
- **Supplemental collection (later phase):** a search agent that pulls a
  user-specified number of images — either N per aircraft or N total spread
  evenly across the 8 classes — to fill in thin classes.
- **Data quality is a first-class concern:** scraped images are often mislabeled
  (wrong variant, foreign operators, model kits/toys, two jets in one frame), so
  every collected image passes a **human approval step** before entering the
  dataset. Nothing scraped is trusted on the agent's word alone.

## Planned "active-learning" loop (later phase — see scope split)
1. Train the classifier on the current dataset.
2. Show the model a candidate image; it predicts a label + confidence.
3. **The user approves or corrects** the label.
4. The approved image + its verified label is written to a **SQLAlchemy database**.
5. After a **batch** of approvals (not after every single image), retrain — and repeat.

Two reasons for the human-in-the-loop approval step:
- **Track the model's progression** — watch accuracy/confusion improve as the
  dataset grows (good material for the final reflection/demo).
- **Guarantee image quality and correct labels** — keeps the dataset honest and
  the whole pipeline trustworthy.

## Evaluation (how "good" will be measured)
- **Metric:** classification **accuracy**, but read alongside a **confusion
  matrix** — because a model could score decently by nailing the easy classes
  (A-10) while never telling F-14 from F-15. Per-class performance matters.
- **Protocol:** held-out **train/validation split** (80/20); optionally k-fold
  cross-validation for a more stable estimate on a small dataset.
- **Baseline to beat:** random chance for 8 classes = **12.5%**; also beat a
  naive "always guess the most common class" baseline.
- **Target threshold ("good enough"), two-tier:**
  - **Floor (Module 6 walking skeleton):** the classifier runs end-to-end and
    **beats the baselines** — clearly above 12.5% chance and above the
    most-common-class guess.
  - **Stretch (Module 7 "make it good"):** **validation accuracy ≥ 85%**, with no
    single class collapsing to chance in the confusion matrix (so the score isn't
    carried by the easy classes like the A-10 alone).

## Scope split (project timeline)
- **Module 6 walking skeleton (make it run, badly, end-to-end):** train the
  classifier **once** on a fixed Hugging Face dataset and evaluate it (accuracy +
  confusion matrix). One clean path from data → model → metric.
- **Module 7 (make it good):** add the search agent + human-in-the-loop approval +
  SQLAlchemy database + batched retraining loop; improve accuracy and class balance.

## What I'm NOT doing (scope guard candidates)
- **Object detection / bounding boxes / real-time video** — this is single-image
  *classification*, not detection.
- **Variant/paint-scheme/sub-model recognition** — just the 8 top-level types.
- **Deployment / web app / phone app** — runs locally.

## Team
- **Solo.**
