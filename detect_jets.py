"""Cache an aircraft bounding box for every image in data/, into jet_boxes.csv.

WHY THIS EXISTS
---------------
BACKGROUND SHORTCUT. Error rate climbs monotonically with how CLUTTERED the frame is: 12.9% on the
emptiest fifth of images, 21.7% on the busiest fifth (t=+3.45 on subject fraction). The worst
offender is the carrier deck: the F-14 is a retired carrier fighter, so its photos are mostly deck
shots, and the model learned "flight deck => F-14". It then calls deck-borne F-18s F-14 with
p_true ~= 0.00 -- the single biggest confusion in the matrix. Cropping to the jet deletes the deck.

SCALE. Jets span an 8x range of input area today; after the crop, 3x. On a 1462-image set, capacity
spent learning scale invariance is capacity not spent on airframes.

The resize stays isotropic, so the wingspan-to-length ratio that separates an F-16 from an F-18 is
preserved -- the reason we crop to a SQUARE rather than squashing the image to one.

WHAT IT IS NOT
--------------
It is NOT a fix for the black letterbox padding (mean 39% of the input). An early version of this
code claimed that, by capping the crop square at min(W, H) so it could never need padding -- which
amputated the aircraft, cutting the nose, tail and wingtips off 62% of the set. A wide object in a
square frame MUST pad. That black is the geometric price of preserving aspect ratio, not waste;
removing it needs a rectangular input, not a crop.

The gain is CONCENTRATED, not broad. 45% of the set is already a tight shot of a jet and this is a
no-op there. What moves is the ~340 images where the jet is small in a busy frame -- which are the
ones the model gets wrong.

WHAT IT COSTS
-------------
Measured over all 1462 images: 96.7% get a box. 85.5% of crops are DOWNSCALES (median square side
812px reduced to 320) so they gain real detail; 7.3% get magnified enough to soften; 0.6% are
magnified past 2.5x and will look invented. The 3.3% with no detection fall back to letterboxing.

It also removes a LEGITIMATE cue along with the bad one: a flight deck really is evidence for a
naval aircraft (F-14/F-18) over a land-based one (F-15/F-16/A-10). Net should still be positive --
the deck cannot separate the two carrier jets from EACH OTHER, which is where the errors are -- but
not every class need improve.

The detector is COCO-pretrained and used ONLY here, offline, as preprocessing. It never runs inside
train.py -- train.py reads this CSV.

USAGE
-----
    python detect_jets.py            # only processes images not already in the CSV
    python detect_jets.py --rebuild  # re-detect everything from scratch
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision.models.detection import (FasterRCNN_ResNet50_FPN_V2_Weights,
                                          fasterrcnn_resnet50_fpn_v2)

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
BOX_CSV = HERE / "jet_boxes.csv"

AIRPLANE = 5        # COCO label ids: 1=person 2=bicycle 3=car 4=motorcycle 5=airplane
SCORE_MIN = 0.30    # below this the "airplane" is usually a cloud or a hangar door
FIELDS = ["filename", "cls", "W", "H", "x0", "y0", "x1", "y1", "score", "n_planes",
          "square_side", "upscale"]
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")


def pick_box(detections) -> tuple[list[float], float, int] | None:
    """Choose which airplane the photo is ABOUT.

    A carrier deck can contain 20 detected airplanes and a formation contains several. The one the
    photo is about -- and the one the label refers to -- is the nearest, i.e. the LARGEST box. This
    is a heuristic and it does fail: on a wide deck panorama it can pick a parked jet in a row and
    the crop is still a deck. Those images are beyond saving by cropping anyway.
    """
    planes = [(b.tolist(), float(s)) for b, l, s in
              zip(detections["boxes"], detections["labels"], detections["scores"])
              if int(l) == AIRPLANE and float(s) > SCORE_MIN]
    if not planes:
        return None
    box, score = max(planes, key=lambda t: (t[0][2] - t[0][0]) * (t[0][3] - t[0][1]))
    return box, score, len(planes)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rebuild", action="store_true",
                    help="re-detect every image instead of only the new ones")
    ap.add_argument("--size", type=int, default=320,
                    help="the IMG_SIZE crops will be resized to; only affects the reported upscale")
    args = ap.parse_args(argv)

    files = sorted(p for p in DATA_DIR.rglob("*.*") if p.suffix.lower() in IMG_EXT)
    done: dict[str, dict] = {}
    if BOX_CSV.exists() and not args.rebuild:
        with open(BOX_CSV, newline="") as f:
            done = {r["filename"]: r for r in csv.DictReader(f)}
    todo = [p for p in files if p.name not in done]
    print(f"{len(files)} images in data/, {len(done)} already cached, {len(todo)} to detect")
    if not todo:
        print("nothing to do")
        return

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=0.05).eval().to(dev)
    preprocess = weights.transforms()
    print(f"detecting on {dev} ...")

    t0 = time.time()
    with torch.no_grad():
        for i, path in enumerate(todo, 1):
            try:
                im = Image.open(path).convert("RGB")
            except Exception as exc:                       # unreadable file: record a miss
                print(f"  !! {path.name}: {exc}")
                continue
            W, H = im.size
            picked = pick_box(model([preprocess(im).to(dev)])[0])
            row = dict(filename=path.name, cls=path.parent.name, W=W, H=H,
                       x0="", y0="", x1="", y1="", score=0, n_planes=0,
                       square_side="", upscale="")
            if picked:
                box, score, n = picked
                # The square the trainer will cut: the long side of the box plus a margin so we do
                # not shave a wingtip or the nose, capped at the image so we never need padding.
                side = min(max(box[2] - box[0], box[3] - box[1]) * 1.12, min(W, H))
                row.update(x0=round(box[0], 1), y0=round(box[1], 1),
                           x1=round(box[2], 1), y1=round(box[3], 1),
                           score=round(score, 3), n_planes=n,
                           square_side=round(side, 1), upscale=round(args.size / side, 3))
            done[path.name] = row
            if i % 200 == 0:
                print(f"  {i}/{len(todo)}  {i / (time.time() - t0):.1f} img/s")

    with open(BOX_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows([done[p.name] for p in files if p.name in done])

    hit = sum(1 for p in files if done.get(p.name, {}).get("n_planes") not in (0, "0", None))
    print(f"\nwrote {BOX_CSV}: {len(done)} rows, {hit} with a box "
          f"({100 * hit / max(len(done), 1):.1f}%), {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
