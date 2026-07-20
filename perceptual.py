"""
perceptual.py -- near-duplicate detection (dHash) shared by the search agent and training.

WHY THIS EXISTS. search_agent.py deduped on sha256 of the downloaded BYTES, which only catches
a byte-for-byte re-download. It does not catch the same photograph fetched from a different host,
re-encoded, or resized -- and an audit of the 1469-image set found exactly that: 27 clusters of
re-scraped duplicates, several sitting as `.jpg` in data/train and `.webp` in data/val, i.e. the
SAME PHOTO on both sides of the split. Perceptually identical (hamming 0), byte-different, so the
sha256 gate waved them through.

Two independent things break because of it:

  COLLECTION  a duplicate silently enters the dataset. A human cannot hold 1400 images in their
              head to notice, so this has to be mechanical.
  EVALUATION  a duplicate/sibling in train and val means the model is scored on a photo it
              memorised. StratifiedKFold splits on IMAGES and knows nothing about which
              photograph an image CAME FROM, so ~15% of the set could leak across a fold.

dHash (not sha256, not average-hash): resize to 9x8 grey, compare each pixel with its right-hand
neighbour -> 64 bits of "which way did brightness step". It tracks GRADIENTS, so it is stable
under re-encode, resize and mild brightness/quality changes -- the exact transforms that defeated
sha256 -- while staying sensitive to real content differences.

    from perceptual import dhash_file, hamming, build_index, group_ids
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

# Hamming distance at or below this = "the same photograph". Calibrated on this dataset, not
# guessed: every visually-confirmed duplicate pair scored 0-6 (most were 0-2, i.e. an identical
# hash), while genuinely different photos of the same aircraft type sat far above it. 6/64 bits
# leaves room for re-encode noise without merging distinct images.
NEAR_DUP_THRESHOLD = 6

# <CLASS>_<32 hex source hash>_<n>.ext -- the promoted-from-HF naming. The middle group is the
# SOURCE PHOTOGRAPH: several crops of one photo share it, which is why it is a grouping key.
_CROP_RE = re.compile(r"^([A-Z0-9]+)_([0-9a-f]{32})_(\d+)\.\w+$")


def dhash(img: Image.Image, size: int = 8) -> int:
    """64-bit difference hash. Returns an int so it stores/compares cheaply."""
    g = img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    out = 0
    for b in bits:
        out = (out << 1) | int(b)
    return out


def dhash_file(path) -> int | None:
    """dHash of an image file, or None if it cannot be decoded (never raises)."""
    try:
        with Image.open(path) as im:
            return dhash(im)
    except Exception:
        return None


def hamming(a: int, b: int) -> int:
    """Number of differing bits -- how far apart two images are perceptually."""
    return int(a ^ b).bit_count()


def build_index(roots, cache_path=None, verbose: bool = True) -> dict[str, int]:
    """{absolute path -> dhash} for every image under `roots`.

    Cached to `cache_path` because hashing ~1500 images costs a few seconds and the agent wants
    this on every run. The cache is keyed by path and pruned of files that no longer exist, so a
    deleted image can never be reported as a duplicate of an incoming one.
    """
    roots = [Path(r) for r in (roots if isinstance(roots, (list, tuple)) else [roots])]
    cache: dict[str, int] = {}
    if cache_path and Path(cache_path).exists():
        with open(cache_path, newline="") as f:
            for row in csv.DictReader(f):
                cache[row["path"]] = int(row["dhash"])

    found = [str(p.resolve()) for r in roots if r.exists()
             for p in r.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
    index: dict[str, int] = {}
    new = 0
    for p in found:
        if p in cache:
            index[p] = cache[p]
        else:
            h = dhash_file(p)
            if h is not None:
                index[p] = h
                new += 1
    if cache_path and (new or len(index) != len(cache)):
        # Additive, not a replace: keep cached entries for files that still exist even when they
        # fall outside THIS call's roots. train.py indexes data/ while search_agent.py indexes
        # data/ + staging/ -- a replacing write would make each evict the other's rows and
        # re-hash the whole set on every alternate run. Missing files are dropped, so a deleted
        # image can never be reported as the duplicate of an incoming one.
        merged = {p: h for p, h in cache.items() if Path(p).exists()}
        merged.update(index)
        with open(cache_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "dhash"])
            for p, h in merged.items():
                w.writerow([p, h])
    if verbose and new:
        print(f"  perceptual index: {len(index)} images ({new} newly hashed)")
    return index


def find_near(h: int, index: dict[str, int], threshold: int = NEAR_DUP_THRESHOLD):
    """Every indexed image within `threshold` bits of `h`, nearest first: [(path, distance), ...]"""
    hits = [(p, hamming(h, ph)) for p, ph in index.items() if hamming(h, ph) <= threshold]
    return sorted(hits, key=lambda x: x[1])


def source_key(filename: str) -> str | None:
    """The source-photograph hash for a promoted crop, else None. Several crops share it."""
    m = _CROP_RE.match(filename)
    return m.group(2) if m else None


def group_ids(paths, index: dict[str, int] | None = None,
              threshold: int = NEAR_DUP_THRESHOLD) -> dict[str, int]:
    """{path -> group id}, where a group is ONE PHOTOGRAPH.

    Two images share a group if EITHER:
      * they are crops of the same source photo (same 32-hex key in the filename), or
      * they are near-duplicates of each other (dHash within `threshold`).

    Both channels matter and neither subsumes the other: two crops of one photo show DIFFERENT
    aircraft so their dHashes are far apart, while a re-scraped duplicate carries no shared
    filename key. Union-find merges them transitively into one component.

    Feed the result to StratifiedGroupKFold so every crop and copy of a photograph lands in the
    same fold. Splitting on images instead lets the model memorise a photo in train and get
    scored on its sibling in val.
    """
    paths = [str(Path(p).resolve()) for p in paths]
    pos = {p: i for i, p in enumerate(paths)}
    parent = list(range(len(paths)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # channel 1: crops of the same source photograph
    by_src: dict[str, list[int]] = {}
    for p in paths:
        k = source_key(Path(p).name)
        if k:
            by_src.setdefault(k, []).append(pos[p])
    for members in by_src.values():
        for m in members[1:]:
            union(members[0], m)

    # channel 2: near-duplicates. O(n^2) on bit-packed rows -- fine for a few thousand images.
    if index:
        have = [p for p in paths if p in index]
        if have:
            bits = np.array([[(index[p] >> k) & 1 for k in range(63, -1, -1)] for p in have],
                            dtype=np.float32)
            d = bits @ (1 - bits).T + (1 - bits) @ bits.T      # pairwise hamming
            np.fill_diagonal(d, 999)
            for i, j in np.argwhere(d <= threshold):
                if i < j:
                    union(pos[have[i]], pos[have[j]])

    roots = {}
    out = {}
    for p in paths:
        r = find(pos[p])
        out[p] = roots.setdefault(r, len(roots))
    return out
