"""
quality.py -- lightweight image-quality checks (PIL + numpy only, no torch/keras).

Flags the kinds of images that tend to hurt a *shape*-based aircraft classifier -- near-black /
silhouette shots where the airframe is invisible, washed-out low-contrast frames, tiny crops --
so review.py can warn you and you can reject them instead of promoting noise into the dataset.
(These are exactly the images an audit found dragging the confused classes down.)

    from quality import quality_flags
    for w in quality_flags(pil_img, width, height):
        print("  !", w)
"""

from __future__ import annotations

import numpy as np
from PIL import Image

# Dataset minimum enforced by the search agent -- kept in parity so review flags anything under it.
MIN_W, MIN_H = 650, 300


def quality_flags(img: Image.Image, width: int | None = None, height: int | None = None) -> list[str]:
    """Return human-readable quality warnings for `img` (empty list = looks fine).

    Cheap and deterministic: works on a 160x160 luminance downscale. Intended as an advisory
    nudge during manual review, never an auto-reject.
    """
    w = width or img.width
    h = height or img.height
    flags: list[str] = []

    g = np.asarray(img.convert("L").resize((160, 160)), dtype=np.float32)
    mean, std = float(g.mean()), float(g.std())
    dark = float((g < 30).mean())      # fraction near-black
    bright = float((g > 210).mean())   # fraction near-white

    if mean < 50:
        flags.append("very dark - airframe may be invisible")
    elif dark > 0.45 and bright > 0.08:
        # Bimodal: a near-black subject against a bright sky/sun -- a backlit SILHOUETTE, which
        # the mean-brightness test misses (the bright sky keeps the mean high). Measured: real
        # silhouettes sit ~0.56 near-black + ~0.21 near-white; good high-contrast shots (dark jet,
        # bright sky, but the airframe still has tone) stay under ~0.30 near-black.
        flags.append("backlit / silhouette - little airframe detail")
    if std < 26:
        flags.append("low contrast / washed out")
    if w < MIN_W or h < MIN_H:
        flags.append(f"small ({w}x{h}, under {MIN_W}x{MIN_H})")
    ar = max(w, h) / max(1, min(w, h))
    if ar > 3.0:
        flags.append(f"extreme aspect ratio ({ar:.1f}:1)")
    return flags
