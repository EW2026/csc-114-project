"""Structural attributes per airframe -- an AUXILIARY supervision signal, not new information.

WHY THIS EXISTS
---------------
The loss only ever asked one question: "name the jet". Gradient descent answers it with the
CHEAPEST feature set that works on the training data, then stops. The model reaches 97-98% on clean
training images using whatever cues it found first, so it has zero incentive to also build a
fuselage-width detector -- that would be extra work for no training reward. On a new image the cheap
cues fail, and width, which would have saved it, was never built.

Predicting these attributes forces the network to construct features it was skipping. The labels add
NO information (they are a deterministic function of the class), so this is not extra data -- it is
extra PRESSURE. It changes the geometry of the representation: classes that share an attribute get
pulled together on that axis, and classes that differ get pushed apart.

WHAT THE EVIDENCE SAYS
----------------------
Measured on 1369 out-of-fold predictions, the model's ERRORS:
    preserve engines  89% of the time      preserve tails   91%
    preserve intakes  93%                  BREAK fuselage width 64% of the time
So counting is NOT the bottleneck (the model already gets counts right even when it names the wrong
jet) -- but width is where the errors live. A linear probe confirmed the counts are already
decodable from the frozen features at exactly the rate class identity implies, and no better; an
attribute head for them would teach nothing. Width is the axis worth forcing.

Corroboration: adding RandomGrayscale dropped the width-crossing error rate 64% -> 56% (the only
attribute that moved) while lifting CV 0.777 -> 0.809. Pushing the model toward silhouette helps.

DESIGN RULE
-----------
Every attribute must GROUP classes, never isolate one. An attribute with a unique value per class is
just the class label in a hat: it forces no shared structure and teaches nothing. Check with
`python attributes.py`, which refuses to let a degenerate table pass silently.
"""
from __future__ import annotations

import numpy as np

# fuselage : thin / wide / verywide   (F-14's "tunnel" is in a class of its own)
# wing     : straight / swept / delta / variable
# cant     : straight / angled        (F-14's fins splay 7 deg -- visually vertical;
#                                      the Hornet's are 20 deg, which reads as canted)
# engines  : 1 / 2
# tails    : 1 / 2                    (vertical stabilisers)
# shape    : conventional / angular / blended
#            the F-22 is faceted and hard-edged for stealth; the F-35 is rounded and blended.
#            This is the ONLY axis besides engine count that separates them, and the model
#            demonstrably fails to use engine count on that pair (F35->F22 was 18 errors).
ATTRIBUTES: dict[str, dict[str, str | int]] = {
    "A10": dict(fuselage="thin",     wing="straight", cant="straight", engines=2, tails=2, shape="conventional"),
    "F14": dict(fuselage="verywide", wing="variable", cant="straight", engines=2, tails=2, shape="conventional"),
    "F15": dict(fuselage="wide",     wing="swept",    cant="straight", engines=2, tails=2, shape="conventional"),
    "F16": dict(fuselage="thin",     wing="swept",    cant="straight", engines=1, tails=1, shape="conventional"),
    "F18": dict(fuselage="thin",     wing="swept",    cant="angled",   engines=2, tails=2, shape="conventional"),
    "F22": dict(fuselage="wide",     wing="delta",    cant="angled",   engines=2, tails=2, shape="angular"),
    "F35": dict(fuselage="wide",     wing="delta",    cant="angled",   engines=1, tails=2, shape="blended"),
    "F4":  dict(fuselage="wide",     wing="swept",    cant="straight", engines=2, tails=1, shape="conventional"),
}

FIELDS = ["fuselage", "wing", "cant", "engines", "tails", "shape"]


def attribute_matrix(classes: list[str]) -> tuple[np.ndarray, list[str]]:
    """Multi-hot matrix (n_classes, n_flags) + the flag names, in the caller's class order.

    Each categorical field is expanded to one binary flag per value, so the auxiliary head is a
    plain multi-label sigmoid + binary cross-entropy. Rows are looked up by class index at train
    time, so no relabelling of any image is required.
    """
    missing = [c for c in classes if c not in ATTRIBUTES]
    if missing:
        raise KeyError(f"no attribute row for {missing} -- add it to ATTRIBUTES")

    flags: list[tuple[str, object]] = []
    for f in FIELDS:
        for v in sorted({ATTRIBUTES[c][f] for c in classes}, key=str):
            flags.append((f, v))

    M = np.zeros((len(classes), len(flags)), dtype="float32")
    for i, c in enumerate(classes):
        for j, (f, v) in enumerate(flags):
            M[i, j] = 1.0 if ATTRIBUTES[c][f] == v else 0.0
    return M, [f"{f}={v}" for f, v in flags]


def audit(classes: list[str]) -> None:
    """Print what each attribute actually groups, and fail loudly on a degenerate table.

    A field whose values are unique per class carries no shared structure -- it is the class label
    renamed, and an auxiliary head on it would be a no-op dressed as an idea. Catch that here rather
    than after a 50-minute k-fold.
    """
    M, names = attribute_matrix(classes)
    print(f"{len(classes)} classes -> {len(names)} binary flags\n")
    degenerate = []
    for f in FIELDS:
        groups: dict[object, list[str]] = {}
        for c in classes:
            groups.setdefault(ATTRIBUTES[c][f], []).append(c)
        sizes = sorted((len(v) for v in groups.values()), reverse=True)
        if max(sizes) == 1:
            degenerate.append(f)
        print(f"  {f:9} " + "  ".join(f"{v}:[{','.join(sorted(g))}]" for v, g in sorted(groups.items(), key=str)))
    # do two classes share EVERY attribute? then no auxiliary loss can ever separate them
    print()
    for i, a in enumerate(classes):
        for b in classes[i + 1:]:
            if all(ATTRIBUTES[a][f] == ATTRIBUTES[b][f] for f in FIELDS):
                print(f"  !! {a} and {b} are IDENTICAL on every attribute -- this head cannot separate them")
    if degenerate:
        raise SystemExit(f"\nDEGENERATE: {degenerate} give every class a unique value. "
                         f"That is the class label in disguise -- it groups nothing and teaches nothing.")
    print("  table is non-degenerate: every attribute groups multiple classes.")


if __name__ == "__main__":
    audit(["A10", "F14", "F15", "F16", "F18", "F22", "F35", "F4"])
