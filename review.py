"""
review.py -- manual review of the candidate images the combined agent staged.

Each pending image is shown with its source URL. You decide in two steps:

  1) [a]pprove / [r]eject / [s]kip / [q]uit
  2) which aircraft type it is (number keys), so the image is labeled:
       - after APPROVE: pick the type  -> goes into data/<type> on promote
       - after REJECT:  pick the type OR [n] not-an-aircraft  (records ground truth,
         but rejected images are never added to the dataset)

Nothing is auto-decided, and nothing enters the dataset until you run promote.py.
"""

from __future__ import annotations

import datetime as dt
import json

import matplotlib.pyplot as plt
from PIL import Image
from sqlalchemy import case

from db import (AIRCRAFT_TYPES, NOT_AIRCRAFT, HERE, CandidateImage,
                APPROVED, PENDING, REJECTED, get_session, init_db)
from quality import quality_flags

# number key -> aircraft type (keys "1".."8")
KEY_TO_TYPE = {str(i + 1): t for i, t in enumerate(AIRCRAFT_TYPES)}
TYPE_LEGEND = "   ".join(f"[{k}] {t}" for k, t in KEY_TO_TYPE.items())


def _set_status(candidate_id: int, status: str, aircraft_type: str | None = None) -> None:
    with get_session() as session:
        row = session.get(CandidateImage, candidate_id)
        row.status = status
        row.reviewed_at = dt.datetime.utcnow()
        if aircraft_type is not None:
            row.aircraft_type = aircraft_type
            # keep the binary is_f14 label in sync for the older F-14 tooling
            row.is_f14 = (aircraft_type == "F14")


def review_pending() -> None:
    init_db()

    with get_session() as session:
        pending = (session.query(CandidateImage).filter_by(status=PENDING)
                   # Pinned rows first: a triage pass (see note) may have pre-vetted specific
                   # images -- surface those before the bulk so the reviewer is not hunting for
                   # them. Within each group, still order by the AI's guess, most confident first.
                   .order_by(case((CandidateImage.note.like("PICK%"), 0),
                                  (CandidateImage.note.like("SKIP%"), 1), else_=2),
                             CandidateImage.ai_type, CandidateImage.ai_type_score.desc().nullslast())
                   .all())
        items = [(c.id, c.staging_path, c.width, c.height, c.query, c.source_page_url,
                  c.image_url, c.target_class, c.ai_type, c.ai_scores, c.note) for c in pending]

    if not items:
        print("No pending candidates. Run search_agent.py first, or everything is reviewed.")
        return

    print(f"{len(items)} candidate(s) to review.")
    print("Step 1: [a]pprove  [r]eject  [s]kip  [q]uit")
    print(f"Step 2: pick type   {TYPE_LEGEND}   (reject also has [n] not-aircraft)\n")

    counts = {APPROVED: 0, REJECTED: 0, "skip": 0}
    for n, (cid, path, w, h, query, page_url, img_url, target_class, ai_type, ai_scores,
            note) in enumerate(items, start=1):
        abs_path = HERE / path
        try:
            img = Image.open(abs_path).convert("RGB")
        except Exception as e:
            print(f"[{n}/{len(items)}] can't open {path} ({e}) -> auto-reject")
            _set_status(cid, REJECTED)
            counts[REJECTED] += 1
            continue

        # stages: main -> (approve_type | reject_type)
        result = {"action": None, "aircraft_type": None, "stage": "main"}
        fig = plt.figure(figsize=(11, 7.6))
        # Image sits BELOW the header band (top 0.86) so the title/query/AI-guess text is on the
        # clean grey margin above it, not overlaid on the photo where busy colors hide it.
        ax = fig.add_axes([0, 0.13, 1, 0.73])
        ax.imshow(img)
        ax.axis("off")
        fig.text(0.5, 0.965, f"[{n}/{len(items)}]  agent searched: {target_class}   ({w}x{h})",
                 ha="center", fontsize=11, fontweight="bold")
        # Pinned verdict from a triage pass. Green = vetted, take it; red = a trap that scores
        # WELL on every automatic quality metric (scale models are sharp, well-lit and perfectly
        # framed; pilot portraits are too) and can only be caught by a human looking at it.
        if note and note.startswith(("PICK", "SKIP")):
            good = note.startswith("PICK")
            fig.text(0.5, 0.037, note, ha="center", fontsize=11, fontweight="bold",
                     color="#1e8449" if good else "#c0392b")
        fig.text(0.5, 0.94, f"query: {query}", ha="center", fontsize=8, color="#898781")
        if ai_scores:
            # full prediction across every class, highest first
            ordered = sorted(json.loads(ai_scores).items(), key=lambda kv: kv[1], reverse=True)
            dist = "   ".join(f"{t} {p:.0%}" for t, p in ordered)
            fig.text(0.5, 0.915, f"AI: {dist}", ha="center", fontsize=9,
                     color="#2a78d6", fontweight="bold")
            top_type = ordered[0][0]
            key = next((k for k, t in KEY_TO_TYPE.items() if t == top_type), "?")
            fig.text(0.5, 0.892, f"(top guess: {top_type} -- press [{key}] to agree)",
                     ha="center", fontsize=8, color="#898781")
        # Advisory quality warning -- these images tend to hurt the classifier; consider [r]eject.
        qflags = quality_flags(img, w, h)
        if qflags:
            fig.text(0.5, 0.11, "! quality: " + "  |  ".join(qflags),
                     ha="center", fontsize=10, color="#c0392b", fontweight="bold")
        fig.text(0.5, 0.075, f"source: {page_url or img_url}",
                 ha="center", fontsize=8, color="#52514e", wrap=True)
        prompt = fig.text(0.5, 0.025, "[a]pprove    [r]eject    [s]kip    [q]uit",
                          ha="center", fontsize=11, color="#898781")

        def on_key(event, result=result, fig=fig, prompt=prompt):
            key = event.key
            stage = result["stage"]
            if stage == "main":
                if key == "a":
                    result["stage"] = "approve_type"
                    prompt.set_text(f"APPROVE -- which aircraft?    {TYPE_LEGEND}")
                    prompt.set_color("#2a78d6")
                    fig.canvas.draw_idle()
                elif key == "r":
                    result["stage"] = "reject_type"
                    prompt.set_text(f"REJECT -- which aircraft?    {TYPE_LEGEND}   [n] not-aircraft")
                    prompt.set_color("#eb6834")
                    fig.canvas.draw_idle()
                elif key == "s":
                    result["action"] = "skip"
                    plt.close(fig)
                elif key == "q":
                    result["action"] = "quit"
                    plt.close(fig)
            elif stage == "approve_type":
                if key in KEY_TO_TYPE:
                    result["action"] = APPROVED
                    result["aircraft_type"] = KEY_TO_TYPE[key]
                    plt.close(fig)
                # ignore other keys until a valid type is chosen
            elif stage == "reject_type":
                if key in KEY_TO_TYPE:
                    result["action"] = REJECTED
                    result["aircraft_type"] = KEY_TO_TYPE[key]
                    plt.close(fig)
                elif key in ("n", "0"):
                    result["action"] = REJECTED
                    result["aircraft_type"] = NOT_AIRCRAFT
                    plt.close(fig)

        fig.canvas.mpl_connect("key_press_event", on_key)
        plt.show()

        action = result["action"]
        if action == "quit":
            print("\nStopped. Remaining candidates left as pending.")
            break
        if action in (APPROVED, REJECTED):
            _set_status(cid, action, aircraft_type=result["aircraft_type"])
            counts[action] += 1
            print(f"[{n}/{len(items)}] {action} -> {result['aircraft_type']}: {path}")
        else:  # skip or window closed with no key
            counts["skip"] += 1
            print(f"[{n}/{len(items)}] skipped: {path}")

    print(f"\nDone. approved={counts[APPROVED]}  rejected={counts[REJECTED]}  skipped={counts['skip']}")
    if counts[APPROVED]:
        print("Copy approved images into data/ with:  python promote.py")


if __name__ == "__main__":
    review_pending()
