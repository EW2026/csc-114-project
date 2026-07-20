"""
search_agent.py -- one combined agent that finds candidate photos of every US
combat-jet type (F-4, F-14, F-15, F-16, F/A-18, F-22, F-35, A-10) and stages them
for manual review.

It does NOT touch the training set and it does NOT decide the aircraft type -- the
searched type is only recorded as a hint (target_class); the human confirms the
actual type in review.py. All it does:

  1. search TWO sources per type -- Wikimedia Commons first (a keyless, licensed,
     correctly-categorized media library), then DuckDuckGo fills the remainder,
  2. download each candidate into staging/,
  3. skip anything too small or a byte-for-byte duplicate,
  4. record it in the SQLAlchemy DB as 'pending' with its source URLs + searched type,
  5. after the run, export the provenance (where every image came from) to the committable
     image_sources.csv, so the sourcing record stays version-controlled automatically.

Usage:
    python search_agent.py                 # prompt for total, search all types
    python search_agent.py --limit 80      # total across all types
    python search_agent.py --only F22 F35  # just these types
    python search_agent.py --no-commons    # DuckDuckGo only (skip the Commons pass)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests
from ddgs import DDGS
from PIL import Image

from db import CandidateImage, PENDING, get_session, init_db
from perceptual import build_index, dhash, find_near
from sources import export_sources
from quality import quality_flags

# Web titles/URLs can contain characters the Windows console codec (cp1252) can't encode;
# printing one would otherwise crash a long crawl. Make stdout/stderr tolerant so a stray
# unicode character is replaced rather than fatal.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

HERE = Path(__file__).parent
STAGING = HERE / "staging"
MODEL_PATH = HERE / "aircraft_classifier.keras"
CLASSES_PATH = HERE / "aircraft_classes.json"


def load_identifier():
    """Load the trained identifier so the agent can pre-classify each pull. None if untrained."""
    if not (MODEL_PATH.exists() and CLASSES_PATH.exists()):
        print("(no trained identifier yet -- staging without an AI guess; run train.py to enable)")
        return None
    import os
    os.environ.setdefault("KERAS_BACKEND", "torch")
    import keras
    model = keras.saving.load_model(MODEL_PATH)
    classes = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    print(f"Identifier loaded -- the AI will guess each image's type ({len(classes)} classes).")
    return (model, classes)


def ai_guess(classifier, pil_img):
    """Return (top_type, top_confidence, {type: prob for ALL classes}) or (None, None, None).

    The guess is advisory, so any failure (undecodable/odd image, predict error) just returns
    no guess rather than crashing the crawl -- one bad image must never end a long run.
    """
    if classifier is None:
        return None, None, None
    try:
        import numpy as np
        from common import letterbox_resize, IMG_SIZE
        model, classes = classifier
        # Size comes from the MODEL, not from common.IMG_SIZE. A saved .keras has its input
        # resolution baked in, so a checkpoint trained at 224 must still be fed 224 even after
        # IMG_SIZE moves on -- and because the except below swallows everything, a shape mismatch
        # here would not crash, it would silently return "no guess" for every image in the crawl.
        size = model.input_shape[1] or IMG_SIZE
        arr = np.asarray(letterbox_resize(pil_img, size), dtype="float32")[None, ...]
        probs = model.predict(arr, verbose=0)[0]
        i = int(np.argmax(probs))
        scores = {classes[j]: round(float(probs[j]), 4) for j in range(len(classes))}
        return classes[i], float(probs[i]), scores
    except Exception:
        return None, None, None


# Only stage images at least this large -- matches the dataset's min size so we
# don't collect thumbnails. (The training filter is 650x300; keep parity.)
MIN_WIDTH = 650
MIN_HEIGHT = 300
DOWNLOAD_TIMEOUT = 12  # seconds per individual download request

DEFAULT_LIMIT = 25   # photos pulled if you just hit enter at the prompt
HARD_CAP = 500       # absolute ceiling, so a typo can't launch an unbounded crawl

# Keep pulling until we hit the requested count -- but never run unbounded. If this many
# seconds pass without a single NEW image being staged (all results blocked/dupes/exhausted),
# stop the whole run. Blocked downloads don't count toward the target; only staged images do.
STALL_TIMEOUT = 15
MAX_FETCH_DEPTH = 200  # deepest we'll ask DDG to go per query while chasing the target


class _StallTimer:
    """Tracks time since the last staged image; trips if we go too long empty-handed."""
    def __init__(self, seconds: float):
        self.seconds = seconds
        self.last = time.monotonic()

    def hit(self) -> None:      # call whenever an image is successfully staged
        self.last = time.monotonic()

    def expired(self) -> bool:  # True once `seconds` elapse with no new image
        return (time.monotonic() - self.last) > self.seconds

# Many image hosts reject the default python-requests user agent, and many more
# (wallpaper/stock sites, Wikimedia) 403 a request that doesn't look like a real
# browser tab: they want a full UA, an Accept image header, and a Referer.
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
# One reused connection pool for all downloads.
_session = requests.Session()

# Image URLs we've already tried this run (success OR fail), so overlapping search
# results don't re-hit a blocked host over and over.
_tried_urls: set[str] = set()


def _referer_for(image_url: str, source_page_url: str | None) -> str:
    """The Referer that defeats hotlink protection: the page the image lived on if we
    have it, otherwise the image host's own root (server sees a request 'from itself')."""
    if source_page_url and source_page_url.startswith("http"):
        return source_page_url
    parts = urlsplit(image_url)
    return f"{parts.scheme}://{parts.netloc}/"


def _download_image(image_url: str, source_page_url: str | None) -> bytes:
    """Fetch image bytes. First try with the source-page Referer; if the host refuses
    with a 401/403 (a Referer/hotlink block), retry once with a same-origin Referer --
    some servers (often .mil/.gov) only serve when the Referer matches their own domain.
    Raises the last error if every attempt fails."""
    origin = f"{urlsplit(image_url).scheme}://{urlsplit(image_url).netloc}/"
    referers = [_referer_for(image_url, source_page_url)]
    if origin not in referers:
        referers.append(origin)  # 2nd try: pretend the request comes from the host itself

    last_exc: Exception | None = None
    for ref in referers:
        try:
            resp = _session.get(image_url, headers=dict(_HEADERS, Referer=ref), timeout=DOWNLOAD_TIMEOUT)
            resp.raise_for_status()
            return resp.content
        except requests.HTTPError as e:
            last_exc = e
            code = e.response.status_code if e.response is not None else None
            if code not in (401, 403):
                raise  # 404/429/etc. -- a different Referer won't help, don't waste a retry
        # (connection errors/timeouts propagate immediately)
    raise last_exc  # both Referers were refused with 401/403

# Bias DuckDuckGo toward real photographs (drops clipart/line art/gifs).
SEARCH_KWARGS = {"type_image": "photo"}

# A search result is only downloaded if its own text (title / source URL) mentions
# something aircraft-related. This is NOT judging the image -- it just stops obvious
# off-topic results (e.g. wedding dresses) from eating the photo budget and cluttering
# review. Everything that passes still goes to manual review.
RELEVANCE_TERMS = (
    # generic aircraft terms
    "aircraft", "airplane", "jet", "fighter", "warplane", "aviation",
    "navy", "military", "plane", "air force",
    # the US fighter types + their names/nicknames
    "f-4", "f4", "phantom", "f-14", "f14", "tomcat", "grumman",
    "f-15", "f15", "eagle", "f-16", "f16", "viper", "falcon",
    "f-18", "f18", "f/a-18", "hornet", "f-22", "f22", "raptor",
    "f-35", "f35", "lightning", "a-10", "a10", "thunderbolt", "warthog", "fairchild",
)


def _reported_size_ok(r: dict) -> bool:
    """Cheap pre-filter using the dimensions DDGS reports, before downloading."""
    try:
        return int(r.get("width", 0)) >= MIN_WIDTH and int(r.get("height", 0)) >= MIN_HEIGHT
    except (TypeError, ValueError):
        return True  # unknown -> let the post-download check decide


def _looks_relevant(r: dict) -> bool:
    """True if the result's title/source text mentions anything aircraft-related."""
    hay = " ".join(filter(None, [r.get("title", ""), r.get("url", ""), r.get("source", "")])).lower()
    if not hay.strip():
        return True  # no text to judge -> don't drop it, let manual review decide
    return any(term in hay for term in RELEVANCE_TERMS)


# Junk that PASSES the relevance filter (the title still names the jet) but isn't a usable
# exterior photo: cockpit/instrument shots, maps, diagrams, unit seals/insignia, model kits,
# wallpaper/poster art. Matched as a substring of the title/URL and rejected BEFORE download.
# Keep this list easy to extend as new junk categories turn up in review.
REJECT_TERMS = (
    "cockpit", "instrument panel", "avionics", "map", "diagram", "schematic",
    "blueprint", "cutaway", "seal", "emblem", "insignia", "decal", "logo",
    "model kit", "scale model", "wallpaper", "poster",
    # Landmark / ceremony flyover shots: the subject is the building, the jet is a speck.
    # (Place names only -- "flyover"/"flypast" also tag good flyby photos, so not those.)
    "white house", "washington monument", "capitol", "pentagon",
    "lincoln memorial", "statue of liberty", "mount rushmore",
)


def _has_reject_term(*texts: "str | None") -> bool:
    """True if any junk term appears in the combined text (title / URL / source-page)."""
    hay = " ".join(t for t in texts if t).lower()
    return any(term in hay for term in REJECT_TERMS)


# Hosts that overwhelmingly serve non-photographic or unusable training data: video-
# thumbnail sites, flight-sim (DCS) game renders, watermarked stock, wallpaper farms,
# and social/pin aggregators. Skipped BEFORE download so they never eat budget or clutter
# review. (Matched as a substring of the image URL / source-page host.)
BLOCKED_DOMAINS = (
    "youtube.com", "youtu.be", "ytimg.com",
    "digitalcombatsimulator.com",            # DCS World -- video-game renders, not real jets
    "pinterest.", "tiktok.com", "reddit.com", "redd.it",
    "alamy.com", "dreamstime.com", "shutterstock.com", "istockphoto.com",
    "gettyimages.com", "123rf.com", "depositphotos.com", "pixabay.com",
    "alphacoders.com", "wallpaperaccess.com", "wallpapers.com", "wallpapercave.com",
    "suwalls.com", "rare-gallery.com", "hdwallpapers.in", "wallhaven.cc", "deviantart.com",
    "inspiredpencil.com",  # wallpaper aggregator
    "etsy.com", "redbubble.com", "ebay.", "amazon.", "aliexpress.",  # merch / model-kit prints
)


def _blocked_source(*urls: "str | None") -> bool:
    """True if any given URL (image URL or its source page) is on a blocked host."""
    for u in urls:
        if u and any(bad in urlsplit(u).netloc.lower() for bad in BLOCKED_DOMAINS):
            return True
    return False


# Several varied queries per type. More angles = more distinct images surfaced, so a
# type doesn't stall on the same duplicate/blocked top results. The reviewer confirms
# the actual type, so broad-but-on-topic queries are fine.
QUERIES_BY_TYPE = {
    "F4": [
        "F-4 Phantom II fighter jet", "F-4 Phantom flying", "F-4 Phantom takeoff afterburner",
        "F-4 Phantom airshow", "McDonnell Douglas F-4 Phantom photo", "F-4E Phantom II",
        "F-4G Wild Weasel Phantom", "RF-4C Phantom reconnaissance", "F-4J Phantom navy",
        "F-4 Phantom Vietnam war", "F-4 Phantom carrier launch", "F-4 Phantom formation",
        "F-4 Phantom low pass", "USAF F-4 Phantom II", "F-4 Phantom cockpit",
    ],
    "F14": [
        "F-14 Tomcat fighter jet", "F-14 Tomcat flying", "F-14 Tomcat carrier landing",
        "F-14 Tomcat takeoff afterburner", "Grumman F-14 Tomcat navy photo", "F-14A Tomcat",
        "F-14D Super Tomcat", "F-14 Tomcat VF-84 Jolly Rogers", "F-14 Tomcat VF-1 Wolfpack",
        "F-14 Tomcat catapult launch", "F-14 Tomcat Desert Storm", "F-14 Tomcat swing wing",
        "F-14 Tomcat wings swept formation", "F-14 Tomcat vapor cone", "F-14 Tomcat carrier deck",
    ],
    "F15": [
        "F-15 Eagle fighter jet", "F-15 Eagle flying", "F-15E Strike Eagle",
        "F-15 Eagle takeoff afterburner", "F-15 Eagle airshow photo", "F-15C Eagle air superiority",
        "F-15EX Eagle II", "F-15 Eagle Kadena", "F-15 Strike Eagle formation",
        "F-15 Eagle dogfight banking", "F-15 Eagle vapor pull", "F-15 Eagle low pass",
        "USAF F-15 Eagle", "F-15 Eagle climb vertical", "F-15 Eagle desert",
    ],
    "F16": [
        "F-16 Fighting Falcon fighter jet", "F-16 Viper flying", "F-16 takeoff afterburner",
        "F-16 Fighting Falcon airshow", "F-16 Viper cockpit landing", "F-16C Fighting Falcon",
        "F-16 Thunderbirds demo team", "F-16 Viper demo team", "F-16 Block 50 Falcon",
        "F-16 Fighting Falcon formation", "F-16 Viper banking turn", "F-16 Falcon vapor",
        "F-16 Fighting Falcon low pass", "USAF F-16 Viper", "F-16 Falcon weapons load",
    ],
    "F18": [
        "F/A-18 Hornet fighter jet", "F-18 Super Hornet flying", "F/A-18 carrier landing",
        "F-18 Hornet takeoff", "Boeing F/A-18 Super Hornet photo", "F/A-18C Hornet",
        "F/A-18E Super Hornet", "F/A-18F Super Hornet two seat", "F-18 Blue Angels",
        "F/A-18 Hornet catapult launch", "F/A-18 Super Hornet arrested landing", "F-18 Hornet vapor",
        "F/A-18 Hornet formation", "EA-18G Growler", "F-18 Super Hornet carrier deck",
    ],
    "F22": [
        "F-22 Raptor fighter jet", "F-22 Raptor flying", "F-22 Raptor airshow",
        "F-22 Raptor takeoff afterburner", "Lockheed Martin F-22 Raptor photo", "F-22A Raptor",
        "F-22 Raptor demo team", "F-22 Raptor thrust vectoring", "F-22 Raptor Elmendorf",
        "F-22 Raptor formation", "F-22 Raptor vapor cone", "F-22 Raptor vertical climb",
        "F-22 Raptor banking", "F-22 Raptor stealth fighter", "F-22 Raptor low pass",
    ],
    "F35": [
        "F-35 Lightning II fighter jet", "F-35 Lightning flying", "F-35A takeoff",
        "F-35 Lightning airshow", "F-35B vertical landing photo", "F-35A Lightning II air force",
        "F-35B STOVL hover", "F-35C carrier variant", "F-35 Lightning demo team",
        "F-35 Lightning formation", "F-35A afterburner takeoff", "F-35 Lightning vapor",
        "F-35 Lightning weapons bay", "USAF F-35 Lightning II", "F-35 Lightning banking",
    ],
    "A10": [
        "A-10 Thunderbolt II attack jet", "A-10 Warthog flying", "A-10 Thunderbolt takeoff",
        "A-10 Warthog airshow", "Fairchild Republic A-10 photo", "A-10C Thunderbolt II",
        "A-10 Warthog gun run GAU-8", "A-10 demo team", "A-10 Thunderbolt close air support",
        "A-10 Warthog strafing run", "A-10 Thunderbolt formation", "A-10 Warthog low pass",
        "A-10 Thunderbolt desert", "USAF A-10 Warthog", "A-10 Warthog banking turn",
    ],
}


# --------------------------------------------------------------------------- #
# Perceptual duplicate gate -- the thing a human cannot do by memory.
# --------------------------------------------------------------------------- #
# Indexed over data/ AND staging/, so an incoming photo is compared against everything already
# collected: promoted into the dataset, or merely staged and awaiting review. Built once per run
# (a few seconds for ~1500 images, then cached to dhash_cache.csv and reused).
_dup_index: dict[str, int] | None = None


def _dup_idx() -> dict[str, int]:
    global _dup_index
    if _dup_index is None:
        _dup_index = build_index([HERE / "data", STAGING], cache_path=HERE / "dhash_cache.csv",
                                 verbose=False)
        print(f"Duplicate gate: {len(_dup_index)} images already collected (data/ + staging/) "
              f"indexed by perceptual hash.")
    return _dup_index


def _near_duplicate(img):
    """(path, distance) of an already-collected image that IS this photograph, else None."""
    h = dhash(img)
    hits = find_near(h, _dup_idx())
    return hits[0] if hits else None


def _remember(path, img) -> None:
    """Index a just-staged image so a second copy later in the SAME run is caught too.

    Without this the gate only knows about images from before the run started, and an agent that
    finds the same photo twice across two queries would stage it twice.
    """
    h = dhash(img)
    if h is not None:
        _dup_idx()[str(Path(path).resolve())] = h


def _already_have(session, image_url: str) -> bool:
    return session.query(CandidateImage.id).filter_by(image_url=image_url).first() is not None


def _sha_exists(session, sha: str) -> bool:
    return session.query(CandidateImage.id).filter_by(sha256=sha).first() is not None


def _stage_image_bytes(data: bytes, *, image_url: str, source_page_url: str | None,
                       source_title: str | None, query: str, target_class: str,
                       classifier) -> bool:
    """Validate raw image bytes, size-filter, dedupe by content hash, write to staging/,
    add an AI guess, and insert a pending CandidateImage. Shared by every source (DDG,
    Commons, ...). Returns True if the image was staged, False if it was filtered out."""
    try:
        img = Image.open(io.BytesIO(data))
        img.verify()  # detect truncated/corrupt files
        img = Image.open(io.BytesIO(data))  # re-open; verify() leaves it unusable
        w, h = img.size
    except Exception:
        print(f"  skip (not a valid image): {image_url}")
        return False

    if w < MIN_WIDTH or h < MIN_HEIGHT:
        print(f"  skip (too small {w}x{h}): {image_url}")
        return False

    # Pre-filter the worst quality at COLLECTION time (not just review): near-black / backlit
    # silhouettes teach a shape classifier nothing, so don't even stage them.
    bad = next((f for f in quality_flags(img, w, h) if f.startswith(("very dark", "backlit"))), None)
    if bad:
        print(f"  skip (low quality: {bad.split(' - ')[0]}): {image_url}")
        return False

    sha = hashlib.sha256(data).hexdigest()
    with get_session() as session:
        if _sha_exists(session, sha):
            print(f"  skip (duplicate bytes): {image_url}")
            return False

    # PERCEPTUAL duplicate gate. The sha256 check above only catches a byte-for-byte re-download;
    # the same photograph from another host, re-encoded, or resized sails straight past it. That is
    # not hypothetical -- an audit found 27 clusters of re-scraped duplicates already promoted into
    # data/, several sitting as .jpg in train and .webp in val, i.e. the same photo on both sides of
    # the split. Nobody can hold 1400 images in their head to catch that by eye, so it is mechanical.
    # Checked BEFORE the file is written, so a duplicate never reaches staging -> review -> promote.
    near = _near_duplicate(img)
    if near:
        existing, dist = near
        print(f"  skip (DUPLICATE of existing image, dHash distance {dist}): {Path(existing).name}")
        return False

    # Normalize the on-disk extension to one the training loader (torchvision ImageFolder)
    # recognizes. MPO (multi-picture JPEG from cameras/phones) in particular is JPEG bytes
    # under an extension ImageFolder ignores -- so those images would be silently dropped at
    # train time. Map it (and anything unexpected) to .jpg; decoders read the first frame.
    fmt = (img.format or "JPEG").lower()
    ext = {"jpeg": "jpg", "mpo": "jpg"}.get(fmt, fmt)
    if ext not in {"jpg", "png", "webp", "bmp", "tif", "tiff"}:
        ext = "jpg"
    staging_path = STAGING / f"{sha[:16]}.{ext}"
    staging_path.write_bytes(data)
    _remember(staging_path, img)   # so a second copy found later in this run is skipped too

    # Let the AI classify it now, so review shows the picture + the guess together.
    guess_type, guess_score, guess_scores = ai_guess(classifier, img)

    with get_session() as session:
        session.add(CandidateImage(
            target_class=target_class,
            query=query,
            image_url=image_url,
            source_page_url=source_page_url,
            source_title=source_title,
            staging_path=str(staging_path.relative_to(HERE)),
            sha256=sha,
            width=w,
            height=h,
            status=PENDING,
            ai_type=guess_type,
            ai_type_score=guess_score,
            ai_scores=json.dumps(guess_scores) if guess_scores else None,
        ))
    ai_note = f"  [AI: {guess_type} {guess_score:.0%}]" if guess_type else ""
    print(f"  staged {w}x{h}: {staging_path.name}{ai_note}  <- {source_page_url or image_url}")
    return True


def download_candidates(query: str, budget: int, fetch: int = 40, relevance_filter: bool = True,
                        target_class: str = "F14", classifier=None, stall: "_StallTimer | None" = None):
    """Search one query, stage up to `budget` passing images as pending.

    Returns (added, stalled): count staged, and whether the stall timer tripped (no new
    image within STALL_TIMEOUT). Only successfully staged images count toward `budget` --
    blocked/dupe/off-topic results are free. If `classifier` is loaded, each staged image
    is also run through the identifier so its guessed type is stored for review.
    """
    STAGING.mkdir(exist_ok=True)
    added = 0
    if budget <= 0:
        return 0, False

    with DDGS() as ddgs:
        results = ddgs.images(query, max_results=fetch, **SEARCH_KWARGS)

    for r in results:
        if added >= budget:  # total limit reached -- stop before downloading more
            break
        if stall is not None and stall.expired():  # too long with nothing new -> bail
            return added, True
        image_url = r.get("image")
        if not image_url:
            continue
        if image_url in _tried_urls:  # overlapping results across queries -- don't re-hit
            continue
        _tried_urls.add(image_url)  # mark considered NOW so deeper rounds skip it silently
        if _blocked_source(image_url, r.get("url")):
            print(f"  skip (blocked source): {r.get('url') or image_url}")
            continue
        if relevance_filter and not _looks_relevant(r):
            print(f"  skip (off-topic): {r.get('title') or image_url}")
            continue
        if _has_reject_term(r.get("title"), r.get("url"), r.get("source")):
            print(f"  skip (non-photo/junk term): {r.get('title') or image_url}")
            continue
        if not _reported_size_ok(r):
            continue

        with get_session() as session:
            if _already_have(session, image_url):
                continue

        # Fetch the bytes. DDGS gave us the direct image URL + its source page URL.
        # Sends a Referer (and retries with a same-origin one) so hotlink-protected
        # hosts (wallpaper/stock/.mil/.gov) serve the image instead of 403ing.
        try:
            data = _download_image(image_url, r.get("url"))
        except requests.HTTPError as e:
            code = e.response.status_code if e.response is not None else "?"
            print(f"  skip (HTTP {code}): {image_url}")
            continue
        except Exception as e:
            print(f"  skip (download failed): {image_url}  [{type(e).__name__}]")
            continue

        if _stage_image_bytes(data, image_url=image_url, source_page_url=r.get("url"),
                              source_title=r.get("title"), query=query,
                              target_class=target_class, classifier=classifier):
            added += 1
            if stall is not None:
                stall.hit()  # progress made -- reset the no-new-image timer

    return added, False


def collect_for_type(atype: str, budget: int, *, fetch: int, relevance_filter: bool,
                     classifier, stall: "_StallTimer"):
    """Keep pulling for one aircraft type until `budget` images are staged or we stall.

    Cycles the type's queries; when a full pass surfaces nothing new, it asks DDG for a
    deeper result set (dedupe makes re-running the same depth pointless). Only staged
    images count toward `budget`. Returns (added, stalled)."""
    queries = QUERIES_BY_TYPE[atype]
    added = 0
    depth = fetch
    stall.hit()  # give each new type a fresh no-new-image window
    while added < budget:
        progressed = False
        for q in queries:
            if added >= budget:
                break
            if stall.expired():
                return added, True
            remaining = budget - added
            print(f"\nSearching [{atype}]: {q!r}  ({remaining} left for {atype}, depth {depth})")
            got, stalled = download_candidates(q, budget=remaining, fetch=depth,
                                               relevance_filter=relevance_filter,
                                               target_class=atype, classifier=classifier, stall=stall)
            added += got
            progressed = progressed or bool(got)
            if stalled:
                return added, True
        if not progressed:
            depth += fetch  # a whole pass found nothing new -> dig deeper next round
            if depth > MAX_FETCH_DEPTH:
                return added, False  # this type's supply is exhausted; move on (not a stall)
    return added, False


# --- Wikimedia Commons source -------------------------------------------------
# Unlike DuckDuckGo (a web-wide search that surfaces watermarked/stock/model-kit images
# with only guessed labels), Commons is a structured media library: a keyless API,
# correct per-aircraft categories, and an explicit license on every file. It's the clean
# source for the hard-to-find jets (F-4, F-14). Images still pass through the same staging
# -> manual review -> promote pipeline; nothing is trusted or added automatically.
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
# Wikimedia asks API clients to send a descriptive User-Agent with a contact.
_COMMONS_HEADERS = {
    "User-Agent": "AircraftClassifier/1.0 (CSC-114 educational project; evan.westcott10@gmail.com)"
}
# Main Commons category per type; we also descend one level into its subcategories
# (e.g. "... in flight", by-unit) to reach the action photos, not just the top page.
COMMONS_CATEGORIES = {
    "F4":  "McDonnell Douglas F-4 Phantom II",
    "F14": "Grumman F-14 Tomcat",
    "F15": "F-15 Eagle",
    "F16": "F-16 Fighting Falcon",
    "F18": "McDonnell Douglas F/A-18 Hornet",
    "F22": "Lockheed Martin F-22 Raptor",
    "F35": "Lockheed Martin F-35 Lightning II",
    "A10": "Fairchild A-10 Thunderbolt II",
}
COMMONS_SUBCAT_DEPTH = 1      # levels of subcategories to descend
COMMONS_MAX_CATEGORIES = 60   # safety cap on categories visited per type


def _commons_api(params: dict) -> dict:
    resp = _session.get(COMMONS_API, params={"format": "json", "action": "query", **params},
                        headers=_COMMONS_HEADERS, timeout=DOWNLOAD_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def _commons_license(imageinfo: dict) -> str:
    """Short license name (e.g. 'Public domain', 'CC BY-SA 4.0') from a file's extmetadata."""
    meta = imageinfo.get("extmetadata") or {}
    return (meta.get("LicenseShortName") or {}).get("value", "license unknown")


# Wikimedia rate-limits rapid downloads from upload.wikimedia.org; a big category crawl
# will trip it and start getting 429s. Space requests out (client-side throttle) and back
# off on 429/503 (honoring Retry-After) so a large pull doesn't get us throttled wholesale.
COMMONS_MIN_INTERVAL = 0.34   # seconds between file downloads (~3/sec, polite)
_commons_last_get = 0.0


def _commons_get(url: str, tries: int = 4) -> bytes:
    """Download a Commons file, throttled and with 429/503 backoff. Raises on final failure."""
    global _commons_last_get
    resp = None
    for attempt in range(tries):
        wait = COMMONS_MIN_INTERVAL - (time.monotonic() - _commons_last_get)
        if wait > 0:
            time.sleep(wait)
        _commons_last_get = time.monotonic()
        resp = _session.get(url, headers=_COMMONS_HEADERS, timeout=DOWNLOAD_TIMEOUT)
        if resp.status_code in (429, 503):
            ra = resp.headers.get("Retry-After", "")
            delay = float(ra) if ra.isdigit() else 2.0 ** attempt  # exp backoff otherwise
            print(f"  Commons throttled ({resp.status_code}); backing off {delay:g}s")
            time.sleep(delay)
            continue
        resp.raise_for_status()
        return resp.content
    resp.raise_for_status()   # retries exhausted on 429/503 -> surface it
    return resp.content       # unreachable, keeps type-checkers happy


def _commons_category_files(category: str, scan_cap: int):
    """Yield imageinfo dicts (url/size/license) for files in a Commons category, descending
    up to COMMONS_SUBCAT_DEPTH into subcategories. Stops after ~scan_cap files or the
    category cap, so a huge category can't launch an unbounded crawl."""
    queue = [(f"Category:{category}", 0)]
    seen_cats: set[str] = set()
    yielded = 0
    while queue and yielded < scan_cap and len(seen_cats) < COMMONS_MAX_CATEGORIES:
        cat, depth = queue.pop(0)
        if cat in seen_cats:
            continue
        seen_cats.add(cat)
        cont: dict = {}
        while yielded < scan_cap:
            try:
                data = _commons_api({
                    "generator": "categorymembers",
                    "gcmtitle": cat,
                    "gcmtype": "file|subcat" if depth < COMMONS_SUBCAT_DEPTH else "file",
                    "gcmlimit": "100",
                    "prop": "imageinfo",
                    "iiprop": "url|size|extmetadata",
                    **cont,
                })
            except Exception as e:
                print(f"  Commons API error on {cat!r}: {type(e).__name__}")
                break
            for page in (data.get("query") or {}).get("pages", {}).values():
                title = page.get("title", "")
                if title.startswith("Category:"):
                    queue.append((title, depth + 1))  # a subcategory to descend later
                    continue
                info = page.get("imageinfo")
                if info:
                    yield info[0]
                    yielded += 1
            cont = data.get("continue") or {}
            if not cont:
                break


def commons_collect_type(atype: str, budget: int, *, classifier, stall: "_StallTimer") -> int:
    """Stage up to `budget` Commons images for one aircraft type into the review pipeline."""
    category = COMMONS_CATEGORIES.get(atype)
    if not category or budget <= 0:
        return 0
    STAGING.mkdir(exist_ok=True)
    print(f"\n[Commons] {atype}: Category:{category!r}  (up to {budget})")
    added = 0
    # over-fetch: size/dupe filters drop some, so scan several times the budget
    for info in _commons_category_files(category, scan_cap=budget * 6 + 30):
        if added >= budget:
            break
        if stall.expired():
            print(f"  ({atype}) stall: no new Commons image in {stall.seconds}s")
            break
        image_url = info.get("url")
        if not image_url or image_url in _tried_urls:
            continue
        _tried_urls.add(image_url)
        if _has_reject_term(image_url, info.get("descriptionurl")):
            print(f"  skip (junk term): {image_url}")
            continue
        w0, h0 = int(info.get("width", 0) or 0), int(info.get("height", 0) or 0)
        if w0 and h0 and (w0 < MIN_WIDTH or h0 < MIN_HEIGHT):
            continue  # Commons reports true dimensions -- skip small files before downloading
        with get_session() as session:
            if _already_have(session, image_url):
                continue
        try:
            data = _commons_get(image_url)
        except requests.HTTPError as e:
            code = e.response.status_code if e.response is not None else "?"
            print(f"  skip (HTTP {code}): {image_url}")
            continue
        except Exception as e:
            print(f"  skip (download failed): {image_url}  [{type(e).__name__}]")
            continue
        # Record the license in the query field so it's visible during review.
        note = f"Commons [{_commons_license(info)}]"
        if _stage_image_bytes(data, image_url=image_url,
                              source_page_url=info.get("descriptionurl"),
                              source_title=None, query=note,
                              target_class=atype, classifier=classifier):
            added += 1
            stall.hit()
    return added


def prompt_for_limit(default: int = DEFAULT_LIMIT, hard_cap: int = HARD_CAP) -> int:
    """Ask how many photos to pull, so the agent never searches unbounded."""
    if not sys.stdin.isatty():          # non-interactive (piped/CI) -> use default
        print(f"No terminal for input; defaulting to {default} photos.")
        return default
    while True:
        raw = input(f"How many photos should the agent pull? "
                    f"[default {default}, max {hard_cap}]: ").strip()
        if not raw:
            return default
        try:
            n = int(raw)
        except ValueError:
            print("  Please enter a whole number.")
            continue
        if n <= 0:
            print("  Enter a positive number.")
            continue
        if n > hard_cap:
            print(f"  That's above the {hard_cap} ceiling; using {hard_cap}.")
            return hard_cap
        return n


def classify_pending(reclassify: bool = False) -> None:
    """Run the identifier over staged pending candidates.

    By default only fills in candidates that have no AI guess yet; with reclassify=True
    it re-scores ALL pending with the current (e.g. freshly retrained) model.
    """
    classifier = load_identifier()
    if classifier is None:
        return
    with get_session() as session:
        q = session.query(CandidateImage).filter(CandidateImage.status == PENDING)
        if not reclassify:
            q = q.filter(CandidateImage.ai_type.is_(None))
        todo = [(c.id, c.staging_path) for c in q.all()]
    if not todo:
        print("Nothing to classify (all pending already have a guess; use --reclassify to redo)."
              if not reclassify else "No pending candidates to classify.")
        return
    verb = "Re-classifying" if reclassify else "Classifying"
    print(f"{verb} {len(todo)} pending candidate(s)...")
    for cid, path in todo:
        try:
            img = Image.open(HERE / path).convert("RGB")
        except Exception:
            continue
        gtype, gscore, gscores = ai_guess(classifier, img)
        with get_session() as session:
            row = session.get(CandidateImage, cid)
            row.ai_type, row.ai_type_score = gtype, gscore
            row.ai_scores = json.dumps(gscores) if gscores else None
    print("Done. Review them (with AI guesses) via:  python review.py")


def _refresh_sources_csv() -> None:
    """Sync the committable provenance file after a run, so every newly-found image's source is
    captured in image_sources.csv without a manual step. Best-effort: a CSV write problem must
    never fail the crawl or lose the staged images (they're safe in the DB regardless)."""
    try:
        export_sources()
    except Exception as e:
        print(f"(couldn't update image_sources.csv: {type(e).__name__}; run "
              f"`python sources.py export` manually)")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Stage candidate US-fighter images for manual review.")
    parser.add_argument("--limit", type=int, default=None,
                        help="total photos to pull across all types (skips the prompt); capped at %d" % HARD_CAP)
    parser.add_argument("--only", nargs="*", default=None, metavar="TYPE",
                        help="restrict to these types (e.g. F22 F35); default is all")
    parser.add_argument("--fetch", type=int, default=40, help="search results to scan per query")
    parser.add_argument("--stall", type=int, default=STALL_TIMEOUT,
                        help="stop the whole run if no new image is staged within this many "
                             "seconds (default %d)" % STALL_TIMEOUT)
    parser.add_argument("--no-filter", action="store_true",
                        help="disable the aircraft-relevance filter on search results")
    parser.add_argument("--no-commons", action="store_true",
                        help="skip the automatic Wikimedia Commons pass after the DDG search")
    parser.add_argument("--classify-pending", action="store_true",
                        help="don't pull; just AI-classify already-staged pending candidates")
    parser.add_argument("--reclassify", action="store_true",
                        help="with --classify-pending: re-score ALL pending (e.g. after retraining)")
    args = parser.parse_args(argv)

    init_db()

    if args.classify_pending or args.reclassify:
        classify_pending(reclassify=args.reclassify)
        _refresh_sources_csv()
        return

    types = args.only or list(QUERIES_BY_TYPE)
    types = [t for t in types if t in QUERIES_BY_TYPE]
    if not types:
        print(f"No valid types. Choose from: {', '.join(QUERIES_BY_TYPE)}")
        return

    limit = args.limit if args.limit is not None else prompt_for_limit()
    limit = max(0, min(limit, HARD_CAP))
    # Load the identifier once so each pulled image gets an AI guess as it's staged.
    classifier = load_identifier()
    # Spread the total budget evenly across the requested types.
    per_type = max(1, limit // len(types))
    print(f"\nPulling up to {limit} photo(s) total across {len(types)} type(s) "
          f"(~{per_type} each): {', '.join(types)}")

    total = 0
    commons_staged = {}
    ddg_staged = {}
    stalled_out = False

    # Phase 1: Wikimedia Commons leads -- a clean, licensed, correctly-categorized source.
    # We prefer it and only fall back to DDG for whatever it can't fill per type.
    if not args.no_commons:
        print("\n=== Phase 1: Wikimedia Commons (clean, licensed source) ===")
        c_stall = _StallTimer(args.stall)
        for atype in types:
            if total >= limit:
                break
            budget = min(per_type, limit - total)
            c_stall.hit()  # fresh no-new-image window per type
            got = commons_collect_type(atype, budget, classifier=classifier, stall=c_stall)
            commons_staged[atype] = got
            total += got

    # Phase 2: DuckDuckGo fills whatever Commons couldn't reach per type. Now with a
    # blocked-domain filter that drops video-thumbnail / game-render / stock / wallpaper
    # junk before download, so the fallback is cleaner too.
    print("\n=== Phase 2: DuckDuckGo (fills the remainder) ===")
    d_stall = _StallTimer(args.stall)
    for atype in types:
        if total >= limit:
            break
        gap = min(per_type - commons_staged.get(atype, 0), limit - total)
        if gap <= 0:
            continue
        d_stall.hit()  # fresh no-new-image window per type
        got, stalled = collect_for_type(atype, gap, fetch=args.fetch,
                                        relevance_filter=not args.no_filter,
                                        classifier=classifier, stall=d_stall)
        ddg_staged[atype] = got
        total += got
        if stalled:
            stalled_out = True
            print(f"\nDDG stopping: {args.stall}s passed without a new image "
                  f"(remaining results were blocked, duplicates, or exhausted).")
            break

    print(f"\nStaged {total} new candidate(s) -- by type (Commons + DDG):")
    for atype in types:
        c = commons_staged.get(atype, 0)
        d = ddg_staged.get(atype, 0)
        short = "  <- under target; try --only %s to top it up" % atype if (c + d) < per_type else ""
        print(f"   {atype}: {c + d}   (Commons {c}, DDG {d}){short}")
    if stalled_out:
        print(f"(DDG stopped early on the {args.stall}s stall timer.)")

    # Keep the committable provenance record in sync with what was just staged.
    _refresh_sources_csv()
    print("\nReview them with:  python review.py")


if __name__ == "__main__":
    main()
