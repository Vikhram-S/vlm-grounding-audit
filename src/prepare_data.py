#!/usr/bin/env python3
"""Build the deterministic MMStar counterfactual-audit manifest.

Pipeline
--------
1. Load ``Lin-Chen/MMStar`` (config ``val``, split ``val``).
2. Parse the multiple-choice option block of every question.  MMStar uses
   *two* different grammars (see :func:`parse_options`), so parsing is
   dispatched instead of pattern-matched with a single regex.
3. Drop items whose options cannot be read unambiguously (fewer than four
   real options, placeholder ``"nan"`` text, duplicated option text, or a gold
   letter that does not point at a real option).
4. Draw ``--samples-per-cat`` items per ``category`` by SHA-256 ranking, which
   is reproducible across numpy/pandas versions (unlike RNG stream output).
5. Resize each selected image to ``max_edge=768``, convert to RGB and store it
   as PNG, hashing both the file bytes and the raw pixel buffer.
6. Build an intra-category derangement used as the ``shuffled_img`` control.
   The mapping is fixed-point free (``shuffled_index != index``), stays inside
   the category, and additionally refuses to pair two rows that carry
   pixel-identical images -- MMStar contains such pairs, and swapping them
   would make the "wrong" image identical to the clean one.
7. Write ``mmstar_{N}.jsonl`` and ``manifest_meta.json`` (which carries the
   SHA-256 of the JSONL bytes **and** a machine-independent
   ``stimulus_sha256``), after asserting every invariant.

Two hashes, two jobs
--------------------
``manifest_sha256`` covers the JSONL *bytes*, which embed each PNG's byte hash.
PNG container bytes depend on the Pillow/zlib build, so the same pixels can
produce different bytes on a different machine.  It is therefore a local
tamper check, not a cross-machine identity.

``stimulus_sha256`` covers only what defines the experiment: decoded pixel
hashes, question text, options, gold letter, image geometry and the
derangement.  It is stable across machines and is what ``report.py`` enforces.
``--images-only`` rebuilds the PNGs for a committed manifest and verifies every
decoded pixel hash against it, so a fresh clone can reproduce the stimuli
without regenerating (and thus invalidating) the committed manifest.

No metric, accuracy or model output is produced here; this script only
materialises the stimulus set.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

DATASET_ID = "Lin-Chen/MMStar"
DATASET_CONFIG = "val"
DATASET_SPLIT = "val"

MAX_EDGE = 768
CATEGORIES = (
    "coarse perception",
    "fine-grained perception",
    "instance reasoning",
    "logical reasoning",
    "math",
    "science & technology",
)

#: Option values that MMStar uses to pad 2- and 3-option items up to 4 slots.
PLACEHOLDER_OPTIONS = frozenset({"nan", "none", "null", ""})

#: Upper bound on derangement resampling attempts before the cyclic fallback.
MAX_DERANGE_ATTEMPTS = 1000

_INLINE_HEADER = re.compile(r"\nOptions:\s*")
_PAREN_HEADER = re.compile(r"\nChoices:\s*\n?")
_INLINE_SPLIT = re.compile(r",\s*(?=[A-D]:\s)")
_INLINE_ITEM = re.compile(r"([A-D]):\s?(.*)", re.S)
# No ``\s`` requirement after ')' -- MMStar contains "(D)8".
_PAREN_SPLIT = re.compile(r"\n(?=\([A-D]\))")
_PAREN_ITEM = re.compile(r"\(([A-D])\)\s?(.*)", re.S)


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def parse_options(question: str) -> tuple[dict[str, str] | None, str]:
    """Extract ``{letter: option_text}`` from an MMStar question string.

    Returns ``(options, format)`` on success and ``(None, format)`` when the
    block is malformed.  ``format`` is one of ``inline`` (``Options: A: ..``),
    ``paren`` (``Choices:\\n(A) ..``), ``paren_noheader`` (same, header missing)
    or ``unsupported``.

    Never guesses: a malformed block yields ``None`` rather than a partial map,
    because a partially parsed option set would silently corrupt the gold
    letter.
    """
    if not isinstance(question, str) or not question.strip():
        return None, "unsupported"

    text = question.replace("\r\n", "\n").replace("\r", "\n")

    if _INLINE_HEADER.search(text):
        body = _INLINE_HEADER.split(text, maxsplit=1)[1].strip()
        # A block that mixes "Options: A:" with "(A)" markers is malformed;
        # collapsing it would silently keep a single option and corrupt the map.
        if re.search(r"\n\([A-D]\)", body):
            return None, "inline"
        chunks = _INLINE_SPLIT.split(body)
        fmt = "inline"
        item_re = _INLINE_ITEM
    elif _PAREN_HEADER.search(text):
        body = _PAREN_HEADER.split(text, maxsplit=1)[1].strip()
        fmt = "paren"
        item_re = _PAREN_ITEM
        chunks = _PAREN_SPLIT.split(body)
    else:
        idx = text.find("\n(A)")
        if idx < 0:
            return None, "unsupported"
        body = text[idx + 1 :].strip()
        fmt = "paren_noheader"
        item_re = _PAREN_ITEM
        chunks = _PAREN_SPLIT.split(body)

    options: dict[str, str] = {}
    for chunk in chunks:
        match = item_re.match(chunk.strip())
        if not match:
            return None, fmt
        letter = match.group(1)
        if letter in options:  # duplicate letter -> ambiguous block
            return None, fmt
        options[letter] = match.group(2).strip()
    return options, fmt


def split_question_stem(question: str, option_format: str) -> str:
    """Return the question text with the option block removed (for display)."""
    text = question.replace("\r\n", "\n").replace("\r", "\n")
    if option_format == "inline":
        return _INLINE_HEADER.split(text, maxsplit=1)[0].strip()
    if option_format == "paren":
        return _PAREN_HEADER.split(text, maxsplit=1)[0].strip()
    idx = text.find("\n(A)")
    return text[:idx].strip() if idx >= 0 else text.strip()


def is_placeholder(option_text: str) -> bool:
    return option_text.strip().lower() in PLACEHOLDER_OPTIONS


def eligibility(question: str, answer: str) -> tuple[dict[str, str] | None, str, str]:
    """Decide whether an item is a usable 4-option MCQ.

    Returns ``(options, format, reason)``; ``reason`` is ``"ok"`` when usable,
    otherwise a short machine-readable rejection code.  Rejections are counted
    and reported in the manifest metadata -- never silently dropped.
    """
    options, fmt = parse_options(question)
    if options is None:
        return None, fmt, "unparsed_grammar"
    if sorted(options) != ["A", "B", "C", "D"]:
        return None, fmt, "letter_set_incomplete"

    real = {k: v for k, v in options.items() if not is_placeholder(v)}
    if len(real) < 4:
        return None, fmt, "lt4_real_options"

    normalised = [v.strip().casefold() for v in real.values()]
    if len(set(normalised)) < 4:
        return None, fmt, "duplicate_option_text"

    answer = (answer or "").strip()
    if answer not in real:
        return None, fmt, "gold_not_in_options"

    return options, fmt, "ok"


# --------------------------------------------------------------------------- #
# Deterministic ranking / selection
# --------------------------------------------------------------------------- #
def rank_key(seed: int, salt: str, index: int) -> str:
    """Stable pseudo-random sort key (independent of RNG implementation)."""
    return hashlib.sha256(f"{seed}|{salt}|{index}".encode("utf-8")).hexdigest()


def select_per_category(
    pools: dict[str, list[dict[str, Any]]], per_category: int, seed: int
) -> list[dict[str, Any]]:
    """Pick ``per_category`` items per category by SHA-256 rank."""
    selected: list[dict[str, Any]] = []
    for category in CATEGORIES:
        pool = pools.get(category, [])
        if len(pool) < per_category:
            raise ValueError(
                f"category {category!r}: only {len(pool)} eligible items, "
                f"need {per_category}"
            )
        ordered = sorted(pool, key=lambda r: rank_key(seed, "select", r["index"]))
        selected.extend(ordered[:per_category])
    selected.sort(key=lambda r: (CATEGORIES.index(r["category"]), r["index"]))
    return selected


def _mapping_if_valid(
    base: list[dict[str, Any]], perm: list[dict[str, Any]]
) -> dict[int, int] | None:
    """Return ``{index: shuffled_index}`` if ``perm`` is a valid derangement."""
    mapping: dict[int, int] = {}
    used: set[int] = set()
    for src, dst in zip(base, perm):
        if dst["index"] == src["index"]:
            return None
        if dst["category"] != src["category"]:
            return None
        if dst["pixel_sha256"] == src["pixel_sha256"]:
            return None
        if dst["index"] in used:
            return None
        used.add(dst["index"])
        mapping[src["index"]] = dst["index"]
    if len(mapping) != len(base) or len(used) != len(base):
        return None
    return mapping


def build_derangement(
    records: list[dict[str, Any]], seed: int
) -> tuple[dict[int, int], int]:
    """Build a fixed-point-free, pixel-distinct, intra-category derangement.

    Returns ``(mapping, attempts)``.  Seeded Fisher-Yates is retried with a
    deterministic seed ladder; if no draw succeeds, a cyclic-shift scan is used.
    Raises ``RuntimeError`` rather than emitting an invalid control.
    """
    n = len(records)
    if n < 2:
        raise ValueError("a derangement needs at least two records")
    category = records[0]["category"]
    if any(r["category"] != category for r in records):
        raise ValueError("derangement input must be a single category")

    base = sorted(records, key=lambda r: rank_key(seed, "derange", r["index"]))

    for attempt in range(MAX_DERANGE_ATTEMPTS):
        rng = random.Random(f"{seed}|derange|{category}|{attempt}")
        perm = list(base)
        rng.shuffle(perm)
        mapping = _mapping_if_valid(base, perm)
        if mapping is not None:
            return mapping, attempt

    half = n // 2
    order = list(range(half + 1, n)) + list(range(1, half + 1))
    for k in order:
        perm = [base[(i + k) % n] for i in range(n)]
        mapping = _mapping_if_valid(base, perm)
        if mapping is not None:
            return mapping, MAX_DERANGE_ATTEMPTS

    raise RuntimeError(
        f"could not build a valid derangement for category {category!r}"
    )


# --------------------------------------------------------------------------- #
# Image handling
# --------------------------------------------------------------------------- #
def resize_max_edge(image: Image.Image, max_edge: int = MAX_EDGE) -> Image.Image:
    """Downscale so that ``max(width, height) <= max_edge``; never upscale."""
    width, height = image.size
    longest = max(width, height)
    if longest <= max_edge:
        return image
    scale = max_edge / float(longest)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    try:
        resample = Image.Resampling.BICUBIC
    except AttributeError:  # Pillow < 9.1
        resample = Image.BICUBIC
    return image.resize(new_size, resample)


def pixel_sha256(image: Image.Image) -> str:
    """SHA-256 over the raw RGB buffer (size-prefixed, so shapes cannot collide)."""
    width, height = image.size
    digest = hashlib.sha256(f"{width}x{height}:".encode("ascii"))
    digest.update(image.convert("RGB").tobytes())
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


#: Fields that define the stimulus set.  ``image_sha256`` is deliberately
#: excluded: it hashes PNG *container* bytes, which depend on the Pillow/zlib
#: build.  ``pixel_sha256`` carries the actual image content instead.
STIMULUS_FIELDS = (
    "sample_id",
    "index",
    "category",
    "l2_category",
    "source",
    "question_raw",
    "question_stem",
    "options",
    "gold",
    "option_format",
    "pixel_sha256",
    "image_size",
    "orig_image_size",
    "orig_image_mode",
    "shuffled_index",
    "shuffled_pixel_sha256",
)


def stimulus_digest(records: Iterable[dict[str, Any]]) -> str:
    """Canonical digest of the experiment's stimuli, independent of PNG bytes.

    Two manifests generated on different operating systems with different
    Pillow/zlib builds produce the same digest iff they present the same
    decoded pixels, questions, options, gold answers, geometry and derangement.
    Ordering is by ``sample_id`` so file order cannot change the digest.
    """
    ordered = sorted(records, key=lambda r: r["sample_id"])
    digest = hashlib.sha256()
    for record in ordered:
        payload = {field: record.get(field) for field in STIMULUS_FIELDS}
        digest.update(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


def _pil_from_field(field: Any) -> Image.Image:
    """Accept a decoded PIL image, a HF ``{"bytes": ...}`` dict, or a path dict."""
    if isinstance(field, Image.Image):
        return field
    if isinstance(field, dict):
        if field.get("bytes") is not None:
            return Image.open(io.BytesIO(field["bytes"]))
        if field.get("path"):
            return Image.open(field["path"])
    if isinstance(field, (bytes, bytearray)):
        return Image.open(io.BytesIO(field))
    raise TypeError(f"unsupported image field of type {type(field)!r}")


# --------------------------------------------------------------------------- #
# Invariants
# --------------------------------------------------------------------------- #
def validate_selection(
    records: list[dict[str, Any]], per_category: int
) -> None:
    """Fail loudly if the manifest violates any contract."""
    if not records:
        raise AssertionError("empty manifest")

    ids = [r["index"] for r in records]
    if len(set(ids)) != len(ids):
        raise AssertionError("duplicate indices in manifest")

    counts = Counter(r["category"] for r in records)
    if set(counts) != set(CATEGORIES):
        raise AssertionError(f"unexpected category set: {sorted(counts)}")
    for category, count in counts.items():
        if count != per_category:
            raise AssertionError(
                f"category {category!r} has {count} samples, expected {per_category}"
            )

    by_index = {r["index"]: r for r in records}
    targets: dict[int, int] = {}
    for record in records:
        target = record["shuffled_index"]
        if target == record["index"]:
            raise AssertionError(f"fixed point at index {record['index']}")
        if target not in by_index:
            raise AssertionError(f"shuffled index {target} missing from manifest")
        other = by_index[target]
        if other["category"] != record["category"]:
            raise AssertionError(
                f"cross-category swap {record['index']} -> {target}"
            )
        if other["pixel_sha256"] == record["pixel_sha256"]:
            raise AssertionError(
                f"pixel-identical swap {record['index']} -> {target}"
            )
        targets[record["index"]] = target

    if len(set(targets.values())) != len(targets) or set(targets.values()) != set(ids):
        raise AssertionError("shuffled mapping is not a bijection")

    for record in records:
        if sorted(record["options"]) != ["A", "B", "C", "D"]:
            raise AssertionError(f"bad option set at index {record['index']}")
        values = [v.strip().casefold() for v in record["options"].values()]
        if len(set(values)) != 4:
            raise AssertionError(f"duplicate option text at index {record['index']}")
        if any(is_placeholder(v) for v in record["options"].values()):
            raise AssertionError(f"placeholder option at index {record['index']}")
        if record["gold"] not in record["options"]:
            raise AssertionError(f"gold outside options at index {record['index']}")


def validate_images(records: Iterable[dict[str, Any]], out_dir: Path) -> None:
    """Every written PNG must exist, be RGB, and stay inside the edge cap."""
    for record in records:
        path = out_dir / record["image_path"]
        if not path.is_file():
            raise AssertionError(f"missing image {path}")
        with Image.open(path) as image:
            if image.mode != "RGB":
                raise AssertionError(f"{path} is {image.mode}, expected RGB")
            if max(image.size) > MAX_EDGE:
                raise AssertionError(f"{path} exceeds max_edge={MAX_EDGE}")


# --------------------------------------------------------------------------- #
# Manifest assembly
# --------------------------------------------------------------------------- #
def _as_int(value: Any) -> int:
    return int(value)


def _as_str(value: Any) -> str:
    return "" if value is None else str(value)


def collect_rows(dataset: Any) -> tuple[list[dict[str, Any]], Counter, dict[str, int]]:
    """Read metadata columns only -- images are decoded later, for 300 rows."""
    columns = {
        "index": dataset["index"],
        "question": dataset["question"],
        "answer": dataset["answer"],
        "category": dataset["category"],
        "l2_category": dataset["l2_category"],
        "meta_info": dataset["meta_info"],
    }
    total = len(columns["index"])

    rows: list[dict[str, Any]] = []
    rejections: Counter = Counter()
    pools: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for position in range(total):
        question = _as_str(columns["question"][position])
        answer = _as_str(columns["answer"][position]).strip()
        category = _as_str(columns["category"][position])
        options, fmt, reason = eligibility(question, answer)
        if reason != "ok":
            rejections[reason] += 1
            continue
        meta = columns["meta_info"][position] or {}
        row = {
            "index": _as_int(columns["index"][position]),
            # Row position is tracked separately: never assume index == position.
            "_position": position,
            "question_raw": question,
            "question_stem": split_question_stem(question, fmt),
            "options": options,
            "gold": answer,
            "option_format": fmt,
            "category": category,
            "l2_category": _as_str(columns["l2_category"][position]),
            "source": _as_str(meta.get("source", "")),
        }
        rows.append(row)
        pools[category].append(row)

    return rows, rejections, {k: len(v) for k, v in pools.items()}


def materialise(
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from datasets import load_dataset  # local import: keeps --help fast

    out_dir = Path(args.out_dir)
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(
        DATASET_ID, DATASET_CONFIG, split=DATASET_SPLIT, revision=args.revision
    )
    rows, rejections, pool_sizes = collect_rows(dataset)

    per_category = args.samples_per_cat
    pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        pools[row["category"]].append(row)
    selected = select_per_category(pools, per_category, args.seed)

    # Decode, resize, save, hash -- only the selected rows.
    for position, row in enumerate(selected):
        source = _pil_from_field(dataset[row["_position"]]["image"])
        rgb = source.convert("RGB")
        resized = resize_max_edge(rgb, MAX_EDGE)
        filename = f"{row['index']:04d}.png"
        path = image_dir / filename
        resized.save(path, format="PNG", optimize=False)
        row["image_path"] = f"images/{filename}"
        row["image_sha256"] = sha256_file(path)
        row["pixel_sha256"] = pixel_sha256(resized)
        row["image_size"] = list(resized.size)
        row["orig_image_size"] = list(source.size)
        row["orig_image_mode"] = source.mode
        if (position + 1) % 50 == 0:
            print(f"  images: {position + 1}/{len(selected)}", flush=True)

    # Derangement per category.
    attempt_log: dict[str, int] = {}
    for category in CATEGORIES:
        group = [r for r in selected if r["category"] == category]
        mapping, attempts = build_derangement(group, args.seed)
        attempt_log[category] = attempts
        by_index = {r["index"]: r for r in group}
        for record in group:
            target = by_index[mapping[record["index"]]]
            record["shuffled_index"] = target["index"]
            record["shuffled_image_path"] = target["image_path"]
            record["shuffled_pixel_sha256"] = target["pixel_sha256"]

    validate_selection(selected, per_category)
    validate_images(selected, out_dir)

    records = []
    for row in selected:
        records.append(
            {
                "sample_id": f"mmstar:{row['index']:04d}",
                "index": row["index"],
                "category": row["category"],
                "l2_category": row["l2_category"],
                "source": row["source"],
                "question_raw": row["question_raw"],
                "question_stem": row["question_stem"],
                "options": row["options"],
                "gold": row["gold"],
                "option_format": row["option_format"],
                "image_path": row["image_path"],
                "image_sha256": row["image_sha256"],
                "pixel_sha256": row["pixel_sha256"],
                "image_size": row["image_size"],
                "orig_image_size": row["orig_image_size"],
                "orig_image_mode": row["orig_image_mode"],
                "shuffled_index": row["shuffled_index"],
                "shuffled_sample_id": f"mmstar:{row['shuffled_index']:04d}",
                "shuffled_image_path": row["shuffled_image_path"],
                "shuffled_pixel_sha256": row["shuffled_pixel_sha256"],
            }
        )

    manifest_path = out_dir / f"mmstar_{len(records)}.jsonl"
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True))
            handle.write("\n")

    manifest_sha256 = sha256_file(manifest_path)
    images_digest = hashlib.sha256()
    for record in sorted(records, key=lambda r: r["index"]):
        images_digest.update(f"{record['index']}:{record['image_sha256']}\n".encode())

    l2_histogram: dict[str, dict[str, int]] = {}
    for category in CATEGORIES:
        counts = Counter(
            r["l2_category"] for r in records if r["category"] == category
        )
        l2_histogram[category] = dict(sorted(counts.items()))

    sampling = {
        "dataset": DATASET_ID,
        "config": DATASET_CONFIG,
        "split": DATASET_SPLIT,
        "dataset_revision": _resolve_revision(args.revision),
        "seed": args.seed,
        "samples_per_category": per_category,
        "n_samples": len(records),
        "max_edge": MAX_EDGE,
        "image_format": "PNG",
        "image_mode": "RGB",
        "resample": "BICUBIC",
        "exif_transpose": False,
        "selection": "sha256_rank_within_category",
        "derangement": "seeded_fisher_yates_with_cyclic_fallback",
    }
    sampling_config_sha256 = hashlib.sha256(
        json.dumps(sampling, sort_keys=True).encode("utf-8")
    ).hexdigest()

    meta = {
        **sampling,
        "categories": list(CATEGORIES),
        "manifest_file": manifest_path.name,
        "manifest_sha256": manifest_sha256,
        "stimulus_sha256": stimulus_digest(records),
        "images_sha256": images_digest.hexdigest(),
        "sampling_config_sha256": sampling_config_sha256,
        "pool_sizes_before_exclusion": len(dataset),
        "eligible_pool_per_category": {
            category: pool_sizes.get(category, 0) for category in CATEGORIES
        },
        "exclusions": dict(sorted(rejections.items())),
        "derange_attempts": attempt_log,
        "realized_l2_histogram": l2_histogram,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    meta_path = out_dir / "manifest_meta.json"
    with open(meta_path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")

    return records, meta


def _resolve_revision(revision: str | None) -> str | None:
    """Best-effort dataset commit SHA for provenance (never blocks the build)."""
    try:
        from huggingface_hub import HfApi

        info = HfApi().dataset_info(DATASET_ID, revision=revision)
        return info.sha
    except Exception as exc:  # noqa: BLE001 - provenance only
        print(f"warning: could not resolve dataset revision ({exc})", file=sys.stderr)
        return revision


# --------------------------------------------------------------------------- #
# Images-only rebuild (keeps a committed manifest byte-identical)
# --------------------------------------------------------------------------- #
def read_manifest(path: Path) -> list[dict[str, Any]]:
    """Read a manifest JSONL without importing the audit module."""
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_number}: invalid JSON ({exc})") from exc
    if not records:
        raise SystemExit(f"{path}: manifest is empty")
    return records


def rebuild_images_from_manifest(args: argparse.Namespace) -> int:
    """Rebuild ``data/images`` for a committed manifest and verify every pixel.

    The manifest is never rewritten, so its byte hash stays valid.  PNG
    container bytes may still differ from the recorded ``image_sha256`` when the
    local Pillow/zlib build differs; that is reported, not treated as failure.
    Any difference in decoded pixels, geometry or source image is fatal.
    """
    from datasets import load_dataset  # local import: keeps --help fast

    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        raise SystemExit(f"manifest not found: {manifest_path}")
    out_dir = manifest_path.parent
    meta_path = out_dir / "manifest_meta.json"
    if not meta_path.is_file():
        raise SystemExit(f"{meta_path} not found; cannot verify a manifest without it")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("manifest_file") != manifest_path.name:
        raise SystemExit(
            f"{meta_path} describes {meta.get('manifest_file')!r}, "
            f"not {manifest_path.name!r}"
        )
    manifest_sha = sha256_file(manifest_path)
    if meta.get("manifest_sha256") != manifest_sha:
        raise SystemExit(
            f"manifest hash mismatch: {meta_path} records "
            f"{meta.get('manifest_sha256')}, file hashes to {manifest_sha}"
        )

    records = read_manifest(manifest_path)
    digest = stimulus_digest(records)
    recorded_digest = meta.get("stimulus_sha256")
    if recorded_digest is not None and recorded_digest != digest:
        raise SystemExit(
            "stimulus digest mismatch: manifest_meta.json records "
            f"{recorded_digest}, manifest contents hash to {digest}. "
            "Refusing to attach images to a different stimulus set."
        )
    if recorded_digest is None:
        meta["stimulus_sha256"] = digest
        with open(meta_path, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(meta, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        print(f"recorded stimulus_sha256={digest} in {meta_path}", flush=True)

    revision = args.revision or meta.get("dataset_revision")
    print(
        f"Loading {DATASET_ID} ({DATASET_CONFIG}/{DATASET_SPLIT}" +
        (f", revision {revision}" if revision else "") + ") ...",
        flush=True,
    )
    dataset = load_dataset(
        DATASET_ID, DATASET_CONFIG, split=DATASET_SPLIT, revision=revision
    )

    index_to_position: dict[int, int] = {}
    for position, index in enumerate(dataset["index"]):
        index_to_position[int(index)] = position
    if len(index_to_position) != len(dataset):
        raise SystemExit("dataset contains duplicate index values; cannot map records")

    byte_drift = 0
    for number, record in enumerate(records, start=1):
        position = index_to_position.get(record["index"])
        if position is None:
            raise SystemExit(
                f"{record['sample_id']}: index {record['index']} not in the dataset"
            )

        source = _pil_from_field(dataset[position]["image"])
        if list(source.size) != record["orig_image_size"]:
            raise SystemExit(
                f"{record['sample_id']}: source image is {list(source.size)}, "
                f"manifest records {record['orig_image_size']}"
            )
        if source.mode != record["orig_image_mode"]:
            raise SystemExit(
                f"{record['sample_id']}: source mode is {source.mode!r}, "
                f"manifest records {record['orig_image_mode']!r}"
            )

        resized = resize_max_edge(source.convert("RGB"), MAX_EDGE)
        if list(resized.size) != record["image_size"]:
            raise SystemExit(
                f"{record['sample_id']}: resized image is {list(resized.size)}, "
                f"manifest records {record['image_size']}"
            )
        actual_pixels = pixel_sha256(resized)
        if actual_pixels != record["pixel_sha256"]:
            raise SystemExit(
                f"{record['sample_id']}: decoded pixels hash to {actual_pixels}, "
                f"manifest records {record['pixel_sha256']}. The resize pipeline "
                "is not reproducing the committed stimulus."
            )

        path = out_dir / record["image_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        resized.save(path, format="PNG", optimize=False)
        with Image.open(path) as written:
            if pixel_sha256(written) != record["pixel_sha256"]:
                raise SystemExit(
                    f"{record['sample_id']}: PNG round-trip changed the pixels"
                )
        if sha256_file(path) != record["image_sha256"]:
            byte_drift += 1

        if number % 50 == 0:
            print(f"  images: {number}/{len(records)}", flush=True)

    print(f"verified {len(records)} images against {manifest_path.name}", flush=True)
    print(f"stimulus_sha256: {digest}", flush=True)
    print(
        f"PNG container bytes differ from the committed hashes for "
        f"{byte_drift}/{len(records)} images (encoder-dependent); decoded pixels "
        "are identical.",
        flush=True,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the deterministic MMStar counterfactual audit manifest."
    )
    parser.add_argument(
        "--samples-per-cat",
        type=int,
        default=50,
        help="items per category (default: 50; 6 categories -> 300 samples)",
    )
    parser.add_argument("--seed", type=int, default=42, help="sampling seed (default: 42)")
    parser.add_argument("--out-dir", default="data", help="output directory (default: data)")
    parser.add_argument(
        "--revision",
        default=None,
        help="optional dataset revision (branch/tag/commit) to pin",
    )
    parser.add_argument(
        "--images-only",
        action="store_true",
        help=(
            "rebuild data/images for an existing manifest, verify every decoded "
            "pixel hash, and leave the manifest itself untouched"
        ),
    )
    parser.add_argument(
        "--manifest",
        default="data/mmstar_300.jsonl",
        help="manifest used by --images-only (default: data/mmstar_300.jsonl)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.images_only:
        return rebuild_images_from_manifest(args)
    if args.samples_per_cat < 1:
        raise SystemExit("--samples-per-cat must be >= 1")

    print(f"Loading {DATASET_ID} ({DATASET_CONFIG}/{DATASET_SPLIT}) ...", flush=True)
    records, meta = materialise(args)

    print("\nManifest built")
    print(f"  samples            : {meta['n_samples']} ({args.samples_per_cat} / category)")
    print(f"  eligible pool      : {sum(meta['eligible_pool_per_category'].values())}")
    print(f"  exclusions         : {meta['exclusions'] or '{}'}")
    print(f"  manifest           : {Path(args.out_dir) / meta['manifest_file']}")
    print(f"  manifest_sha256    : {meta['manifest_sha256']}")
    print(f"  images_sha256      : {meta['images_sha256']}")
    print(f"  meta_sha256        : {sha256_file(Path(args.out_dir) / 'manifest_meta.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
