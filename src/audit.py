#!/usr/bin/env python3
"""Run the counterfactual visual-reliance audit for one vision-language model.

For every manifest item the model answers the same question under three
controlled visual conditions:

``clean``         ground-truth image
``blind_zero``    a solid black RGB image of identical size (text prior)
``shuffled_img``  a pixel-distinct image from the same category (plausible but
                  wrong visual context)

Predictions are appended to JSONL immediately and ``flush()``-ed, so a Colab
disconnect loses at most the in-flight sample.  Restarting skips every
``(sample_id, condition)`` pair already on disk.

The script never substitutes a fallback answer: if the output cannot be parsed
as exactly one of ``A``/``B``/``C``/``D``, ``pred`` is ``null`` and
``is_unparseable`` is ``true``.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from prepare_data import MAX_EDGE, sha256_file

CONDITIONS = ("clean", "blind_zero", "shuffled_img")
PROMPT_SUFFIX = "\nAnswer with a single letter (A, B, C, or D)."
MAX_NEW_TOKENS = 16
DEFAULT_SEED = 42


# --------------------------------------------------------------------------- #
# Answer parsing
# --------------------------------------------------------------------------- #
# R1: bare letter.  R2: bracketed / punctuated / emphasised letter, alone.
# R3: letter followed by a separator and prose ("A. A woman ...", "D: ...").
# R4: explicit answer phrase ("the answer is B", "Answer: C").
# R5: exactly one uppercase letter token anywhere in the output.
_R1 = re.compile(r"^[A-Da-d]$")
_R2 = re.compile(r"^[*_`']{0,2}\(?([A-Da-d])\)?[.):]?[*_`']{0,2}\.?$")
_R3 = re.compile(r"^\(?([A-D])\)?\s*[.:\-\u2013\u2014]\s+\S")
_R4 = re.compile(
    r"(?i)\b(?:final\s+)?(?:answer|option|choice)\b\s*(?:is|:)?\s*[\(\[]?([A-D])[\)\]]?\b"
)
_R5 = re.compile(r"\b([A-D])\b")


def parse_letter(raw_output: str | None) -> str | None:
    """Return the single letter the model chose, or ``None`` if ambiguous.

    ``None`` means "unparseable" and is never mapped onto a letter.  Rules are
    applied in order; R4/R5 require a *unique* letter, so an echoed option list
    ("Options: A, B, C, D") returns ``None`` instead of the first letter.
    """
    if raw_output is None:
        return None
    text = raw_output.strip()
    if not text:
        return None

    match = _R1.match(text)
    if match:
        return match.group(0).upper()

    match = _R2.match(text)
    if match:
        return match.group(1).upper()

    match = _R3.match(text)
    if match:
        return match.group(1).upper()

    for pattern in (_R4, _R5):
        found = {letter.upper() for letter in pattern.findall(text)}
        if len(found) == 1:
            return found.pop()
        if len(found) > 1:
            return None

    return None


# --------------------------------------------------------------------------- #
# Controls
# --------------------------------------------------------------------------- #
def make_blind_image(image: Image.Image) -> Image.Image:
    """Solid black RGB image with the same dimensions as ``image``."""
    width, height = image.size
    return Image.new("RGB", (width, height), (0, 0, 0))


def build_prompt(record: dict[str, Any]) -> str:
    """Verbatim MMStar question plus one fixed instruction suffix."""
    return f"{record['question_raw']}{PROMPT_SUFFIX}"


# --------------------------------------------------------------------------- #
# Model adapter
# --------------------------------------------------------------------------- #
def resolve_auto_class() -> tuple[Any, str]:
    """Return ``(auto_class, dtype_keyword)`` for the installed transformers.

    ``AutoModelForVision2Seq`` exists up to transformers 4.x and was removed in
    5.x, where ``AutoModelForImageTextToText`` is the replacement.  Verified
    against both families rather than assumed.
    """
    import transformers

    if hasattr(transformers, "AutoModelForVision2Seq"):
        return transformers.AutoModelForVision2Seq, "torch_dtype"
    if hasattr(transformers, "AutoModelForImageTextToText"):
        return transformers.AutoModelForImageTextToText, "dtype"
    raise RuntimeError(
        "installed transformers exposes neither AutoModelForVision2Seq nor "
        "AutoModelForImageTextToText"
    )


def detect_family(model: Any, processor: Any, model_id: str) -> str:
    """Identify the prompt/processor family ('qwen2_vl' or 'smolvlm')."""
    model_type = (getattr(getattr(model, "config", None), "model_type", "") or "").lower()
    processor_cls = type(processor).__name__.lower()
    haystack = f"{model_type}|{processor_cls}|{model_id.lower()}"
    if "idefics3" in haystack or "smolvlm" in haystack:
        return "smolvlm"
    if "qwen2_vl" in haystack or "qwen2vl" in haystack or "qwen2-vl" in haystack:
        return "qwen2_vl"
    raise ValueError(
        f"unrecognised model family for {model_id!r} "
        f"(model_type={model_type!r}, processor={type(processor).__name__})"
    )


def model_slug(model_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", model_id.lower()).strip("-")


def load_model(
    model_id: str, revision: str | None = None, verbose: bool = True
) -> dict[str, Any]:
    """Load processor + model in fp16 on CUDA (fp32 on CPU) with SDPA attention."""
    import torch
    from transformers import AutoProcessor

    auto_class, dtype_keyword = resolve_auto_class()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    processor = AutoProcessor.from_pretrained(model_id, revision=revision)

    load_kwargs: dict[str, Any] = {dtype_keyword: dtype, "low_cpu_mem_usage": True}
    requested_attn = "sdpa"
    try:
        model = auto_class.from_pretrained(
            model_id,
            revision=revision,
            attn_implementation=requested_attn,
            **load_kwargs,
        )
    except (TypeError, ValueError) as exc:
        requested_attn = "eager"
        print(
            f"warning: sdpa not available for {model_id} ({exc}); using eager",
            file=sys.stderr,
        )
        model = auto_class.from_pretrained(
            model_id,
            revision=revision,
            attn_implementation=requested_attn,
            **load_kwargs,
        )

    model.to(device)
    model.eval()

    family = detect_family(model, processor, model_id)
    info = {
        "model_id": model_id,
        "model_slug": model_slug(model_id),
        "model_revision": revision,
        "family": family,
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor()
        ),
        "dtype": str(dtype).replace("torch.", ""),
        "attn_implementation": getattr(model.config, "_attn_implementation", requested_attn),
        "torch_version": torch.__version__,
    }
    import transformers

    info["transformers_version"] = transformers.__version__
    if verbose:
        print(
            f"loaded {model_id} on {info['device']} ({info['device_name']}) "
            f"dtype={info['dtype']} attn={info['attn_implementation']} "
            f"family={family}",
            flush=True,
        )
    return {"model": model, "processor": processor, "family": family, "info": info}


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def render_prompt(processor: Any, prompt: str) -> str:
    """Apply the chat template without tokenising (tokenisation is the processor's job)."""
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": prompt}],
        }
    ]
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def prepare_inputs(processor: Any, family: str, text: str, image: Image.Image) -> Any:
    """Build model inputs; pass the processor output through unchanged."""
    kwargs: dict[str, Any] = {
        "text": [text],
        "images": [image],
        "return_tensors": "pt",
    }
    if family == "smolvlm":
        # Idefics3-based processors upscale to longest_edge=1536 by default, which
        # would defeat the max_edge=768 budget.  Cap explicitly.
        kwargs["size"] = {"longest_edge": MAX_EDGE}
    return processor(**kwargs)


def generate_one(
    bundle: dict[str, Any], image: Image.Image, prompt: str
) -> tuple[str, dict[str, Any]]:
    """Run one greedy generation and return ``(raw_output, diagnostics)``."""
    import torch

    model = bundle["model"]
    processor = bundle["processor"]
    device = model.device

    text = render_prompt(processor, prompt)
    inputs = prepare_inputs(processor, bundle["family"], text, image)
    inputs = inputs.to(device)
    prompt_length = int(inputs["input_ids"].shape[1])

    generate_kwargs: dict[str, Any] = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "temperature": None,
        "top_p": None,
        "num_beams": 1,
        "use_cache": True,
    }
    pad_token_id = getattr(processor.tokenizer, "pad_token_id", None)
    if pad_token_id is not None:
        generate_kwargs["pad_token_id"] = pad_token_id

    with torch.inference_mode():
        output = model.generate(**inputs, **generate_kwargs)

    new_tokens = output[:, prompt_length:]
    raw = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
    diagnostics = {
        "prompt_sha256": _sha256_text(text),
        "prompt_tokens": prompt_length,
        "generated_tokens": int(new_tokens.shape[1]),
    }
    return raw, diagnostics


def _sha256_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Manifest / results plumbing
# --------------------------------------------------------------------------- #
def verify_manifest(path: Path) -> dict[str, Any]:
    """Check a manifest against the SHA-256 recorded beside it.

    Returns ``{"verified": bool, "sha256": str, "reason": str}``.  A mismatch is
    fatal.  A *missing* or non-matching metadata file is not fatal -- a caller
    may legitimately audit a copied manifest -- but it must never be reported as
    a pass: the caller is told, and the status is written into the run metadata.
    """
    if not path.is_file():
        raise FileNotFoundError(f"manifest not found: {path}")

    actual = sha256_file(path)
    meta_path = path.parent / "manifest_meta.json"

    if not meta_path.is_file():
        return {
            "verified": False,
            "sha256": actual,
            "reason": f"{meta_path.name} not found next to the manifest",
        }

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {
            "verified": False,
            "sha256": actual,
            "reason": f"{meta_path.name} is not valid JSON ({exc})",
        }

    expected = meta.get("manifest_sha256")
    if meta.get("manifest_file") != path.name or not expected:
        return {
            "verified": False,
            "sha256": actual,
            "reason": f"{meta_path.name} does not describe {path.name}",
        }

    if actual != expected:
        raise ValueError(
            f"manifest hash mismatch for {path}: expected {expected}, got {actual}"
        )

    return {
        "verified": True,
        "sha256": actual,
        "reason": "sha256 matches manifest_meta.json",
    }


def load_manifest(path: Path) -> list[dict[str, Any]]:
    """Parse a manifest JSONL.  Integrity is checked separately, by design."""
    if not path.is_file():
        raise FileNotFoundError(f"manifest not found: {path}")

    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON ({exc})") from exc
    if not records:
        raise ValueError(f"{path}: manifest is empty")
    return records


def subsample(records: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    """Evenly spaced deterministic subset, so smoke tests span all categories."""
    if limit is None or limit >= len(records):
        return list(records)
    if limit < 1:
        raise ValueError("--limit must be >= 1")
    step = len(records) / float(limit)
    return [records[min(int(i * step), len(records) - 1)] for i in range(limit)]


def load_done_keys(path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not path.is_file():
        return done
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # tolerate a torn final line from a hard crash
            done.add((record.get("sample_id"), record.get("condition")))
    return done


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the counterfactual visual-reliance audit for one model."
    )
    parser.add_argument("--model-id", required=True, help="Hugging Face model id")
    parser.add_argument(
        "--manifest",
        default="data/mmstar_300.jsonl",
        help="manifest produced by prepare_data.py (default: data/mmstar_300.jsonl)",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=list(CONDITIONS),
        help=f"subset of: {' '.join(CONDITIONS)} (default: all three)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="evaluate only N evenly spaced samples (smoke testing)",
    )
    parser.add_argument(
        "--out-dir", default="results", help="results directory (default: results)"
    )
    parser.add_argument(
        "--revision", default=None, help="optional model revision (branch/tag/commit)"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed")
    return parser


def normalise_conditions(values: list[str]) -> list[str]:
    conditions: list[str] = []
    for value in values:
        for part in str(value).replace(",", " ").split():
            if part not in CONDITIONS:
                raise SystemExit(
                    f"unknown condition {part!r}; choose from {', '.join(CONDITIONS)}"
                )
            if part not in conditions:
                conditions.append(part)
    if "clean" not in conditions:
        raise SystemExit("'clean' is required: it is the reference condition")
    return conditions


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    conditions = normalise_conditions(args.conditions)

    seed_everything(args.seed)
    manifest_path = Path(args.manifest)

    # Integrity first: never append predictions to a stimulus set we cannot vouch for.
    manifest_status = verify_manifest(manifest_path)
    if manifest_status["verified"]:
        print(f"manifest: sha256 verified ({manifest_status['sha256'][:16]}...)", flush=True)
    else:
        print(
            f"warning: manifest integrity unverified -- {manifest_status['reason']} "
            f"(sha256 {manifest_status['sha256'][:16]}...); recorded in the run metadata",
            file=sys.stderr,
            flush=True,
        )

    records = subsample(load_manifest(manifest_path), args.limit)
    print(f"manifest: {args.manifest} -> {len(records)} samples", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = manifest_path.parent
    manifest_sha = manifest_status["sha256"]
    slug = model_slug(args.model_id)
    predictions_path = out_dir / f"{slug}_predictions.jsonl"
    run_meta_path = out_dir / f"{slug}_run_meta.json"

    done = load_done_keys(predictions_path)
    pending = [
        (record, condition)
        for record in records
        for condition in conditions
        if (record["sample_id"], condition) not in done
    ]
    print(
        f"conditions: {' '.join(conditions)} | already done: {len(done)} | "
        f"pending: {len(pending)}",
        flush=True,
    )
    if not pending:
        print("nothing to do", flush=True)
        return 0

    bundle = load_model(args.model_id, revision=args.revision)
    run_meta = {
        **bundle["info"],
        "manifest_file": manifest_path.name,
        "manifest_sha256": manifest_sha,
        "manifest_verified": bool(manifest_status["verified"]),
        "manifest_verification": manifest_status["reason"],
        "conditions": conditions,
        "max_new_tokens": MAX_NEW_TOKENS,
        "prompt_suffix": PROMPT_SUFFIX,
        "decoding": "greedy",
        "seed": args.seed,
        "max_edge": MAX_EDGE,
        "python_version": platform.python_version(),
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if run_meta_path.is_file():
        previous = json.loads(run_meta_path.read_text(encoding="utf-8"))
        for key in ("model_id", "manifest_sha256"):
            if previous.get(key) != run_meta.get(key):
                raise SystemExit(
                    f"{run_meta_path} was written for a different {key} "
                    f"({previous.get(key)!r} != {run_meta.get(key)!r}); "
                    "refusing to append incompatible predictions"
                )
    else:
        run_meta_path.write_text(
            json.dumps(run_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    from tqdm import tqdm

    progress = tqdm(total=len(pending), unit="sample", desc=slug)
    try:
        with open(predictions_path, "a", encoding="utf-8", newline="\n") as handle:
            for record, condition in pending:
                image = _resolve_image(record, condition, data_dir)
                prompt = build_prompt(record)

                started = time.perf_counter()
                raw, diagnostics = generate_one(bundle, image, prompt)
                latency_ms = (time.perf_counter() - started) * 1000.0

                pred = parse_letter(raw)
                row = {
                    "sample_id": record["sample_id"],
                    "index": record["index"],
                    "category": record["category"],
                    "l2_category": record["l2_category"],
                    "condition": condition,
                    "gold": record["gold"],
                    "raw_output": raw,
                    "pred": pred,
                    "is_correct": pred is not None and pred == record["gold"],
                    "is_unparseable": pred is None,
                    "latency_ms": round(latency_ms, 3),
                    "model_id": args.model_id,
                    "model_slug": slug,
                    "shuffled_index": record.get("shuffled_index"),
                    "manifest_sha256": manifest_sha,
                    **diagnostics,
                }
                handle.write(json.dumps(row, ensure_ascii=False))
                handle.write("\n")
                handle.flush()
                progress.update(1)
    finally:
        progress.close()
        del bundle
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    print(f"wrote {predictions_path}", flush=True)
    return 0


def _resolve_image(
    record: dict[str, Any], condition: str, data_dir: Path
) -> Image.Image:
    if condition == "clean":
        return Image.open(data_dir / record["image_path"]).convert("RGB")
    if condition == "shuffled_img":
        return Image.open(data_dir / record["shuffled_image_path"]).convert("RGB")
    clean = Image.open(data_dir / record["image_path"]).convert("RGB")
    return make_blind_image(clean)


if __name__ == "__main__":
    raise SystemExit(main())
