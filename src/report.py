#!/usr/bin/env python3
"""Aggregate audit predictions into verified statistics and README tables.

Definitions (``N`` paired samples, ``g_i`` gold, ``p_{i,c}`` prediction in
condition ``c``, ``correct_{i,c} = 1[p_{i,c} = g_i]``; an unparseable prediction
counts as incorrect):

    Acc(c)      = (1/N) * sum_i correct_{i,c}
    Delta_vis   = Acc(clean) - max(Acc(blind_zero), Acc(shuffled_img))

``Delta_vis`` is reported with a paired percentile bootstrap CI (2000
resamples, seed 42).  The same resample indices are reused for all conditions,
because resampling each condition independently would destroy the pairing.
The ``clean`` vs ``shuffled_img`` comparison uses the paired exact McNemar
test (two-sided binomial on the discordant pairs).

Every number written to ``README.md`` comes from this script and nowhere else.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

RESULTS_START = "<!-- RESULTS_START -->"
RESULTS_END = "<!-- RESULTS_END -->"

CONDITION_ORDER = ("clean", "blind_zero", "shuffled_img")
CONTROL_CONDITIONS = ("blind_zero", "shuffled_img")
CONDITION_LABELS = {
    "clean": "Clean",
    "blind_zero": "Blind (zero)",
    "shuffled_img": "Shuffled",
}
LETTERS = ("A", "B", "C", "D")

N_BOOT = 2000
BOOT_SEED = 42


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def _as_floats(values: Sequence[Any]) -> np.ndarray:
    return np.asarray([1.0 if bool(v) else 0.0 for v in values], dtype=np.float64)


def bootstrap_delta_ci(
    clean: Sequence[Any],
    controls: Sequence[Sequence[Any]],
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Paired percentile bootstrap CI for ``Delta_vis``.

    ``controls`` is a sequence of per-sample correctness arrays (one per
    non-informative condition).  ``Delta_vis`` is the clean accuracy minus the
    *best* control accuracy, so it is a conservative lower bound on visual
    reliance.
    """
    if not controls:
        raise ValueError("bootstrap_delta_ci needs at least one control condition")

    n = len(clean)
    if n == 0:
        raise ValueError("empty sample set")
    if any(len(c) != n for c in controls):
        raise ValueError("all condition arrays must be the same length")

    clean_arr = _as_floats(clean)
    control_arrs = [_as_floats(c) for c in controls]

    rng = np.random.default_rng(seed)
    index = rng.integers(0, n, size=(n_boot, n))

    clean_acc = clean_arr[index].mean(axis=1)
    control_acc = np.max(np.stack([c[index].mean(axis=1) for c in control_arrs]), axis=0)
    deltas = clean_acc - control_acc

    observed = float(clean_arr.mean() - max(c.mean() for c in control_arrs))
    low, high = np.quantile(deltas, [0.025, 0.975])
    return {
        "value": observed,
        "ci_low": float(low),
        "ci_high": float(high),
        "n": int(n),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def mcnemar_exact(
    clean: Sequence[Any], shuffled: Sequence[Any]
) -> dict[str, Any]:
    """Paired exact McNemar test (two-sided) between two binary arrays."""
    if len(clean) != len(shuffled):
        raise ValueError("paired arrays must have the same length")

    b = sum(1 for a, s in zip(clean, shuffled) if a and not s)
    c = sum(1 for a, s in zip(clean, shuffled) if not a and s)
    n = b + c

    if n == 0:
        p_value = 1.0
    else:
        tail = sum(math.comb(n, k) for k in range(min(b, c) + 1))
        p_value = min(1.0, 2.0 * tail / (2.0**n))

    return {
        "b": int(b),
        "c": int(c),
        "n_discordant": int(n),
        "p_value": float(p_value),
        "method": "exact_binomial_two_sided",
    }


def _correct(record: dict[str, Any]) -> bool:
    """Recompute correctness from the stored prediction (single source of truth)."""
    pred = record.get("pred")
    return pred is not None and pred == record.get("gold")


def _accuracy(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0, "n_correct": 0, "n_parsed": 0, "accuracy": None}
    correct = sum(1 for r in rows if _correct(r))
    parsed = sum(1 for r in rows if r.get("pred") is not None)
    return {
        "n": len(rows),
        "n_correct": int(correct),
        "n_parsed": int(parsed),
        "accuracy": correct / len(rows),
    }


def _letter_skew(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0, "counts": {}, "pct": {}}
    counts = Counter(r.get("pred") for r in rows)
    tally = {letter: int(counts.get(letter, 0)) for letter in LETTERS}
    unparseable = int(counts.get(None, 0))
    total = len(rows)
    pct = {letter: 100.0 * tally[letter] / total for letter in LETTERS}
    pct["unparseable"] = 100.0 * unparseable / total
    return {
        "n": total,
        "counts": {**tally, "unparseable": unparseable},
        "pct": pct,
    }


def summarise_model(
    slug: str,
    records: Sequence[dict[str, Any]],
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Compute every reported metric for one model."""
    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_sample: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for record in records:
        by_condition[record["condition"]].append(record)
        per_sample[record["sample_id"]][record["condition"]] = record

    conditions = [c for c in CONDITION_ORDER if c in by_condition]
    if "clean" not in conditions:
        raise ValueError(f"{slug}: predictions contain no 'clean' condition")

    overall = {c: _accuracy(by_condition[c]) for c in conditions}

    categories = sorted({r["category"] for r in records})
    per_category: dict[str, dict[str, Any]] = {}
    for category in categories:
        per_category[category] = {
            c: _accuracy([r for r in by_condition[c] if r["category"] == category])
            for c in conditions
        }

    controls = [c for c in CONTROL_CONDITIONS if c in conditions]
    delta_vis: dict[str, Any] | None = None
    n_paired = 0
    if controls:
        needed = ["clean", *controls]
        paired_ids = [
            sid for sid in sorted(per_sample) if all(c in per_sample[sid] for c in needed)
        ]
        n_paired = len(paired_ids)
        if paired_ids:
            arrays = {
                c: [_correct(per_sample[sid][c]) for sid in paired_ids] for c in needed
            }
            delta_vis = bootstrap_delta_ci(
                arrays["clean"], [arrays[c] for c in controls], n_boot=n_boot, seed=seed
            )
            delta_vis["controls"] = controls

    mcnemar: dict[str, Any] | None = None
    if "shuffled_img" in conditions:
        needed = ["clean", "shuffled_img"]
        paired_ids = [
            sid for sid in sorted(per_sample) if all(c in per_sample[sid] for c in needed)
        ]
        if paired_ids:
            clean_arr = [_correct(per_sample[sid]["clean"]) for sid in paired_ids]
            shuffled_arr = [_correct(per_sample[sid]["shuffled_img"]) for sid in paired_ids]
            mcnemar = mcnemar_exact(clean_arr, shuffled_arr)
            mcnemar["n_pairs"] = len(paired_ids)

    per_category_delta: dict[str, float | None] = {}
    if controls:
        for category in categories:
            clean_rows = [
                r for r in by_condition["clean"] if r["category"] == category
            ]
            control_rows = {
                c: [r for r in by_condition[c] if r["category"] == category]
                for c in controls
            }
            if not clean_rows or any(not rows for rows in control_rows.values()):
                per_category_delta[category] = None
                continue
            clean_acc = sum(1 for r in clean_rows if _correct(r)) / len(clean_rows)
            best_control = max(
                sum(1 for r in rows if _correct(r)) / len(rows)
                for rows in control_rows.values()
            )
            per_category_delta[category] = clean_acc - best_control

    return {
        "model_slug": slug,
        "model_id": next((r.get("model_id") for r in records if r.get("model_id")), slug),
        "conditions": conditions,
        "overall": overall,
        "per_category": per_category,
        "per_category_delta_vis": per_category_delta,
        "delta_vis": delta_vis,
        "mcnemar": mcnemar,
        "letter_skew": {c: _letter_skew(by_condition[c]) for c in conditions},
        "n_samples": len(per_sample),
        "n_paired": n_paired,
    }


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #
def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100.0 * value:.1f}"


def _interval(low: float | None, high: float | None) -> str:
    if low is None or high is None:
        return "n/a"
    return f"[{100.0 * low:.1f}, {100.0 * high:.1f}]"


def _p_value(value: float) -> str:
    return "< 0.001" if value < 0.001 else f"= {value:.3f}"


def _safe_print(text: str) -> None:
    """Print without crashing on consoles that cannot encode Δ/— (e.g. cp1252).

    The rendered block is UTF-8 by definition (it goes into a UTF-8 README), but
    ``sys.stdout`` on a Windows console is often cp1252, so echoing the block to
    the terminal would raise.  Substituting the unencodable characters for the
    console only leaves the file itself untouched.
    """
    try:
        print(text)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        print(text.encode(encoding, "replace").decode(encoding, "replace"))


def _cell(condition_metrics: dict[str, Any] | None) -> str:
    if not condition_metrics or condition_metrics.get("accuracy") is None:
        return "—"
    return _pct(condition_metrics["accuracy"])


def render_markdown(summary: dict[str, Any]) -> str:
    """Render the overall and per-category tables (no numbers typed by hand)."""
    models = summary.get("models", {})
    if not models:
        return (
            "_No results yet — run `python src/audit.py --model-id <model>` and "
            "re-run this script._"
        )

    lines: list[str] = []
    lines.append(
        f"_Generated by `src/report.py` from `results/summary.json` "
        f"({summary['generated_utc']}). Do not edit by hand._"
    )
    lines.append("")
    lines.append(
        "| Model | Clean | Blind (zero) | Shuffled | Δ<sub>vis</sub> [95% CI] "
        "| McNemar p | Unparseable | %A | %B | %C | %D |"
    )
    lines.append(
        "|:--|--:|--:|--:|:--|--:|--:|--:|--:|--:|--:|"
    )
    for slug in sorted(models):
        model = models[slug]
        overall = model["overall"]
        delta = model.get("delta_vis") or {}
        mcnemar = model.get("mcnemar") or {}
        skew = (
            model["letter_skew"].get("clean", {}).get("pct", {})
            if model.get("letter_skew")
            else {}
        )

        def _skew_cell(key: str) -> str:
            return "n/a" if not skew else f"{skew.get(key, 0.0):.1f}"

        lines.append(
            "| `{slug}` | {clean} | {blind} | {shuffled} | {delta} {ci} | {p} | {unp} "
            "| {a} | {b} | {c} | {d} |".format(
                slug=slug,
                clean=_cell(overall.get("clean")),
                blind=_cell(overall.get("blind_zero")),
                shuffled=_cell(overall.get("shuffled_img")),
                delta=_pct(delta.get("value")),
                ci=_interval(delta.get("ci_low"), delta.get("ci_high")),
                p=_p_value(mcnemar["p_value"]) if mcnemar.get("p_value") is not None else "n/a",
                unp=_skew_cell("unparseable"),
                a=_skew_cell("A"),
                b=_skew_cell("B"),
                c=_skew_cell("C"),
                d=_skew_cell("D"),
            )
        )

    for slug in sorted(models):
        model = models[slug]
        lines.append("")
        lines.append(f"**Per-category accuracy — `{slug}`**")
        lines.append("")
        lines.append("| Category | Clean | Blind (zero) | Shuffled | Δ<sub>vis</sub> |")
        lines.append("|:--|--:|--:|--:|--:|")
        for category in sorted(model["per_category"]):
            metrics = model["per_category"][category]
            delta_by_category = model.get("per_category_delta_vis", {}).get(category)
            lines.append(
                "| {category} | {clean} | {blind} | {shuffled} | {delta} |".format(
                    category=category,
                    clean=_cell(metrics.get("clean")),
                    blind=_cell(metrics.get("blind_zero")),
                    shuffled=_cell(metrics.get("shuffled_img")),
                    delta=_pct(delta_by_category),
                )
            )

    lines.append("")
    lines.append(
        "_Accuracies are percentages; an unparseable generation counts as "
        "incorrect. Δ<sub>vis</sub> = Acc(clean) − max(Acc(blind_zero), "
        "Acc(shuffled_img)), with a paired percentile bootstrap CI._"
    )
    return "\n".join(lines)


def inject_readme(path: Path, block: str) -> str:
    """Replace the text between the result markers, preserving everything else."""
    text = path.read_text(encoding="utf-8")
    if RESULTS_START in text and RESULTS_END in text:
        head, remainder = text.split(RESULTS_START, 1)
        _, tail = remainder.split(RESULTS_END, 1)
        new_text = f"{head}{RESULTS_START}\n{block.strip()}\n{RESULTS_END}{tail}"
    else:
        new_text = (
            f"{text.rstrip()}\n\n{RESULTS_START}\n{block.strip()}\n{RESULTS_END}\n"
        )
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(new_text)
    return new_text


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #
def load_predictions(results_dir: Path) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(results_dir.glob("*_predictions.jsonl")):
        with open(path, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    print(
                        f"warning: {path}:{line_number}: skipping malformed line",
                        file=sys.stderr,
                    )
                    continue
                slug = record.get("model_slug") or path.name.removesuffix(
                    "_predictions.jsonl"
                )
                grouped[slug].append(record)
    return dict(grouped)


def build_summary(
    results_dir: Path, n_boot: int = N_BOOT, seed: int = BOOT_SEED
) -> dict[str, Any]:
    grouped = load_predictions(results_dir)
    models: dict[str, Any] = {}
    manifest_hashes: set[str] = set()

    for slug in sorted(grouped):
        records = grouped[slug]
        model_summary = summarise_model(slug, records, n_boot=n_boot, seed=seed)

        run_meta_path = results_dir / f"{slug}_run_meta.json"
        if run_meta_path.is_file():
            model_summary["run_meta"] = json.loads(
                run_meta_path.read_text(encoding="utf-8")
            )

        hashes = {r.get("manifest_sha256") for r in records if r.get("manifest_sha256")}
        manifest_hashes |= hashes
        model_summary["manifest_sha256"] = sorted(hashes)[0] if len(hashes) == 1 else None
        if len(hashes) > 1:
            print(
                f"warning: {slug} mixes {len(hashes)} manifest hashes", file=sys.stderr
            )

        models[slug] = model_summary

        with open(
            results_dir / f"{slug}_summary.json",
            "w",
            encoding="utf-8",
            newline="\n",
        ) as handle:
            json.dump(model_summary, handle, indent=2, sort_keys=True)
            handle.write("\n")

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_boot": n_boot,
        "bootstrap_seed": seed,
        "manifest_sha256": (
            sorted(manifest_hashes)[0] if len(manifest_hashes) == 1 else None
        ),
        "models": models,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate audit results and update README tables."
    )
    parser.add_argument(
        "--results-dir", default="results", help="results directory (default: results)"
    )
    parser.add_argument(
        "--readme", default="README.md", help="README to update (default: README.md)"
    )
    parser.add_argument(
        "--n-boot", type=int, default=N_BOOT, help="bootstrap resamples (default: 2000)"
    )
    parser.add_argument(
        "--seed", type=int, default=BOOT_SEED, help="bootstrap seed (default: 42)"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results_dir = Path(args.results_dir)
    if not results_dir.is_dir():
        raise SystemExit(f"results directory not found: {results_dir}")

    summary = build_summary(results_dir, n_boot=args.n_boot, seed=args.seed)
    summary_path = results_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")

    block = render_markdown(summary)
    readme_path = Path(args.readme)
    if readme_path.is_file():
        inject_readme(readme_path, block)
        print(f"updated {readme_path}")
    else:
        _safe_print(f"warning: {readme_path} not found; results block printed below")
        _safe_print(block)

    for slug, model in sorted(summary["models"].items()):
        delta = model.get("delta_vis") or {}
        _safe_print(
            f"{slug}: n={model['n_samples']} "
            f"clean={_pct(model['overall']['clean']['accuracy'])}% "
            f"delta_vis={_pct(delta.get('value'))} "
            f"CI={_interval(delta.get('ci_low'), delta.get('ci_high'))}"
        )
    _safe_print(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
