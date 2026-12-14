"""Test suite for VLM-Grounding-Audit.

All fixtures are synthetic: no benchmark metric, accuracy, latency or model
output is asserted here.  Where a numeric assertion exists it is a closed-form
mathematical identity (e.g. the exact McNemar p-value for b=10, c=0), never a
measured result.
"""

from __future__ import annotations

import math
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import audit  # noqa: E402
import prepare_data as pdat  # noqa: E402
import report  # noqa: E402


# --------------------------------------------------------------------------- #
# Option-block parsing
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "question, expected",
    [
        (
            "What colour?\nOptions: A: red, B: green, C: blue, D: black",
            {"A": "red", "B": "green", "C": "blue", "D": "black"},
        ),
        (
            "Hint: answer with a letter.\nQuestion: Which?\nChoices:\n(A) 40\n(B) 50\n(C) 60\n(D) 70",
            {"A": "40", "B": "50", "C": "60", "D": "70"},
        ),
        (
            "Question: Which?\n(A) 1\n(B) 2\n(C) 3\n(D) 4",
            {"A": "1", "B": "2", "C": "3", "D": "4"},
        ),
        (
            "Question: Which?\nChoices:\n(A) 7\n(B) 5\n(C) 9\n(D)8",
            {"A": "7", "B": "5", "C": "9", "D": "8"},
        ),
        (
            "Q?\nOptions: A: a, b and c, B: d, C: e, D: f",
            {"A": "a, b and c", "B": "d", "C": "e", "D": "f"},
        ),
    ],
)
def test_parse_options_formats(question: str, expected: dict[str, str]) -> None:
    options, _ = pdat.parse_options(question)
    assert options == expected


def test_parse_options_rejects_unsupported() -> None:
    options, fmt = pdat.parse_options("A question without any option block.")
    assert options is None
    assert fmt == "unsupported"


@pytest.mark.parametrize(
    "question, reason",
    [
        ("Q?\nOptions: A: x, B: y, C: nan, D: nan", "lt4_real_options"),
        ("Q?\nOptions: A: x\n(B) y\n(C) z\n(D) w", "unparsed_grammar"),
        ("Q?\nChoices:\n(A) x\n(B) y\n(C) z", "letter_set_incomplete"),
        ("Q?\nOptions: A: 18, B: 12, C: 18, D: 9", "duplicate_option_text"),
    ],
)
def test_eligibility_rejections(question: str, reason: str) -> None:
    _, _, actual = pdat.eligibility(question, "A")
    assert actual == reason


def test_eligibility_accepts_clean_item() -> None:
    options, fmt, reason = pdat.eligibility(
        "Q?\nOptions: A: x, B: y, C: z, D: w", "C"
    )
    assert reason == "ok"
    assert fmt == "inline"
    assert options is not None and options["C"] == "z"


def test_gold_outside_options_rejected() -> None:
    _, _, reason = pdat.eligibility("Q?\nOptions: A: x, B: y, C: z, D: w", "E")
    assert reason == "gold_not_in_options"


# --------------------------------------------------------------------------- #
# Answer parsing
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Answer: B", "B"),
        ("B.", "B"),
        ("The correct option is C", "C"),
        ("**A**", "A"),
        ("__D__", "D"),
        ("(C)", "C"),
        ("D)", "D"),
        ("c", "C"),
        ("A. A woman on a red carpet.", "A"),
        ("D: because the sky is blue", "D"),
        ("the answer is D.", "D"),
        ("Based on the image, option B is correct.", "B"),
        ("  A  ", "A"),
        ("", None),
        (None, None),
        ("Options: A, B, C, D", None),
        ("I cannot determine.", None),
        ("A or B", None),
        ("BB", None),
        ("The answer could be A or maybe B.", None),
        ("a^2 - 2ab + b^2", None),
    ],
)
def test_parse_letter(raw: str | None, expected: str | None) -> None:
    assert audit.parse_letter(raw) == expected


def test_parse_letter_never_guesses() -> None:
    """An unusable output must stay None -- never defaulted to a letter."""
    for raw in ("", "   ", "I don't know", "??", "None of the above"):
        assert audit.parse_letter(raw) is None


# --------------------------------------------------------------------------- #
# Controls
# --------------------------------------------------------------------------- #
def test_blind_zero_image_construction() -> None:
    from PIL import Image

    source = Image.new("RGB", (97, 43), (200, 10, 10))
    blind = audit.make_blind_image(source)

    assert blind.mode == "RGB"
    assert blind.size == source.size
    assert blind.getextrema() == ((0, 0), (0, 0), (0, 0))


def test_build_prompt_keeps_question_verbatim() -> None:
    record = {"question_raw": "What is shown?\nOptions: A: x, B: y, C: z, D: w"}
    prompt = audit.build_prompt(record)
    assert prompt.startswith(record["question_raw"])
    assert audit.PROMPT_SUFFIX in prompt


# --------------------------------------------------------------------------- #
# Derangement
# --------------------------------------------------------------------------- #
def _make_group(n: int, category: str = "math") -> list[dict]:
    return [
        {
            "index": 1000 + i,
            "category": category,
            "pixel_sha256": f"hash-{i}",
        }
        for i in range(n)
    ]


def test_derangement_invariants() -> None:
    group = _make_group(50)
    mapping, _ = pdat.build_derangement(group, seed=42)
    by_index = {r["index"]: r for r in group}

    assert len(mapping) == len(group)
    assert set(mapping.values()) == set(by_index)          # bijection
    for source, target in mapping.items():
        assert source != target                            # no fixed point
        assert by_index[target]["category"] == by_index[source]["category"]
        assert by_index[target]["pixel_sha256"] != by_index[source]["pixel_sha256"]


def test_derangement_is_deterministic() -> None:
    first, _ = pdat.build_derangement(_make_group(20), seed=42)
    second, _ = pdat.build_derangement(_make_group(20), seed=42)
    assert first == second

    other, _ = pdat.build_derangement(_make_group(20), seed=7)
    assert other != first


def test_derangement_avoids_pixel_identical_pairs() -> None:
    group = _make_group(50)
    for i in range(0, 20, 2):
        group[i + 1]["pixel_sha256"] = group[i]["pixel_sha256"]

    mapping, _ = pdat.build_derangement(group, seed=42)
    by_index = {r["index"]: r for r in group}
    for source, target in mapping.items():
        assert by_index[target]["pixel_sha256"] != by_index[source]["pixel_sha256"]


def test_derangement_rejects_degenerate_input() -> None:
    with pytest.raises(ValueError):
        pdat.build_derangement(_make_group(1), seed=42)

    mixed = _make_group(4)
    mixed[0]["category"] = "other"
    with pytest.raises(ValueError):
        pdat.build_derangement(mixed, seed=42)


def test_derangement_impossible_case_raises() -> None:
    """Two records sharing pixels have no valid derangement at all."""
    group = _make_group(2)
    group[1]["pixel_sha256"] = group[0]["pixel_sha256"]
    with pytest.raises(RuntimeError):
        pdat.build_derangement(group, seed=42)


def test_load_done_keys_repairs_only_the_torn_tail(tmp_path: Path) -> None:
    path = tmp_path / "pred.jsonl"
    path.write_bytes(
        b'{"sample_id": "s0", "condition": "clean"}\n{"sample_id": "s1", "con'
    )
    assert audit.load_done_keys(path) == {("s0", "clean")}
    assert path.read_bytes().endswith(b"\n")

    path.write_text(
        '{"sample_id": "s0", "condition": "clean"}\n{not json}\n',
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(SystemExit, match="malformed JSON"):
        audit.load_done_keys(path)


def test_selection_is_balanced_and_deterministic() -> None:
    pools = {
        category: [
            {"index": offset * 100 + i, "category": category} for i in range(80)
        ]
        for offset, category in enumerate(pdat.CATEGORIES)
    }

    first = pdat.select_per_category(pools, 50, seed=42)
    second = pdat.select_per_category(pools, 50, seed=42)
    assert [r["index"] for r in first] == [r["index"] for r in second]
    assert len(first) == 300
    for category in pdat.CATEGORIES:
        assert sum(1 for r in first if r["category"] == category) == 50


def test_selection_rejects_short_pool() -> None:
    pools = {category: [{"index": i, "category": category} for i in range(3)]
             for category in pdat.CATEGORIES}
    with pytest.raises(ValueError):
        pdat.select_per_category(pools, 50, seed=42)


# --------------------------------------------------------------------------- #
# Image helpers
# --------------------------------------------------------------------------- #
def test_resize_max_edge_never_upscales() -> None:
    from PIL import Image

    small = Image.new("RGB", (200, 100))
    assert pdat.resize_max_edge(small, 768).size == (200, 100)

    large = Image.new("RGB", (1536, 1024))
    resized = pdat.resize_max_edge(large, 768)
    assert max(resized.size) == 768
    assert resized.size[0] / resized.size[1] == pytest.approx(1536 / 1024, rel=1e-3)


def test_pixel_sha256_detects_different_pixels() -> None:
    from PIL import Image

    a = Image.new("RGB", (8, 8), (0, 0, 0))
    b = Image.new("RGB", (8, 8), (0, 0, 1))
    assert pdat.pixel_sha256(a) == pdat.pixel_sha256(Image.new("RGB", (8, 8), (0, 0, 0)))
    assert pdat.pixel_sha256(a) != pdat.pixel_sha256(b)


def test_subsample_is_evenly_spread() -> None:
    records = [
        {"sample_id": f"s{i}", "category": pdat.CATEGORIES[i // 50]} for i in range(300)
    ]
    subset = audit.subsample(records, 6)
    assert len(subset) == 6
    assert len({r["sample_id"] for r in subset}) == 6
    assert len({r["category"] for r in subset}) > 1
    assert audit.subsample(records, None) == records


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def test_bootstrap_is_deterministic() -> None:
    clean = [i % 3 != 0 for i in range(60)]
    control = [i % 4 == 0 for i in range(60)]

    first = report.bootstrap_delta_ci(clean, [control], n_boot=500, seed=42)
    second = report.bootstrap_delta_ci(clean, [control], n_boot=500, seed=42)
    assert first == second
    assert first["ci_low"] <= first["ci_high"]
    assert -1.0 <= first["ci_low"] <= 1.0
    assert -1.0 <= first["ci_high"] <= 1.0


def test_bootstrap_perfect_separation() -> None:
    """Mathematical identity: clean always right, controls always wrong -> 1.0."""
    n = 40
    result = report.bootstrap_delta_ci([True] * n, [[False] * n, [False] * n], seed=42)
    assert result["value"] == pytest.approx(1.0)
    assert result["ci_low"] == pytest.approx(1.0)
    assert result["ci_high"] == pytest.approx(1.0)


def test_bootstrap_null_effect() -> None:
    """Identical conditions must give a delta of exactly zero."""
    n = 40
    flags = [i % 2 == 0 for i in range(n)]
    result = report.bootstrap_delta_ci(flags, [flags], seed=42)
    assert result["value"] == pytest.approx(0.0)
    assert result["ci_low"] == pytest.approx(0.0)
    assert result["ci_high"] == pytest.approx(0.0)


def test_bootstrap_uses_best_control() -> None:
    n = 10
    clean = [True] * n
    weak = [False] * n
    strong = [True] * n
    result = report.bootstrap_delta_ci(clean, [weak, strong], seed=42)
    assert result["value"] == pytest.approx(0.0)


def test_bootstrap_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        report.bootstrap_delta_ci([True, False], [])
    with pytest.raises(ValueError):
        report.bootstrap_delta_ci([True, False], [[True]])


@pytest.mark.parametrize(
    "b, c, expected",
    [
        (0, 0, 1.0),
        (5, 5, 1.0),
        (1, 0, 2 * math.comb(1, 0) / 2**1),
        (10, 0, 2 * math.comb(10, 0) / 2**10),
        (3, 1, 2 * (math.comb(4, 0) + math.comb(4, 1)) / 2**4),
    ],
)
def test_mcnemar_exact_identity(b: int, c: int, expected: float) -> None:
    clean = [True] * b + [False] * c + [True] * 5 + [False] * 5
    shuffled = [False] * b + [True] * c + [True] * 5 + [False] * 5
    result = report.mcnemar_exact(clean, shuffled)
    assert result["b"] == b
    assert result["c"] == c
    assert result["n_discordant"] == b + c
    assert result["p_value"] == pytest.approx(min(1.0, expected))


def test_mcnemar_matches_scipy() -> None:
    scipy_stats = pytest.importorskip("scipy.stats")
    clean = [True] * 9 + [False] * 3 + [True] * 8
    shuffled = [False] * 9 + [True] * 3 + [True] * 8
    ours = report.mcnemar_exact(clean, shuffled)["p_value"]
    reference = scipy_stats.binomtest(3, 12, 0.5).pvalue
    assert ours == pytest.approx(reference, rel=1e-9)


def test_mcnemar_rejects_unpaired() -> None:
    with pytest.raises(ValueError):
        report.mcnemar_exact([True, False], [True])


def _record(sample_id: str, condition: str, pred: str | None, gold: str = "A",
            category: str = "math") -> dict:
    return {
        "sample_id": sample_id,
        "condition": condition,
        "pred": pred,
        "gold": gold,
        "category": category,
        "l2_category": "geometry",
        "model_id": "org/model",
        "model_slug": "org-model",
    }


def test_summarise_model_metrics() -> None:
    records = []
    for i in range(10):
        gold = "A"
        records.append(_record(f"s{i}", "clean", "A" if i < 6 else "B", gold))
        records.append(_record(f"s{i}", "blind_zero", "A" if i < 2 else "B", gold))
        records.append(_record(f"s{i}", "shuffled_img", "A" if i < 4 else "B", gold))

    summary = report.summarise_model("org-model", records)

    assert summary["overall"]["clean"]["accuracy"] == pytest.approx(0.6)
    assert summary["overall"]["blind_zero"]["accuracy"] == pytest.approx(0.2)
    assert summary["overall"]["shuffled_img"]["accuracy"] == pytest.approx(0.4)
    # 0.6 - max(0.2, 0.4) = 0.2
    assert summary["delta_vis"]["value"] == pytest.approx(0.2)
    assert summary["n_paired"] == 10
    # clean vs shuffled: b = 2 (i=4,5 correct only in clean), c = 0
    assert summary["mcnemar"]["b"] == 2
    assert summary["mcnemar"]["c"] == 0


def test_summarise_counts_unparseable_as_incorrect() -> None:
    records = [
        _record("s0", "clean", None),
        _record("s0", "blind_zero", None),
        _record("s0", "shuffled_img", None),
    ]
    summary = report.summarise_model("m", records)
    assert summary["overall"]["clean"]["accuracy"] == 0.0
    assert summary["overall"]["clean"]["n_parsed"] == 0
    assert summary["letter_skew"]["clean"]["pct"]["unparseable"] == pytest.approx(100.0)


def test_summarise_without_controls() -> None:
    records = [_record("s0", "clean", "A")]
    summary = report.summarise_model("m", records)
    assert summary["delta_vis"] is None
    assert summary["mcnemar"] is None


# --------------------------------------------------------------------------- #
# Manifest integrity
# --------------------------------------------------------------------------- #
MANIFEST_LINES = [
    {"sample_id": "mmstar:0001", "index": 1, "category": "math", "gold": "A"},
    {"sample_id": "mmstar:0002", "index": 2, "category": "math", "gold": "B"},
]


def _write_manifest(directory: Path, meta: dict | None) -> Path:
    """Write a manifest JSONL and an optional manifest_meta.json beside it."""
    path = directory / "mmstar_2.jsonl"
    payload = "".join(
        json.dumps(row, sort_keys=True) + "\n" for row in MANIFEST_LINES
    )
    path.write_text(payload, encoding="utf-8", newline="\n")
    if meta is not None:
        (directory / "manifest_meta.json").write_text(
            json.dumps(meta), encoding="utf-8"
        )
    return path


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_verify_manifest_accepts_matching_hash(tmp_path: Path) -> None:
    path = _write_manifest(tmp_path, {})
    meta = {
        "manifest_file": path.name,
        "manifest_sha256": _digest(path),
        "stimulus_sha256": pdat.stimulus_digest(MANIFEST_LINES),
    }
    (tmp_path / "manifest_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    status = audit.verify_manifest(path)
    assert status["verified"] is True
    assert status["sha256"] == _digest(path)
    assert status["stimulus_sha256"] == pdat.stimulus_digest(MANIFEST_LINES)


def test_verify_manifest_rejects_tampered_bytes(tmp_path: Path) -> None:
    path = _write_manifest(tmp_path, {})
    meta = {
        "manifest_file": path.name,
        "manifest_sha256": _digest(path),
    }
    (tmp_path / "manifest_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    tampered = path.read_text(encoding="utf-8").replace('"gold": "A"', '"gold": "B"')
    path.write_text(tampered, encoding="utf-8", newline="\n")

    with pytest.raises(ValueError, match="hash mismatch"):
        audit.verify_manifest(path)


def test_verify_manifest_never_silently_passes(tmp_path: Path) -> None:
    """No metadata beside the manifest must be reported, not treated as OK."""
    path = _write_manifest(tmp_path, None)
    status = audit.verify_manifest(path)
    assert status["verified"] is False
    assert "not found" in status["reason"]


def test_verify_manifest_requires_a_stimulus_digest(tmp_path: Path) -> None:
    path = _write_manifest(tmp_path, {})
    meta = {"manifest_file": path.name, "manifest_sha256": _digest(path)}
    (tmp_path / "manifest_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    status = audit.verify_manifest(path)
    assert status["verified"] is False
    assert "stimulus_sha256" in status["reason"]


def test_verify_manifest_rejects_stimulus_digest_tamper(tmp_path: Path) -> None:
    path = _write_manifest(tmp_path, {})
    meta = {
        "manifest_file": path.name,
        "manifest_sha256": _digest(path),
        "stimulus_sha256": "0" * 64,
    }
    (tmp_path / "manifest_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ValueError, match="stimulus digest mismatch"):
        audit.verify_manifest(path)


def test_verify_manifest_rejects_mismatched_metadata(tmp_path: Path) -> None:
    """Metadata describing a different manifest cannot vouch for this one."""
    path = _write_manifest(tmp_path, {})
    meta = {"manifest_file": "some_other_manifest.jsonl", "manifest_sha256": _digest(path)}
    (tmp_path / "manifest_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    status = audit.verify_manifest(path)
    assert status["verified"] is False
    assert "does not describe" in status["reason"]


def test_load_manifest_parses_without_verifying(tmp_path: Path) -> None:
    path = _write_manifest(tmp_path, None)
    assert audit.load_manifest(path) == MANIFEST_LINES


def test_load_manifest_rejects_missing_and_empty(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        audit.load_manifest(tmp_path / "absent.jsonl")

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        audit.load_manifest(empty)


# --------------------------------------------------------------------------- #
# Stimulus digest and fail-closed reporting
# --------------------------------------------------------------------------- #
def _write_stimulus(tmp_path: Path, n: int = 4) -> tuple[Path, list[dict]]:
    """Materialise a tiny but complete stimulus set (manifest + meta + PNGs)."""
    from PIL import Image

    data = tmp_path / "data"
    images = data / "images"
    images.mkdir(parents=True)

    records: list[dict] = []
    for i in range(n):
        index = 100 + i
        image = Image.new("RGB", (8, 6), (10 + 20 * i, 5, 7))
        relative = f"images/{index:04d}.png"
        path = data / relative
        image.save(path, format="PNG", optimize=False)
        records.append(
            {
                "sample_id": f"mmstar:{index:04d}",
                "index": index,
                "category": "math",
                "l2_category": "geometry",
                "source": "unit-test",
                "question_raw": "Q?\nOptions: A: a, B: b, C: c, D: d",
                "question_stem": "Q?",
                "options": {"A": "a", "B": "b", "C": "c", "D": "d"},
                "gold": "A",
                "option_format": "inline",
                "image_path": relative,
                "image_sha256": _digest(path),
                "pixel_sha256": pdat.pixel_sha256(image),
                "image_size": list(image.size),
                "orig_image_size": list(image.size),
                "orig_image_mode": "RGB",
            }
        )

    for i, record in enumerate(records):
        target = records[(i + 1) % n]
        record["shuffled_index"] = target["index"]
        record["shuffled_sample_id"] = target["sample_id"]
        record["shuffled_image_path"] = target["image_path"]
        record["shuffled_pixel_sha256"] = target["pixel_sha256"]

    manifest = data / f"mmstar_{n}.jsonl"
    manifest.write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in records),
        encoding="utf-8",
        newline="\n",
    )
    meta = {
        "manifest_file": manifest.name,
        "manifest_sha256": _digest(manifest),
        "stimulus_sha256": pdat.stimulus_digest(records),
    }
    (data / "manifest_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return data, records


RUN_REVISION = "a" * 40


def _verified_row(
    record: dict,
    condition: str,
    pred: str | None,
    manifest_sha: str,
    stimulus_sha: str,
) -> dict:
    return {
        "sample_id": record["sample_id"],
        "condition": condition,
        "pred": pred,
        "gold": record["gold"],
        "category": record["category"],
        "l2_category": record["l2_category"],
        "shuffled_index": record["shuffled_index"],
        "model_id": "org/model",
        "model_slug": "org-model",
        "model_revision": RUN_REVISION,
        "manifest_sha256": manifest_sha,
        "stimulus_sha256": stimulus_sha,
        "stimulus_row_sha256": audit.stimulus_row_sha256(record),
    }


def _write_run_meta(
    results: Path,
    manifest_sha: str,
    stimulus_sha: str,
    revision: str | None = RUN_REVISION,
) -> None:
    meta = {
        "model_id": "org/model",
        "model_revision": revision,
        "manifest_sha256": manifest_sha,
        "stimulus_sha256": stimulus_sha,
        "package_versions": {"torch": "test", "transformers": "test"},
    }
    (results / "org-model_run_meta.json").write_text(
        json.dumps(meta), encoding="utf-8"
    )


def _write_results(results: Path, rows: list[dict]) -> None:
    results.mkdir(parents=True, exist_ok=True)
    (results / "org-model_predictions.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )


def _valid_rows(
    records: list[dict], manifest_sha: str, stimulus_sha: str
) -> list[dict]:
    rows = []
    for i, record in enumerate(records):
        rows.append(_verified_row(record, "clean", "A", manifest_sha, stimulus_sha))
        rows.append(
            _verified_row(
                record, "blind_zero", "A" if i < 2 else "B", manifest_sha, stimulus_sha
            )
        )
        rows.append(
            _verified_row(
                record,
                "shuffled_img",
                "A" if i < 1 else "B",
                manifest_sha,
                stimulus_sha,
            )
        )
    return rows


def test_stimulus_digest_ignores_png_container_bytes() -> None:
    """The cross-machine identity must survive a PNG re-encode, and only that."""
    records = [
        {"sample_id": "s0", "index": 1, "pixel_sha256": "p", "gold": "A"},
        {"sample_id": "s1", "index": 2, "pixel_sha256": "q", "gold": "B"},
    ]
    base = pdat.stimulus_digest(records)

    reencoded = [dict(r) for r in records]
    reencoded[0]["image_sha256"] = "0" * 64
    assert pdat.stimulus_digest(reencoded) == base

    different_pixels = [dict(r) for r in records]
    different_pixels[0]["pixel_sha256"] = "0" * 64
    assert pdat.stimulus_digest(different_pixels) != base

    different_text = [dict(r) for r in records]
    different_text[1]["gold"] = "C"
    assert pdat.stimulus_digest(different_text) != base


def test_build_summary_accepts_verified_bundle(tmp_path: Path) -> None:
    data, records = _write_stimulus(tmp_path)
    meta = json.loads((data / "manifest_meta.json").read_text(encoding="utf-8"))
    results = tmp_path / "results"
    _write_results(
        results,
        _valid_rows(records, meta["manifest_sha256"], meta["stimulus_sha256"]),
    )
    _write_run_meta(results, meta["manifest_sha256"], meta["stimulus_sha256"])

    summary = report.build_summary(results, manifest_path=data / "mmstar_4.jsonl")

    assert summary["manifest_sha256"] == meta["manifest_sha256"]
    assert summary["stimulus_sha256"] == meta["stimulus_sha256"]
    assert summary["verification"]["images_verified"] == 8
    model = summary["models"]["org-model"]
    assert model["overall"]["clean"]["accuracy"] == pytest.approx(1.0)
    # i=1: blind correct, shuffled wrong; no reverse discordance.
    control = model["mcnemar_blind_vs_shuffled"]
    assert control["b"] == 1
    assert control["c"] == 0
    assert control["p_value"] == pytest.approx(1.0)


def test_build_summary_rejects_unpinned_run_meta(tmp_path: Path) -> None:
    data, records = _write_stimulus(tmp_path)
    meta = json.loads((data / "manifest_meta.json").read_text(encoding="utf-8"))
    results = tmp_path / "results"
    _write_results(
        results,
        _valid_rows(records, meta["manifest_sha256"], meta["stimulus_sha256"]),
    )
    _write_run_meta(
        results,
        meta["manifest_sha256"],
        meta["stimulus_sha256"],
        revision=None,
    )

    with pytest.raises(report.ManifestMismatch, match="model_revision"):
        report.build_summary(results, manifest_path=data / "mmstar_4.jsonl")


def test_build_summary_rejects_malformed_prediction_file(tmp_path: Path) -> None:
    data, _ = _write_stimulus(tmp_path)
    results = tmp_path / "results"
    results.mkdir()
    (results / "org-model_predictions.jsonl").write_text(
        "{not json}\n", encoding="utf-8"
    )

    with pytest.raises(report.ManifestMismatch, match="malformed JSON"):
        report.build_summary(results, manifest_path=data / "mmstar_4.jsonl")


def test_build_summary_rejects_manifest_byte_tamper(tmp_path: Path) -> None:
    data, records = _write_stimulus(tmp_path)
    manifest = data / "mmstar_4.jsonl"
    tampered = manifest.read_text(encoding="utf-8").replace(
        '"gold": "A"', '"gold": "B"', 1
    )
    manifest.write_text(tampered, encoding="utf-8", newline="\n")
    results = tmp_path / "results"
    _write_results(results, [])

    with pytest.raises(report.ManifestMismatch, match="byte hash mismatch"):
        report.build_summary(results, manifest_path=manifest)


def test_build_summary_rejects_stimulus_digest_tamper(tmp_path: Path) -> None:
    data, records = _write_stimulus(tmp_path)
    meta_path = data / "manifest_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["stimulus_sha256"] = "0" * 64
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    results = tmp_path / "results"
    _write_results(results, [])

    with pytest.raises(report.ManifestMismatch, match="stimulus digest mismatch"):
        report.build_summary(results, manifest_path=data / "mmstar_4.jsonl")


def test_build_summary_rejects_image_pixel_drift(tmp_path: Path) -> None:
    from PIL import Image

    data, _ = _write_stimulus(tmp_path)
    Image.new("RGB", (8, 6), (255, 255, 255)).save(
        data / "images" / "0100.png", format="PNG"
    )
    results = tmp_path / "results"
    _write_results(results, [])

    with pytest.raises(report.ManifestMismatch, match="decoded pixels"):
        report.build_summary(results, manifest_path=data / "mmstar_4.jsonl")


def test_build_summary_rejects_legacy_manifest_hash(tmp_path: Path) -> None:
    data, records = _write_stimulus(tmp_path)
    meta = json.loads((data / "manifest_meta.json").read_text(encoding="utf-8"))
    results = tmp_path / "results"
    _write_results(
        results, _valid_rows(records, "2" * 64, meta["stimulus_sha256"])
    )

    with pytest.raises(report.ManifestMismatch, match="Rerun the audit"):
        report.build_summary(results, manifest_path=data / "mmstar_4.jsonl")


def test_build_summary_rejects_missing_stimulus_digest(tmp_path: Path) -> None:
    data, records = _write_stimulus(tmp_path)
    meta = json.loads((data / "manifest_meta.json").read_text(encoding="utf-8"))
    rows = _valid_rows(records, meta["manifest_sha256"], meta["stimulus_sha256"])
    for row in rows:
        row.pop("stimulus_sha256")
    results = tmp_path / "results"
    _write_results(results, rows)

    with pytest.raises(report.ManifestMismatch, match="must be rerun"):
        report.build_summary(results, manifest_path=data / "mmstar_4.jsonl")


def test_audit_verify_images_detects_pixel_mismatch(tmp_path: Path) -> None:
    from PIL import Image

    data, records = _write_stimulus(tmp_path)
    assert audit.verify_images(records, data) == 8

    Image.new("RGB", (8, 6), (0, 0, 0)).save(
        data / records[1]["image_path"], format="PNG"
    )
    with pytest.raises(ValueError, match="decoded pixels"):
        audit.verify_images(records, data)


def test_images_only_rebuild_keeps_manifest_bytes(tmp_path: Path, monkeypatch) -> None:
    """Rebuild PNGs from a fake hub dataset and verify the committed manifest."""
    import argparse

    from PIL import Image

    data, records = _write_stimulus(tmp_path)
    manifest = data / "mmstar_4.jsonl"
    meta_path = data / "manifest_meta.json"
    before_manifest = manifest.read_bytes()
    before_meta = meta_path.read_bytes()

    rows = [
        {"index": record["index"], "image": Image.new("RGB", (8, 6), (10 + 20 * i, 5, 7))}
        for i, record in enumerate(records)
    ]

    class FakeDataset:
        def __len__(self):
            return len(rows)

        def __getitem__(self, key):
            if key == "index":
                return [row["index"] for row in rows]
            return rows[key]

    monkeypatch.setattr("datasets.load_dataset", lambda *a, **k: FakeDataset())
    args = argparse.Namespace(manifest=str(manifest), revision=None)

    assert pdat.rebuild_images_from_manifest(args) == 0
    assert manifest.read_bytes() == before_manifest
    assert meta_path.read_bytes() == before_meta
    assert audit.verify_images(records, data) == 8

    rows[0]["image"] = Image.new("RGB", (8, 6), (0, 0, 0))
    with pytest.raises(SystemExit, match="decoded pixels"):
        pdat.rebuild_images_from_manifest(args)


def test_model_revisions_are_pinned_commits() -> None:
    for model_id, revision in audit.PINNED_MODELS.items():
        assert len(revision) == 40, model_id
        int(revision, 16)


def test_resolve_model_revision(monkeypatch) -> None:
    import types

    class FakeApi:
        def model_info(self, model_id, revision=None):
            assert revision
            return types.SimpleNamespace(sha=revision)

    monkeypatch.setattr("huggingface_hub.HfApi", FakeApi)

    model_id = "Qwen/Qwen2-VL-2B-Instruct"
    info = audit.resolve_model_revision(model_id)
    assert info["resolved"] == audit.PINNED_MODELS[model_id]
    assert info["source"] == "pinned"

    explicit = "a" * 40
    info = audit.resolve_model_revision("org/unknown", explicit)
    assert info["resolved"] == explicit
    assert info["source"] == "cli"

    with pytest.raises(SystemExit, match="no pinned revision"):
        audit.resolve_model_revision("org/unknown")


def test_render_markdown_includes_control_test() -> None:
    records = []
    for i in range(6):
        records.append(_record(f"s{i}", "clean", "A"))
        records.append(_record(f"s{i}", "blind_zero", "A" if i < 4 else "B"))
        records.append(_record(f"s{i}", "shuffled_img", "A" if i < 1 else "B"))
    summary = {
        "generated_utc": "now",
        "models": {"org-model": report.summarise_model("org-model", records)},
    }
    block = report.render_markdown(summary)
    assert "Control-vs-control" in block
    assert "blind_zero" in block and "shuffled_img" in block
    assert "| `org-model` | 3 | 0 | 3 |" in block


# --------------------------------------------------------------------------- #
# README injection
# --------------------------------------------------------------------------- #
# README injection
# --------------------------------------------------------------------------- #
PREAMBLE = "# Title\n\nSome motivating prose that must not change.\n"
POSTAMBLE = "\n## License\n\nMIT text that must not change.\n"


def test_readme_injection_preserves_surrounding_text(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    original = (
        f"{PREAMBLE}\n{report.RESULTS_START}\nstale table\n{report.RESULTS_END}\n{POSTAMBLE}"
    )
    readme.write_text(original, encoding="utf-8")

    table = "| Model | Clean |\n|:--|--:|\n| `m` | 1.0 |"
    report.inject_readme(readme, table)
    updated = readme.read_text(encoding="utf-8")

    assert PREAMBLE in updated
    assert POSTAMBLE in updated
    assert "stale table" not in updated
    assert table in updated

    head = updated.split(report.RESULTS_START)[0]
    tail = updated.split(report.RESULTS_END)[1]
    assert head == original.split(report.RESULTS_START)[0]
    assert tail == original.split(report.RESULTS_END)[1]


def test_readme_injection_appends_when_markers_missing(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(PREAMBLE, encoding="utf-8")

    report.inject_readme(readme, "| Model | Clean |\n|:--|--:|\n| `m` | 1.0 |")
    updated = readme.read_text(encoding="utf-8")

    assert PREAMBLE in updated
    assert report.RESULTS_START in updated
    assert report.RESULTS_END in updated


def test_readme_injection_is_idempotent(tmp_path: Path) -> None:
    readme = tmp_path / "README.md"
    readme.write_text(
        f"{PREAMBLE}{report.RESULTS_START}\n{report.RESULTS_END}\n{POSTAMBLE}",
        encoding="utf-8",
    )
    table = "| Model | Clean |\n|:--|--:|\n| `m` | 1.0 |"
    report.inject_readme(readme, table)
    once = readme.read_text(encoding="utf-8")
    report.inject_readme(readme, table)
    twice = readme.read_text(encoding="utf-8")
    assert once == twice


def test_safe_print_degrades_on_unencodable_console(monkeypatch) -> None:
    """Echoing the block to a cp1252 console must not abort the run."""
    written: list[str] = []

    class Cp1252Stream:
        encoding = "cp1252"

        def write(self, text: str) -> None:
            text.encode(self.encoding)  # raises for Δ and —
            written.append(text)

        def flush(self) -> None:
            pass

    monkeypatch.setattr(sys, "stdout", Cp1252Stream())
    report._safe_print("| Δ<sub>vis</sub> | — |")

    printed = "".join(written)
    assert printed.strip(), "nothing was written"
    # cp1252 cannot encode Δ (the only character this console chokes on), so the
    # guard substitutes it; em dash is in cp1252 and must survive intact.
    assert "Δ" not in printed
    assert "?" in printed
    assert "—" in printed


def test_render_markdown_without_results_has_no_numbers() -> None:
    block = report.render_markdown({"generated_utc": "now", "models": {}})
    assert "No results yet" in block
    assert "|" not in block


def test_render_markdown_table_shape() -> None:
    records = []
    for i in range(4):
        records.append(_record(f"s{i}", "clean", "A" if i % 2 == 0 else "B"))
        records.append(_record(f"s{i}", "blind_zero", "B"))
        records.append(_record(f"s{i}", "shuffled_img", "B"))
    summary = {
        "generated_utc": "now",
        "models": {"org-model": report.summarise_model("org-model", records)},
    }
    block = report.render_markdown(summary)
    header = [line for line in block.splitlines() if line.startswith("| Model")][0]
    separator = block.splitlines()[block.splitlines().index(header) + 1]
    assert header.count("|") == separator.count("|")
    assert "Δ<sub>vis</sub>" in header
