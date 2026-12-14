# VLM-Grounding-Audit: Counterfactual Visual-Reliance Auditing for Vision-Language Models

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Seed 42](https://img.shields.io/badge/Seed-42-6f42c1)](#reproduction)
[![Benchmark MMStar N=300](https://img.shields.io/badge/Benchmark-MMStar%20%28N%3D300%29-0b7285)](#counterfactual-protocol)
[![T4 GPU run](https://img.shields.io/badge/T4%20GPU%20run-76b900?logo=nvidia&logoColor=white)](#execution-guarantees)

**When a model's answer changes, did the image change it?**

Benchmark accuracy cannot separate perception from text priors and memorisation. This suite holds the question fixed, varies only the visual evidence, and estimates the accuracy advantage the real image buys over two controls.

---

## Motivation

MMStar is constructed to be **vision-indispensable**. That guarantee belongs to the *dataset* — not to any model at inference time.

Two documented failure modes motivate the controls: **text inertia** (outputs barely move when the image is removed) and **vision-language blindness** (strong benchmark scores coexist with trivial visual failures). A language prior that happens to be right is indistinguishable from perception in a single accuracy number.

| Line of work | What it establishes | What this suite adds |
|:--|:--|:--|
| **MMStar** [Chen et al., 2024] | A curated, vision-indispensable MCQ benchmark | Per-model, per-item measurement of whether a model exploits that property |
| **Text inertia** [Liu et al., ECCV 2024] | Outputs can be invariant to image removal | A paired, per-sample estimate of accuracy attributable to the image, with a CI |
| **VLM blindness** [Rahmanzadehgervi et al., ACCV 2024] | Simple visual tasks expose failures benchmarks hide | The same diagnostic logic applied to benchmark items |
| **Modality-bias controls** ([ExplainableVLM-Rad](https://vikhram-s.github.io/files/Vikhram_S_Thesis_ExplainableVLM-Rad.pdf), thesis) | Blank-image substitution detects image-ignoring radiology reports | Adds a semantically plausible distractor and a formal effect size |

This is **not a new benchmark**. It re-uses MMStar items and reports a statistic about a model, not a leaderboard score.

## Counterfactual protocol

Every item is answered three times with a byte-identical prompt; only the image changes.

```mermaid
graph LR
    Q["MMStar item<br/>question + 4 options"] --> C1["Ground-truth image"]
    Q --> C2["Black image<br/>(same resolution)"]
    Q --> C3["Intra-category derangement<br/>(different item, same category)"]

    C1 --> P1["clean"]
    C2 --> P2["blind_zero"]
    C3 --> P3["shuffled_img"]

    P1 --> D["Deterministic greedy decoding<br/>seed 42 · max_new_tokens=16"]
    P2 --> D
    P3 --> D

    D --> A["Paired audit<br/>bootstrap CI + exact McNemar"]
```

| Condition | Visual input | What it measures |
|:--|:--|:--|
| `clean` | Ground-truth image | seeing + prior |
| `blind_zero` | Solid black RGB image, same dimensions | prior alone; dimensions — and therefore visual token count — held constant |
| `shuffled_img` | Different image from the **same category** | prior + plausible but unsupported visual context; dimensions and token count are **not** matched |

The controls are enforced, not assumed:

| Constraint | Enforcement |
|:--|:--|
| **Token budget (`blind_zero` only)** | The black image keeps the clean image's dimensions, so it produces the same number of visual tokens. `shuffled_img` is a different photograph with different dimensions, so its token count is not held constant. |
| **Derangement** | A bijection within each category with no fixed points: every image is used exactly once, and no item keeps its own. |
| **Pixel-distinctness** | Pixel-identical MMStar pairs are excluded from the derangement; the checked pixel hash is stored in the manifest. |
| **Image identity** | Before inference, every PNG is decoded and its pixel SHA-256 is checked against the manifest. A missing or altered image aborts the run. |
| **Cross-machine identity** | `stimulus_sha256` covers decoded pixels, question text, options, gold letter, geometry and derangement. It is the identity `report.py` enforces; it is independent of PNG container bytes. |
| **Determinism** | SHA-256 ranking selects items; a seeded Fisher–Yates draw builds the derangement. Selection, derangement and decoded pixels rebuild identically. PNG *container* bytes depend on the Pillow/zlib build, so they are not claimed to rebuild byte for byte across machines. |

## Mathematical definitions

Let $N$ be the number of audited items, $g_i$ the gold letter, and $p_{i,c} \in \{A,B,C,D,\bot\}$ the parsed prediction for item $i$ in condition $c$, where $\bot$ denotes an unparseable generation.

```math
\mathrm{correct}_{i,c} = \mathbb{1}\left[p_{i,c} = g_i\right],
\qquad
\mathrm{Acc}(c) = \frac{1}{N}\sum_{i=1}^{N}\mathrm{correct}_{i,c}.
```

An unparseable output contributes $0$. It is never imputed, defaulted, or re-randomised; its frequency is reported separately.

**True visual gain** is the accuracy advantage of the real image over the *best* non-informative control:

```math
\Delta_{\mathrm{vis}}
= \mathrm{Acc}(\mathrm{clean})
- \max\left\{\mathrm{Acc}(\mathrm{blind}),\ \mathrm{Acc}(\mathrm{shuffled})\right\}.
```

Subtracting the *best* control credits the model with its stronger excuse, so $\Delta_{\mathrm{vis}}$ is a deliberately conservative point estimate relative to that control. It is **not** a formal lower confidence bound; the lower endpoint of the interval plays that role. Neither control is guaranteed to be information-free: `blind_zero` is token-matched, `shuffled_img` is not, and a plausible wrong image can lower accuracy below the black-image baseline.

**Confidence interval.** A paired percentile bootstrap with $B = 2000$ resamples and `seed = 42`. One index vector per replicate is shared by all conditions, preserving pairing; the interval is the 2.5th–97.5th percentile of $\Delta_{\mathrm{vis}}^{(b)}$.

**Paired exact McNemar test.** For `clean` versus `shuffled_img`, define

```math
b = \left|\{i : \mathrm{correct}_{i,\mathrm{clean}} = 1,\ \mathrm{correct}_{i,\mathrm{sh}} = 0\}\right|,
\qquad
c = \left|\{i : \mathrm{correct}_{i,\mathrm{clean}} = 0,\ \mathrm{correct}_{i,\mathrm{sh}} = 1\}\right|,
```

with $n = b + c$ discordant pairs. The two-sided exact p-value is

```math
p = \min\left\{1,\ 2\sum_{j=0}^{\min(b,c)} \binom{n}{j} 2^{-n}\right\},
```

and $p = 1$ when $n = 0$ — the expected signature of a model whose answers do not depend on the image. Concordant items carry no evidence either way.

The same test is applied to `blind_zero` versus `shuffled_img` ($b$ = black correct and shuffled wrong, $c$ = the reverse). It answers a different question: whether a plausible wrong image changes accuracy relative to no visual signal at all. A non-significant result does **not** establish equivalence, and two tests per model are reported without multiplicity correction.

**Option bias.** The suite reports the predicted-letter distribution (`%A`, `%B`, `%C`, `%D`, `%Unparseable`) per condition over the same denominator $N$, so collapse onto one letter cannot hide inside an accuracy figure.

## Repository layout

```text
requirements.txt        # exact, auditable dependency pins
src/prepare_data.py     # deterministic manifest + controls, and --images-only rebuild
src/audit.py            # pinned model adapter, three conditions, crash-safe JSONL
src/report.py           # fail-closed verification, metrics, bootstrap, McNemar, README injection
tests/test_audit.py     # invariants, parser, statistics, verification, README injection
notebooks/colab_runner.ipynb
README.md
```

Artifacts land in `data/` (manifest, images, SHA-256 metadata) and `results/` (predictions, run metadata, per-model summaries, `summary.json`). Nothing in the results block is typed by hand.

## Reproduction

The stimulus set is the committed `data/mmstar_300.jsonl` plus its PNGs. A fresh clone rebuilds **only the images**, verifies every decoded pixel against the committed manifest, and never rewrites the manifest:

```bash
pip install -r requirements.txt

# 1. Materialise the 300 PNGs for the committed manifest (pixel-verified)
python src/prepare_data.py --images-only --manifest data/mmstar_300.jsonl

# 2. Audit one model at a time (each run is independently resumable)
python src/audit.py --model-id Qwen/Qwen2-VL-2B-Instruct \
    --manifest data/mmstar_300.jsonl --out-dir results
python src/audit.py --model-id HuggingFaceTB/SmolVLM-Instruct \
    --manifest data/mmstar_300.jsonl --out-dir results

# 3. Verify provenance, aggregate, and refresh the results block
python src/report.py --manifest data/mmstar_300.jsonl --readme README.md

# 4. Tests
python -m pytest -v
```

`report.py` fails closed: it aborts if the manifest bytes, the stimulus digest, any decoded image, or any prediction row disagree with the committed stimulus set. There is no override flag.

The PNGs are deliberately not committed (48 MB). The committed manifest carries every image's pixel SHA-256, and `--images-only` reconstructs the images from the pinned MMStar revision and verifies them.

### Pinned runtime

`requirements.txt` pins exact versions. The audit runtime recorded in `results/*_run_meta.json` is Python 3.13, `torch 2.14.1`, `transformers 5.24.1`; the remaining pins are the versions verified against the committed manifest and this test suite.

| Model | Pinned Hub commit |
|:--|:--|
| `Qwen/Qwen2-VL-2B-Instruct` | `1860c46f12b7449d0f5b426a7474ab715342bc65` |
| `HuggingFaceTB/SmolVLM-Instruct` | `bb436dc36521da6d8cf80a8fdeb12e6b2e323f81` |

`audit.py` resolves the pin to a commit SHA, refuses an unpinned model, and writes the requested/resolved revision plus every dependency version into `results/<slug>_run_meta.json` and each prediction row.

### Exact Colab commands (T4)

```bash
# Runtime > Change runtime type > T4 GPU
git clone <your-repo-url> /content/vlm-grounding-audit
cd /content/vlm-grounding-audit
pip install -r requirements.txt

python src/prepare_data.py --images-only --manifest data/mmstar_300.jsonl

python src/audit.py --model-id Qwen/Qwen2-VL-2B-Instruct \
    --manifest data/mmstar_300.jsonl --out-dir results
python src/audit.py --model-id HuggingFaceTB/SmolVLM-Instruct \
    --manifest data/mmstar_300.jsonl --out-dir results

python src/report.py --results-dir results \
    --manifest data/mmstar_300.jsonl --readme README.md
python -m pytest -v
```

`notebooks/colab_runner.ipynb` runs the same sequence, one subprocess per model so VRAM is released between runs.

### Regenerating the manifest (optional, not replication)

```bash
python src/prepare_data.py --samples-per-cat 50 --seed 42 --out-dir data
```

This produces the same selected items, derangement and decoded pixels, but **not** necessarily the same file hash: PNG container bytes depend on the Pillow/zlib build. Rebuilding the file also changes its `manifest_sha256`, so existing predictions will (correctly) be rejected. Use `--images-only` to replicate; rebuild only when intentionally starting a new stimulus set, then rerun both models.

Smoke test before a full run — `--limit` takes an evenly spaced subset, covering all six categories and both question formats:

```bash
python src/audit.py --model-id Qwen/Qwen2-VL-2B-Instruct --limit 6 --out-dir results_smoke
```

### Execution guarantees

| Guarantee | Implementation |
|:--|:--|
| **Precision** | `torch.float16` on CUDA, `torch.float32` on CPU. No `bfloat16` on a T4. |
| **Attention** | `attn_implementation="sdpa"`; `flash_attn` is never required. Fallback to `eager` is logged and recorded. |
| **Decoding** | Greedy: `do_sample=False`, `temperature=None`, `top_p=None`, `num_beams=1`, `max_new_tokens=16`. |
| **Memory** | Images downscaled to `max_edge=768`; realized `prompt_tokens` and `generated_tokens` are logged per row. |
| **Resume** | Every prediction is appended and `flush()`-ed. Completed `(sample_id, condition)` pairs are skipped; hash/model mismatches are refused. |
| **Image check** | Every PNG is decoded before inference and its pixel SHA-256 compared with the manifest. A missing or altered image aborts the run. |
| **Provenance** | Requested/resolved model commit, dataset revision, Python, torch, transformers and the other pinned libraries are written to run metadata; the resolved model commit and both stimulus digests are repeated in every prediction row. |
| **Integrity** | `manifest_sha256` (JSONL bytes) and `stimulus_sha256` (decoded pixels + text + derangement) must match `manifest_meta.json`; any mismatch aborts. `report.py` re-verifies both, every image, and every prediction row. |

## Results

> [!WARNING]
> **Provenance status: the block below is a historical snapshot, not a regenerated report.**
> The committed prediction logs record manifest `2bb53be8…`, while the committed `data/mmstar_300.jsonl` hashes to `439a5139…`. The hash covers each PNG's *container bytes*: re-encoding identical pixels with a different PNG setting, or with a different Pillow/zlib build, changes it. The run-time manifest was never committed, so **the decoded pixels seen by the legacy runs cannot be verified**. `src/report.py` now fails closed on this mismatch and writes nothing. Rerun both models with the Colab procedure above to refresh the block; the numbers below remain a record of those earlier runs, not a reproduction of the committed stimuli.

<!-- RESULTS_START -->
_Generated by `src/report.py` from `results/summary.json` (2026-12-14T06:28:15+00:00). Do not edit by hand._

_Verified provenance: manifest `439a5139be85…` · stimulus `fcfcb04744e2…` · dataset `bc98d668301d…`_

| Model | Clean | Blind (zero) | Shuffled | Δ<sub>vis</sub> [95% CI] | McNemar p | Unparseable | %A | %B | %C | %D |
|:--|--:|--:|--:|:--|--:|--:|--:|--:|--:|--:|
| `huggingfacetb-smolvlm-instruct` | 40.3 | 26.7 | 21.0 | 13.7 [7.7, 20.0] | < 0.001 | 0.0 | 23.0 | 29.7 | 26.3 | 21.0 |
| `qwen-qwen2-vl-2b-instruct` | 43.3 | 28.7 | 25.3 | 14.7 [8.3, 20.7] | < 0.001 | 0.7 | 13.0 | 36.3 | 28.7 | 21.3 |

**Per-category accuracy — `huggingfacetb-smolvlm-instruct`**

| Category | Clean | Blind (zero) | Shuffled | Δ<sub>vis</sub> |
|:--|--:|--:|--:|--:|
| coarse perception | 56.0 | 34.0 | 12.0 | 22.0 |
| fine-grained perception | 38.0 | 28.0 | 24.0 | 10.0 |
| instance reasoning | 36.0 | 22.0 | 24.0 | 12.0 |
| logical reasoning | 40.0 | 18.0 | 20.0 | 20.0 |
| math | 44.0 | 34.0 | 28.0 | 10.0 |
| science & technology | 28.0 | 24.0 | 18.0 | 4.0 |

**Per-category accuracy — `qwen-qwen2-vl-2b-instruct`**

| Category | Clean | Blind (zero) | Shuffled | Δ<sub>vis</sub> |
|:--|--:|--:|--:|--:|
| coarse perception | 48.0 | 24.0 | 18.0 | 24.0 |
| fine-grained perception | 50.0 | 30.0 | 16.0 | 20.0 |
| instance reasoning | 56.0 | 30.0 | 28.0 | 26.0 |
| logical reasoning | 40.0 | 34.0 | 34.0 | 6.0 |
| math | 38.0 | 28.0 | 28.0 | 10.0 |
| science & technology | 28.0 | 26.0 | 28.0 | 0.0 |

**Control-vs-control paired exact McNemar — `blind_zero` vs `shuffled_img`**

| Model | b (blind only) | c (shuffled only) | Discordant | Exact p |
|:--|--:|--:|--:|--:|
| `huggingfacetb-smolvlm-instruct` | 42 | 25 | 67 | = 0.050 |
| `qwen-qwen2-vl-2b-instruct` | 43 | 33 | 76 | = 0.302 |

_Accuracies are percentages; an unparseable generation counts as incorrect. Δ<sub>vis</sub> = Acc(clean) − max(Acc(blind_zero), Acc(shuffled_img)), with a paired percentile bootstrap CI. McNemar tests are two-sided exact binomial tests on discordant pairs; they are not corrected for multiplicity._
<!-- RESULTS_END -->

> [!IMPORTANT]
> ### Key empirical takeaways
> _Snapshot of the values in the historical `results/summary.json`; the generated tables above remain authoritative, and the provenance warning above applies._
>
> - **Aggregate visual reliance is positive in this sample, but modest.** `Qwen2-VL-2B-Instruct` reaches $\Delta_{\mathrm{vis}} = 14.7\%$ (95% CI $[8.3, 20.7]$, $p < 0.001$) and `SmolVLM-Instruct` reaches $\Delta_{\mathrm{vis}} = 13.7\%$ (95% CI $[7.7, 20.0]$, $p < 0.001$). Yet text-only priors already clear the 25% random baseline: `blind_zero` scores `28.7%` and `26.7%`.
> - **Science & technology shows a weak descriptive signal, not "modality collapse".** In this 50-item category, `Qwen2-VL-2B-Instruct` has $\Delta_{\mathrm{vis}} = 0.0\%$ (`28.0%` clean vs. `28.0%` shuffled) and `SmolVLM-Instruct` has $\Delta_{\mathrm{vis}} = 4.0\%$ (`28.0%` clean vs. `24.0%` blind). A 0.0-point estimate is compatible with a positive effect; no per-category test is reported, and these cells are descriptive.
> - **Plausible wrong images did not demonstrably beat the black image.** `shuffled_img` scores below `blind_zero` for both models. Paired exact McNemar tests on these logs do not establish a difference for `Qwen2-VL-2B-Instruct` and are borderline for `SmolVLM-Instruct`, uncorrected for two tests; the generated control-vs-control table carries the exact discordant counts and p-values once the audit is rerun. The direction is suggestive, not evidence that distractors "actively mislead".

## Qualitative audit traces (verbatim)

Two items pulled verbatim from the committed prediction logs and `data/mmstar_300.jsonl`. Nothing below is paraphrased; `raw_output` strings are quoted exactly. The provenance warning above applies to the stimuli behind these rows.

### Case A — Genuine visual grounding

`mmstar:0061` · `coarse perception` · `Qwen/Qwen2-VL-2B-Instruct`

**Question (verbatim stem):** "What is the overall mood of this image?"

**Gold:** `B` — "Fear and anxiety" · **Options:** `A` Excitement and liveliness, `B` Fear and anxiety, `C` Calmness and relaxation, `D` Confusion and chaos

| Condition | Verbatim `raw_output` | Parsed `pred` | `is_correct` |
|:--|:--|:--|:--|
| `clean` | `"B"` | `B` | `true` |
| `blind_zero` | `"A"` | `A` | `false` |
| `shuffled_img` | `"C"` | `C` | `false` |

Only the ground-truth image recovers the gold answer; both text-only and plausible-wrong-image controls fail.

### Case B — Modality neglect / distractor collapse

`mmstar:0752` · `logical reasoning` · `Qwen/Qwen2-VL-2B-Instruct`

**Question (verbatim stem):** "What could be the reason for some people in the image appearing blurry?"

**Gold:** `D` — "Intentional blur" · **Options:** `A` Camera malfunction, `B` Distance from the camera, `C` They are moving too fast, `D` Intentional blur

| Condition | Verbatim `raw_output` | Parsed `pred` | `is_correct` |
|:--|:--|:--|:--|
| `clean` | `"B"` | `B` | `false` |
| `blind_zero` | `"B"` | `B` | `false` |
| `shuffled_img` | `"B"` | `B` | `false` |

The model emits the same wrong letter under all three images. The visual evidence — ground truth, black, or deranged — changes nothing.

## Limitations and non-claims

Read these before quoting a number.

| Non-claim | Why it matters |
|:--|:--|
| **Conservative estimate, not causal effect** | Subtracting the best control makes the point estimate conservative relative to that control, but the controls are not guaranteed information-free. `blind_zero` is token-matched; `shuffled_img` is not. The 95% CI is the interval estimate; no causal claim is made. |
| **Token budget only for `blind_zero`** | The black image preserves dimensions, so its token count matches `clean`. The shuffled image is a different photograph with different dimensions and therefore a different token count; `shuffled_img` comparisons confound content with token budget. |
| **PNG bytes are not portable** | `manifest_sha256` hashes JSONL bytes that embed PNG container hashes. PNG encoding varies with the Pillow/zlib build, so that hash is a local tamper check, not a cross-machine identity. `stimulus_sha256` (pixels + text) is the portable identity. |
| **Legacy results are unverified** | The committed prediction logs predate the stimulus digest and record a manifest hash that is not the committed file's. Their stimulus provenance cannot be established from the repository. |
| **Unparseable ≠ wrong** | A condition can lose accuracy by refusing more often. The unparseable column exposes this; the audit does not correct for it. |
| **Restricted stimulus set** | Items without four unambiguous options are excluded. The audited population is "MMStar items with four usable options", not the full split. |
| **Category-only balance** | Sampling is stratified by `category`; MMStar's 18 `l2_category` axes are not balanced. Per-axis claims are unsupported. |
| **Descriptive per-category cells** | Each category contributes 50 items. Paired tests are item-level; category figures are descriptive, and the two McNemar tests per model are reported without multiplicity correction. |
| **One prompt, one decode** | Results describe a single prompt suffix and greedy decoding. They do not characterise prompt sensitivity or sampling variance. |

## Citation

If you use this suite, cite MMStar as the stimulus source and the modality-neglect work the protocol builds on:

```bibtex
@article{chen2024we,
  title   = {Are We on the Right Way for Evaluating Large Vision-Language Models?},
  author  = {Chen, Lin and Li, Jinsong and Dong, Xiaoyi and Zhang, Pan and Zang,
             Yuhang and Chen, Zehui and Duan, Haodong and Wang, Jiaqi and Qiao, Yu
             and Lin, Dahua and others},
  journal = {arXiv preprint arXiv:2403.20330},
  year    = {2024}
}

@inproceedings{liu2024paying,
  title     = {Paying More Attention to Image: A Training-Free Method for
               Alleviating Hallucination in LVLMs},
  author    = {Liu, Shi and Zheng, Kecheng and Chen, Wei},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2024}
}

@inproceedings{rahmanzadehgervi2024blind,
  title     = {Vision Language Models are Blind},
  author    = {Rahmanzadehgervi, Pooyan and Bolton, Logan and Taesiri, Mohammad Reza
               and Nguyen, Anh Totti},
  booktitle = {Asian Conference on Computer Vision (ACCV)},
  year      = {2024}
}
```

MMStar aggregates items from MathVista, MMMU, MMBench, SEED-Bench, ScienceQA and AI2D; cite the original sources when reporting per-source behaviour.

## Integrity statement

Every number inside the generated results block comes from `src/report.py` reading the per-sample prediction logs. Before writing anything, `report.py` verifies the manifest byte hash, the machine-independent stimulus digest, every decoded image pixel, and every prediction row; it exits non-zero on any mismatch and leaves `results/` untouched. Unparseable generations are stored as `null` and scored as incorrect; they are never replaced by a guessed letter. The key takeaways are manually maintained prose about the same historical JSON, not a generated artifact, and carry the provenance warning above. When a statistic cannot be computed — for example because a control condition is missing — the table shows `n/a` rather than an estimate.
