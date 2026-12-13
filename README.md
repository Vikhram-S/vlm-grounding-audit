# VLM-Grounding-Audit: Counterfactual Visual-Reliance Auditing for Vision-Language Models

A small, reproducible suite that asks a blunt question about any vision-language
model: **when its answer changes, is it the image that changed it?**

Benchmark accuracy alone cannot answer this. A multiple-choice score mixes three
quantities that researchers usually want to separate: what the model can see,
what it can guess from the question text, and what it memorised during
pretraining. This repository isolates the first quantity by holding the question
fixed and varying only the visual evidence.

The protocol is a counterfactual one. Every item is answered three times — with
the ground-truth image, with a blank image, and with a semantically plausible
but wrong image — and the audit reports how much accuracy the real image actually
buys over the best non-informative control.

---

## Motivation

The stimulus set is drawn from **MMStar** [Chen et al., 2024], a benchmark
constructed specifically to be *vision-indispensable*: samples were filtered so
that a strong language model cannot answer them from text alone, and so that
contamination from pretraining data is minimised. That construction guarantee is
a property of the *dataset*. It is not a property of any particular model at
inference time. A model can score above chance on MMStar while barely reading
the pixels.

Two documented failure modes make this concrete. Liu et al. [ECCV 2024]
describe **text inertia**: LVLMs keep producing the same descriptions when the
image is removed entirely, indicating that image tokens are being neglected in
favour of the language prior. Rahmanzadehgervi et al. [ACCV 2024] show that
models which perform well on conventional benchmarks still fail absurdly simple
low-level visual tasks, and trace part of the failure to how images are tokenised
and decoded. Aggregate accuracy hides both phenomena, because a language prior
that happens to be right is indistinguishable from perception in a single
number.

This suite adapts the modality-blindness control design introduced in
**ExplainableVLM-Rad** — where an image was replaced by a blank one to test
whether a report depended on the scan at all — and moves it onto
vision-indispensable reasoning. The extension is the middle condition: a blind
image only tests "did the model look?", whereas a *shuffled, category-matched*
image tests "did the model look at something that could plausibly support the
answer?". A model that answers from the language prior alone is unmoved by
either substitution; a model that genuinely reads the image degrades under both.

## Positioning relative to related work

| Line of work | What it establishes | What this suite adds |
|:--|:--|:--|
| **MMStar** [Chen et al., 2024] | A curated, vision-indispensable MCQ benchmark with six core capabilities | Per-model, per-item measurement of whether the model exploits that property |
| **Text inertia / image neglect** [Liu et al., ECCV 2024] | Outputs can be invariant to image removal; attention to image tokens is the lever | A paired, per-sample estimate of the accuracy actually attributable to the image, with a confidence interval |
| **VLM blindness probes** [Rahmanzadehgervi et al., ACCV 2024] | Deliberately simple visual tasks expose failures that benchmarks hide | The same diagnostic logic applied to benchmark items, so results stay comparable to published scores |
| **Modality-bias controls** (ExplainableVLM-Rad) | Blank-image substitution detects reports that ignore the image | Adds the semantically plausible distractor condition and a formal effect size |

The audit is deliberately *not* a new benchmark. It re-uses MMStar items and
reports a statistic about a model, not a score for a leaderboard.

## Counterfactual protocol

Every manifest item is evaluated under three conditions, with the prompt held
byte-identical:

| Condition | Visual input | What it measures |
|:--|:--|:--|
| `clean` | the ground-truth image | seeing + prior |
| `blind_zero` | `Image.new("RGB", img.size, (0, 0, 0))` — solid black, same dimensions | prior alone, with the visual token budget held constant |
| `shuffled_img` | a different image from the **same category**, pixel-distinct from the clean one | prior + plausible but unsupported visual context |

Design constraints that are enforced, not assumed:

1. **Same geometry for the blank control.** The black image keeps the clean
   image's dimensions, so both conditions produce the same number of visual
   tokens. A size mismatch would confound "no signal" with "fewer tokens".
2. **The shuffled image is a derangement.** The mapping is a bijection within
   each category with no fixed points (`shuffled_index != index`), so every
   item's image is used exactly once and no item keeps its own image.
3. **Pixel-distinctness.** MMStar contains pixel-identical image pairs inside a
   category. Pairing them would silently make `shuffled_img` equal to `clean`,
   so the derangement excludes those pairs and the manifest stores the pixel
   hash it checked.
4. **Determinism.** Item selection is a SHA-256 ranking within category, and the
   derangement is a seeded Fisher–Yates draw with a deterministic fallback.
   Rebuilding the manifest with the same seed reproduces it byte for byte, which
   the recorded manifest hash verifies.

## Mathematical definitions

Let $N$ be the number of audited items, $g_i$ the gold letter, and
$p_{i,c} \in \{A,B,C,D,\bot\}$ the parsed prediction for item $i$ in condition
$c$, where $\bot$ denotes an unparseable generation. Correctness is

$$
\mathrm{correct}_{i,c} = \mathbb{1}\left[p_{i,c} = g_i\right],
\qquad
\mathrm{Acc}(c) = \frac{1}{N}\sum_{i=1}^{N}\mathrm{correct}_{i,c}.
$$

An unparseable output contributes $0$. It is never imputed, defaulted, or
re-randomised; its frequency is reported separately so a refusal-heavy condition
cannot be mistaken for a low-accuracy one.

**True visual gain.** The headline quantity is the accuracy advantage of the real
image over the *best* non-informative control:

$$
\Delta_{\text{vis}}
= \mathrm{Acc}(\text{clean})
- \max\left\{\mathrm{Acc}(\text{blind\_zero}),\ \mathrm{Acc}(\text{shuffled\_img})\right\}.
$$

Taking the maximum makes $\Delta_{\text{vis}}$ a conservative lower bound on
visual reliance: it credits the model with the strongest excuse available to it.
The two pairwise differences are reported alongside it.

**Confidence interval.** A paired percentile bootstrap with $B = 2000$ resamples
and `seed = 42`. Each replicate draws one index vector and evaluates all three
conditions on that *same* vector, preserving the pairing; resampling conditions
independently would inflate the interval. The reported interval is the 2.5th and
97.5th percentiles of $\Delta_{\text{vis}}^{(b)}$.

**Paired exact McNemar test.** For `clean` versus `shuffled_img`, let

$$
b = \#\{i : \mathrm{correct}_{i,\text{clean}} = 1,\ \mathrm{correct}_{i,\text{sh}} = 0\},
\qquad
c = \#\{i : \mathrm{correct}_{i,\text{clean}} = 0,\ \mathrm{correct}_{i,\text{sh}} = 1\},
$$

with $n = b + c$ discordant pairs. The two-sided exact p-value is

$$
p = \min\left\{1,\ 2\sum_{j=0}^{\min(b,c)} \binom{n}{j} 2^{-n}\right\},
$$

and $p = 1$ when $n = 0$ — the expected signature of a model whose answers do not
depend on the image. The test conditions on the discordant pairs, so items both
conditions get right or wrong carry no evidence either way.

**Option bias.** For each condition the suite reports the distribution of
predicted letters, `%A`, `%B`, `%C`, `%D`, `%Unparseable`, over the same
denominator $N$. A model that collapses onto one letter can score well on a
category whose gold distribution happens to match; the skew table makes that
visible rather than leaving it inside an accuracy figure.

## Repository layout

```
requirements.txt
src/prepare_data.py     # deterministic manifest + control construction
src/audit.py            # model adapter, three conditions, crash-safe JSONL
src/report.py           # metrics, bootstrap, McNemar, README injection
tests/test_audit.py     # invariants, parser, statistics, README injection
notebooks/colab_runner.ipynb
README.md
```

Artifacts are written to `data/` (manifest, images, metadata with SHA-256
hashes) and `results/` (predictions, run metadata, per-model summaries,
`summary.json`). Nothing in the results section of this file is typed by hand:
`src/report.py` regenerates it from the verified JSON summaries.

## Reproduction

```bash
pip install -r requirements.txt

# 1. Build the stimulus set (defaults: 50 items per category, seed 42)
python src/prepare_data.py --samples-per-cat 50 --seed 42 --out-dir data

# 2. Audit one model at a time (each run is independently resumable)
python src/audit.py --model-id Qwen/Qwen2-VL-2B-Instruct
python src/audit.py --model-id HuggingFaceTB/SmolVLM-Instruct

# 3. Aggregate and refresh the results block in this README
python src/report.py

# 4. Tests
pytest -v
```

Smoke test before committing to a full run — `--limit` takes an evenly spaced
subset so all six categories and both question formats are represented:

```bash
python src/audit.py --model-id Qwen/Qwen2-VL-2B-Instruct --limit 6 --out-dir results_smoke
```

The notebook `notebooks/colab_runner.ipynb` runs the same sequence on a free
Colab T4 (15 GB, Turing SM75): one subprocess per model so VRAM is released
between runs, then zips `results/` and the updated `README.md` for download.

### Execution guarantees

- **Precision.** `torch.float16` on CUDA, `torch.float32` on CPU. Turing has no
  native `bfloat16` tensor-core path, so `bf16` is never used on a T4.
- **Attention.** `attn_implementation="sdpa"`; `flash_attn` is never required.
  If SDPA is unavailable the fallback to `eager` is logged and recorded in the
  run metadata rather than applied silently.
- **Decoding.** Greedy (`do_sample=False`, `temperature=None`, `top_p=None`,
  `num_beams=1`) with `max_new_tokens=16`. This is explicit because some
  checkpoints ship `do_sample=True` in their `generation_config.json`.
- **Memory.** Images are downscaled to `max_edge=768` before the processor sees
  them, and the SmolVLM-family processor is capped at the same longest edge so
  its default upscaling cannot blow the budget. The realized prompt length and
  generated-token count are written to every prediction row (`prompt_tokens`,
  `generated_tokens`), so token-budget drift stays auditable rather than hidden.
- **Resume.** Every prediction is appended and `flush()`-ed immediately. On
  restart, completed `(sample_id, condition)` pairs are skipped, and a run whose
  model id or manifest hash differs from the existing results is refused rather
  than merged.
- **Integrity.** `prepare_data.py` writes SHA-256 hashes for the manifest, the
  image set and the sampling configuration. `audit.py` verifies the manifest
  hash before running: a mismatch aborts, and an absent `manifest_meta.json` is
  reported (and recorded as `manifest_verified: false` in the run metadata)
  rather than treated as a pass. Every prediction row records the hash, so
  results cannot be silently combined across different stimulus sets.

## Results

<!-- RESULTS_START -->
_Generated by `src/report.py` from `results/summary.json` (2026-12-13T10:34:13+00:00). Do not edit by hand._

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

_Accuracies are percentages; an unparseable generation counts as incorrect. Δ<sub>vis</sub> = Acc(clean) − max(Acc(blind_zero), Acc(shuffled_img)), with a paired percentile bootstrap CI._
<!-- RESULTS_END -->

## Limitations and non-claims

- `Δ_vis` is a **lower bound** on visual reliance, not a causal estimate of
  "how much the model uses the image". The `max` over controls is conservative
  by construction, and both conditions still present *some* image tokens.
- **Unparseable ≠ wrong.** A condition can lose accuracy purely by refusing
  more often. The unparseable column exists so readers can check whether an
  effect is driven by refusals; the audit reports it but does not correct for it.
- **Scope of the stimulus set.** MMStar items whose option block is not four
  unambiguous options are excluded when the manifest is built (placeholder
  `nan` options, duplicated option text, gold letters outside the option set).
  The exact eligibility counts are written to `data/manifest_meta.json`, and the
  audited population is therefore "MMStar items with four usable options", not
  the full split.
- **Balance.** Sampling is stratified by `category` only. MMStar's 18
  `l2_category` axes are not balanced inside a category, so the realized
  histogram is recorded in the manifest metadata and per-axis claims are not
  supported.
- **Statistical power.** With the default manifest each category contributes a
  small number of items, so per-category figures are descriptive; the paired
  tests are reported at the item level.
- **One prompt, one decode.** Results describe a single fixed prompt suffix and
  greedy decoding. They do not characterise prompt sensitivity or sampling
  variance, and no prompt tuning was performed.

## Citation

If you use this suite, please cite MMStar as the source of the stimuli, together
with the modality-neglect and visual-reliance work the protocol builds on:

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

MMStar aggregates items from MathVista, MMMU, MMBench, SEED-Bench, ScienceQA and
AI2D; please cite the original sources when reporting per-source behaviour.

## Integrity statement

No number in this file is hand-written. The results block is generated by
`src/report.py` from `results/summary.json`, which is derived from per-sample
prediction logs. Unparseable generations are recorded as `null` and scored as
incorrect; they are never replaced by a guessed letter. If a run cannot produce a
statistic — for example because a control condition is missing — the table shows
`n/a` rather than an estimate.
