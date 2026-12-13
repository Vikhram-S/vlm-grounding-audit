\# AGENTS.md — Research Engineering \& Anti-Hallucination Contract



\## 1. Epistemic \& Anti-Hallucination Rules (NON-NEGOTIABLE)

\- Zero Fabricated Data NEVER write, estimate, simulate, or hardcode benchmark metrics, accuracy numbers, p-values, confidence intervals, latency figures, or sample model outputs anywhere in code, tests, docstrings, or `README.md`.

\- Single Source of Truth `README.md` tables MUST be populated exclusively by `srcreport.py` reading verified JSON summaries in `results`. Never manually type numbers into `README.md`.

\- No Silent Fallbacks If a model generation fails regex extraction (`A`, `B`, `C`, or `D`), record `pred = null` and `is\_unparseable = true`. Never default unparseable outputs to `A` or random choices.

\- No Unverified APIs Verify exact Hugging Face `transformers` class names (`AutoProcessor`, `Qwen2VLForConditionalGeneration`  `AutoModelForVision2Seq`) and chat template formatting before writing model inference code.



\## 2. Google Colab T4 GPU Compatibility (15 GB VRAM  Turing SM75)

\- Precision Tesla T4 GPUs do NOT natively accelerate `bfloat16` in Tensor Cores. ALWAYS use `torch.float16` on CUDA (`torch.float32` on CPU).

\- Attention Implementation Do NOT require `flash\_attn` (fails to compile on Colab T4). Explicitly pass `attn\_implementation=sdpa` or `eager`.

\- Memory Hygiene Use `torch.inference\_mode()`, cap `max\_new\_tokens=16`, resize images to `max\_edge=768` before processor ingestion to prevent OOM spikes, and run `gc.collect(); torch.cuda.empty\_cache()` between models.

\- Crash-Safe Resuming Append every prediction immediately (`flush()`) to `results{model\_slug}\_predictions.jsonl` and skip already-evaluated `(sample\_id, condition)` pairs on restart.



\## 3. Reproducibility \& Scientific Rigor

\- Determinism Fix `seed=42` across `random`, `numpy`, and `torch`. Use greedy decoding (`do\_sample=False`, `temperature=None`, `top\_p=None`).

\- Counterfactual Visual Controls Every sample must be evaluated under three controlled conditions

&#x20; 1. `clean` Ground-truth image + question.

&#x20; 2. `blind\_zero` Solid black RGB image (`Image.new(RGB, img.size, (0, 0, 0))`) + question (measures pure LLM text prior).

&#x20; 3. `shuffled\_img` Deterministic intra-category image derangement (`shuffled\_id != sample\_id`, identical `category`) + question (measures hallucination under semantically plausible wrong visual context).

\- Statistical Rigor `srcreport.py` must compute 95% bootstrap confidence intervals (`n\_boot=2000`, `seed=42`) for True Visual Gain ($Delta\_{text{vis}}$) and paired exact McNemar's p-values comparing `clean` vs. `shuffled\_img`.



\## 4. Repository Structure

Keep the codebase flat, clean, and dependency-minimal

\- `requirements.txt`

\- `srcprepare\_data.py`

\- `srcaudit.py`

\- `srcreport.py`

\- `teststest\_audit.py`

\- `notebookscolab\_runner.ipynb`

\- `README.md`

