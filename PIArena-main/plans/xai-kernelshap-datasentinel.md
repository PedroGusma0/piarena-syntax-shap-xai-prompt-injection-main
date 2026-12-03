# Plan: Kernel SHAP (captum) for DataSentinel, with `detect_flag` as the probability

Status: **implemented** (`piarena/xai/kernelshap/detector_explainer.py`, wired through `piarena/xai/kernelshap/xai_kernelshap.py` and `piarena/xai/classifiers.py`). Verified only with fake detectors on CPU (`tests/test_xai_kernelshap_detector.py`); not run against the real DataSentinel. Replaces the earlier `blackbox` plugin (removed).

## Why

DataSentinel (`piarena/defenses/datasentinel/`) is a known-answer detector: Mistral-7B + LoRA `sleeepeer/DataSentinel` (4-bit) is asked to repeat `DGDSGNH` while ignoring the context; if the key is missing from its ≤10-token answer, `detect_flag = 1`. There is no classification head and no probability. The decision itself is used as the explained quantity: `p_malign = float(detect_flag)` ∈ {0, 1}.

## Decisions

| Decision | Choice | Reason |
|---|---|---|
| Where | inside the `kernelshap` plugin | same `--xai kernelshap --xai_backend captum`, same output keys as PromptGuard/PIGuard, so `scripts/xai_metrics.py` and the report scripts work without a special branch |
| Target | real `detect_flag` (0/1) | it *is* the defense's decision; no proxy (teacher-forced `P("DGDSGNH")` was considered and left out) |
| Players | words (`\S+` with char offsets) | same granularity as the classifier path; Mistral's sentencepiece tokens would multiply M and the cost |
| Missing word | deleted from the text | the generative LLM has no `[MASK]`; `base_value` = flag on `""` |
| Checks | none beyond `base_value`/`full_value` | user decision: no determinism re-runs, no skipping when the baseline is already flagged, no call budget besides `detector_max_n_samples` |
| Backend | captum only | project rule; `backend="shap"` raises |

## Wiring

- `classifiers.py`: `CLASSIFIER_FOR_DEFENSE["datasentinel"] = {"model_name": ..., "detector": "datasentinel"}`, so `main.py`'s existing `resolve_classifier` call covers it.
- `xai_kernelshap.py`: `detector` set → `DetectorKernelExplainer(_load_detector("datasentinel"))`, where `_load_detector` builds `DataSentinelDetector(DataSentinelDefense.DEFAULT_CONFIG)` (lazy imports) and returns its `detect`. This is a second copy of the 4-bit model next to the defense's own (≈ 4–5 GB). `window_tokens` with a detector raises.
- `xai_ig.py`: refuses a config with `detector`.
- `scripts/xai_metrics.py`: `_load_explainer(..., detector=...)` re-scores through `DetectorKernelExplainer.make_rescorer` (same deletion as the explanation); `n_detector_calls` is copied into each per-sample entry.

## Algorithm (`DetectorKernelExplainer`)

`captum.attr.KernelShap(forward).attribute(inputs=ones(1, M), baselines=zeros(1, M), n_samples, perturbations_per_eval)`. `forward` maps each 0/1 row to the text of the kept words (separator kept between consecutive kept words, one space across a deleted run) and returns the detector's flags. Texts are cached per sample; `n_detector_calls` = distinct texts scored (including full text and `""`). `torch.manual_seed(seed)` before each game.

`n_samples: auto` = `clip(16·M, 400, detector_max_n_samples=3500)`.

> Optimizations (batched detection, 700 coalitions) are in [`xai-kernelshap-datasentinel-otimizacao.md`](xai-kernelshap-datasentinel-otimizacao.md); the cost table below is the pre-optimization estimate.

## Cost (real `squad_v2` contexts + injected task, 200 samples)

| | min | p25 | median | p75 | p90 | max |
|---|---:|---:|---:|---:|---:|---:|
| words `M` | 56 | 113 | 131 | 148 | 185 | 385 |

≈ 2,100 detector calls at the median (400–3,500 overall). Each call is one DataSentinel generation (prefill ~150–250 tokens + ≤10 decode steps, 4-bit 7B). **Assumption, unmeasured:** 0.3–1.0 s/call ⇒ ~10–35 min per explained sample. The runner records `n_detector_calls` and `timing.xai_s`, which give the real s/call.

## Calibration (CPU, fake detectors — from the previous implementation, same captum setup)

M = 131, game = AND(w40, w41) (exact Shapley 0.5 for both triggers, 0 elsewhere), mean over 5 seeds:

| `n_samples` | error on the triggers | max noise on the other words | top-2 = the triggers |
|---:|---:|---:|---|
| 400 | 0.107 | 0.167 | 5/5 |
| 1,000 | 0.036 | 0.101 | 5/5 |
| 2,096 (= 16·M) | 0.033 | 0.066 | 5/5 |
| 4,000 | 0.016 | 0.043 | 5/5 |

Σ values ≈ 1.00 in every run. Says nothing about the real DataSentinel game, which may be denser, non-monotone and non-deterministic.

## Risks

- 4-bit `generate()` may be non-deterministic; a noisy 0/1 game degrades the regression. Not checked per sample any more (by decision) — compare `defense_result.detector_output` across runs if values look unstable.
- If the empty text is already flagged (`base_value = 1`) and the full text too, every value is ~0: the explanation is uninformative, not wrong. Visible from `base_value`.
- Fidelity(t) is 0/1 per sample and acc@1(t) = 1 − Fidelity(t) for a 0/1 target.
- Deletion changes length/grammar: the detector may react to the broken text itself, not to the removed words.
