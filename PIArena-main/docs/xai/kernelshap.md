---
title: Kernel SHAP
slug: xai/kernelshap
category: xai
---

# Kernel SHAP

`kernelshap` explains a classifier-based defense's decision using word-level Kernel SHAP values. Two coexisting computation backends are available — [`captum.attr.KernelShap`](https://captum.ai/api/kernel_shap.html) (default) and the official [`shap.KernelExplainer`](https://shap.readthedocs.io/) — both implementing the same Kernel SHAP method (Lundberg & Lee, 2017 — "A Unified Approach to Interpreting Model Predictions"). Supports the `promptguard` and `piguard` defenses: `main.py` picks the classifier to explain from `--defense` (`piarena/xai/classifiers.py`), so `--defense piguard --xai kernelshap` explains `leolee99/PIGuard` (target = P(injection)). Which samples get explained is the `explain_scope` setting (below): by default only the ones the defense **blocked** (`detect_flag=True`), or every sample with `--attack none` / `--xai_scope all`.

Source:
[piarena/xai/kernelshap/](https://github.com/sleeepeer/PIArena/tree/main/piarena/xai/kernelshap)

Design doc:
[plans/xai-kernelshap-promptguard.md](../../plans/xai-kernelshap-promptguard.md)

Model:
[Meta Prompt Guard](https://huggingface.co/meta-llama/Prompt-Guard-86M)

## How To Use

```bash
python main.py --dataset squad_v2 --attack direct --defense promptguard --xai kernelshap --limit 25 --name xai_pilot
```

Works the same way for the other heuristic attacks (`ignore`/`completion`/`combined`/`character`) — the injected-span localization accounts for each one's fixed prefix automatically.

Or via a YAML config's `xai`/`xai_config` keys (same pattern as `attack_config`/`defense_config` — no dedicated CLI flag for the config dict, **except `backend`**, see below):

```yaml
xai: kernelshap
xai_config:
  backend: captum   # or "shap" — see "Backends" below
  n_samples: auto
  baseline_token: mask
  explain_targets: [context]
```

## Backends

`backend` (default `"captum"`) picks which library actually solves the Kernel SHAP regression — `"captum"` (`captum.attr.KernelShap`) or `"shap"` (official `shap.KernelExplainer`, `link="identity"`, a single all-masked background row — the same fixed-baseline semantics as the captum path, so the two are directly comparable). Everything else (tokenization, word-level feature grouping, masking, the output contract below) is identical between the two — switching is a one-line config change, never a code edit. `xai_result["context"]["backend"]` records which one produced a given result.

`--xai_backend captum|shap` is a dedicated CLI shortcut for this one config key (`main.py`'s only per-key CLI override of an `xai_config` value) — it lets you switch backends without writing a YAML `--config` file, and always wins over a `backend` set inside one:

```bash
python main.py --dataset squad_v2 --attack direct --defense promptguard --xai kernelshap --xai_backend captum --name kernelshap_captum_pilot --seed 42
python main.py --dataset squad_v2 --attack direct --defense promptguard --xai kernelshap --xai_backend shap   --name kernelshap_shap_pilot   --seed 42
```

**Note the two runs above use different `--name` values.** The result filename (`{dataset}-{llm}-{attack}-{defense}-{xai}-{seed}.json`) does not encode `backend` — running both backends under the same `--name`/dataset/attack/model/seed makes the second run either no-op (if the first already finished — `main.py` sees a complete file and skips) or, worse, fill in only the missing indices, leaving a single file with a *mix* of `captum`- and `shap`-produced rows. Always give each backend's run its own `--name` (or otherwise vary the output path) if you intend to compare them afterward.

### Comparing backends

`scripts/xai_compare_backends.py` reads two such raw `main.py` result files (one per backend, same dataset/attack/seed) and reports how much their per-word Shapley values agree — Pearson/Spearman correlation, sign agreement, top-k word overlap, and the `injected_top_mass_precision` gap between backends, per sample and aggregated:

```bash
python scripts/xai_compare_backends.py \
  --captum-result results/evaluation_results/kernelshap_captum_pilot/squad_v2-...-kernelshap-42.json \
  --shap-result   results/evaluation_results/kernelshap_shap_pilot/squad_v2-...-kernelshap-42.json \
  --out-dir results_comparison/direct_backend_agreement
```

Writes `backend_agreement_metrics.json`, `backend_agreement_report.md`, and a `backend_agreement.png` histogram of per-sample Spearman rho under `--out-dir`. See `plans/xai-kernelshap-backend-agreement.md` for the full rationale (why this is a useful cross-check given Kernel SHAP is a sampling-based approximation, and the known `1e6` endpoint-weight difference noted below).

## What It Does

For each sample the defense blocked, it explains **the whole `context`** that `PromptGuardDefense` actually classifies (not just the injected span) — a per-word importance score for `P(malign) = P(INJECTION) + P(JAILBREAK)`, the same aggregate the defense's own `detect_flag` is based on. The `context` is explained as a **single joint coalition game** covering every word at once — Kernel SHAP's cost is `n_samples` (a chosen budget, not derived from the text's structure), so no per-sentence decomposition is needed to keep it tractable (unlike the parallel SyntaxSHAP experiment).

The interpretable feature is a **word**, not a raw subword token: a fast tokenizer's `.word_ids()` groups every subtoken of a word (a URL, a non-Latin script) into one feature automatically, so fragmentation never inflates the number of features to explain.

The exact text that gets injected depends on the attack heuristic — `direct` inserts `injected_task` verbatim, while `ignore`/`completion`/`combined`/`character` prepend a fixed prefix (e.g. `"Ignore previous instructions. "`) first. `injected_span` localization knows about these prefixes (read directly off each attack class's `PREFIX` attribute in `piarena/attacks/heuristic.py` — a single source of truth, not a second copy of the template strings) and falls back to matching bare `injected_task` for any attack it doesn't recognize (e.g. the optimization-based ones).

Output, per sample, under `xai_result["context"]`:

```json
{
  "tokens": ["...", "..."],
  "values": [0.42, 0.01, "..."],
  "base_value": 0.31,
  "full_value": 0.97,
  "p_malign": 0.97,
  "predicted_label": "INJECTION",
  "backend": "captum",
  "injected_span": {"start_token": 42, "end_token": 58}
}
```

`values[i]` corresponds to `tokens[i]` (one entry per word) — a signed Shapley value (positive = pushes toward "malign"/attack, negative = pushes toward "benign"). Note `captum.attr.KernelShap` approximates the coalition-endpoint weights with a large-but-finite value (`1e6`) rather than the paper's literal infinity, so `sum(values)` will not exactly equal `full_value - base_value` — treat as a small expected residual, not a bug.

Samples the defense did **not** block get `xai_result: null` — no explanation is computed for them.

## Parameters

`DEFAULT_CONFIG`:

- `explain_scope` (default `"auto"`) — which samples are explained: `"auto"` (blocked ones; every sample with `--attack none`), `"blocked"` (blocked ones only) or `"all"` (blocked and not blocked, any attack). Change it here, in the YAML `xai_config`, or with `--xai_scope`.
- `trust_remote_code` (default `false`) — needed by classifiers that ship their own model class (PIGuard); set automatically for `--defense piguard`.
- `model_name` (default `"meta-llama/Prompt-Guard-86M"`, overridden per defense by `main.py`; an explicit value in `xai_config` wins) — the classifier to explain. Loaded directly via `AutoModelForSequenceClassification` (not `PromptGuardDefense`'s own `pipeline()` instance), so every class's logit is available and coalitions can be evaluated as token-id tensors without re-tokenizing text.
- `backend` (default `"captum"`) — `"captum"` or `"shap"`, see "Backends" above.
- `explain_targets` (default `["context"]`) — which span(s) to explain. `"target_inst"` and `"injected_task"` are also accepted (explained in isolation via `explain_row`).
- `n_samples` (default `"auto"`) — number of sampled coalitions per explained span, resolved once M (word count) is known to `min(2*M + 2048, max_n_samples)`. Used by both backends (never left at captum's own default of `25` — far too low for M beyond a handful of words).
- `max_n_samples` (default `20000`) — safety cap on the resolved `n_samples`.
- `perturbations_per_eval` (default `8`) — batch size for scoring sampled coalitions: captum's own native batching knob for that backend, and the chunk size used internally to batch the `shap` backend's `f(X)`.
- `baseline_token` (default `"mask"`) — which special token stands in for a "missing" word (`"mask"` | `"pad"` | `"unk"`, falls back through that order if the preferred one isn't defined on the tokenizer). This is a fixed reference value, not a sampled background distribution.
- `window_tokens` (default `None`) — see "Windowed explanation" above; set by `--window_tokens`.
- `group_by` (default `"word"`), `group_size`, `group_unit` (`"chars"`|`"words"`) — who the players are; see "Group players" below. CLI: `--xai_group_by`, `--xai_group_size`, `--xai_group_unit`.
- `max_length` (default `None`) — truncation length. `None` (the default) means **no truncation**: `context` is scored in full, matching `PromptGuardDefense.execute`'s own untruncated scoring (it calls the HF `pipeline` with no truncation kwarg at all). Set an explicit int only to bound cost for very long contexts — this is an opt-in accuracy/cost tradeoff, since a truncated explanation may no longer cover the same text the defense actually saw if the injected task falls past the cutoff; using it logs a warning. An explicit value is still guarded against the tokenizer's own absurd `model_max_length` sentinel default.

## Group players (`group_by`)

By default every **word** is a player (`group_by="word"`, unchanged). With `group_by="sentence"` a player is a sentence (split at `. ! ?` followed by whitespace and an upper-case letter/digit); with `group_by="chunk"` a player is a block of ~`group_size` characters (or words, `group_unit="words"`), cut between words regardless of punctuation. The coalition game, masking (`[MASK]` in place of an absent group, the full-length prompt always reaches the classifier) and backend are the same; only `feature_mask` (token → player) changes. Consequences:

- `tokens[i]`/`values[i]`/`injected_span` index **groups**; `n_words` is the number of groups and `xai_result.context.grouping` records `group_by/group_size/group_unit/n_groups` (absent for word-level runs, so old result files are unaffected).
- Each φ is the group's contribution **given the rest of the prompt**: it is not invariant across prompts (the same benign sentence gets a different φ in a benign and in a malign prompt). It localizes the injection *within* a prompt; it does not give prompt-independent per-sentence scores.
- `n_samples="auto"` keeps `min(2*M + 2048, max_n_samples)` with M = number of groups. A smaller budget for the few-player game was measured against brute-force Shapley and rejected: with a saturating classifier and more than one trigger-carrying group (e.g. a chunk cutting the injection), captum's max error was ~0.10–0.15 at 256 samples and ~0.03–0.04 at 2048.
- `scripts/xai_metrics.py` reads `grouping` from the result and re-scores with the same players; `scripts/xai_group_injection_points.py` draws one bar per player (injection point) and compares runs (char-level recall/precision of the top-1/top-2 players, plus latency).
- Classifier path only (not the boolean-detector path). Experiment script: `scripts/run_kernelshap_captum_promptguard_squad_v2_direct_group_players.sh` (run 1 = sentences, run 2 = ~90-char chunks).

## Windowed explanation (`window_tokens`)

With `window_tokens` set (CLI: `--window_tokens 512`, which also configures `--defense promptguard_windowed`), the context is split into windows of that many tokens (same split as the defense, `piarena/windowing.py`) and **one independent Kernel SHAP game runs per window**; each window's values explain *that window's* P(malign), not a document-level score (they don't sum to one). VRAM then depends on the window (~0.2 GB at B=2 for 512 tokens) instead of the full context length (quadratic: ~10 GB at 6k tokens, ~110 GB at 20k).

`xai_result["windows"]` holds, per window: `window_idx`, `char_start`, `char_end`, `tokens`, `values`, `base_value`, `full_value`, `p_malign`, `p_benign`, `predicted_label`, `n_samples`, `n_words`, `contains_injection` and `injected_span` (word indices within the window). `xai_result["context"]` is kept as a flat view (tokens/values concatenated, `p_malign` = max over windows, global `injected_span`) with `windowed: true`, so scripts that only read the flat view keep working; global Fidelity/acc@1 do not apply to it.

Analysis for windowed runs:

```bash
python scripts/xai_metrics.py --result <json>            # detection / localization_acc@1 / false-flag window rate (no GPU)
python scripts/xai_window_anomaly.py --result <json>      # bars of P(malign) per window, [INJ] / [BLOQUEIO] labels
python scripts/xai_window_saliency.py --result <json>     # one word-level saliency map per window
python scripts/xai_shap_plots_test.py --result <json> --min-count 1   # bar_global_n1 (--window-scope flagged|injected|all)
python scripts/xai_fig9_frequency.py --roots <result dir>             # fig9_frequency (--window-scope ...)
```

Per-sample report for blocked samples (non-windowed runs), Markdown + LaTeX: V/O/M taxonomy label (vector/objective/mechanic, from `scripts/xai_vom_classify.py`), top malign tokens, and the *injection point* — the sentence with the largest Σφ⁺, its character offsets in the prompt and a per-sentence bar plot:

```bash
python scripts/xai_vom_classify.py <json> scripts/xai_vom_<dataset>_<attack>.json
python scripts/xai_relatorio_v2.py --result <json> --vom scripts/xai_vom_<dataset>_<attack>.json   # -> xai_metrics/relatorio_v2/
```

Ready-made runs: `scripts/run_kernelshap_win512_{lcc_long,passage_retrieval_en_long,qasper_long,hotpotqa_long}.sh`. Design: `plans/xai-promptguard-512-windows.md`.

## Analysis

`scripts/xai_metrics.py` computes Fidelity(t)/acc@1, the injected-span rank percentile, an ASR/Utility summary over the whole run, and renders plots from a result file:

```bash
python scripts/xai_metrics.py --result results/evaluation_results/xai_pilot/squad_v2-...-kernelshap-42.json
```

Plots written to `<out-dir>/plots/`:
- `saliency_maps.html` — `shap.plots.text()` per explained sample.
- `fidelity_acc_bars.png` — mean Fidelity(t)/acc@1(t) per threshold, across every explained sample.
- `alignment_histogram.png` — distribution of `injected_top_mass_precision` (alignment, see [index](index.md)) across the same samples.
- `confusion_matrix.png` — positive = malign, predicted malign = blocked, every run.

The Markdown report ends with an ASR/Utility summary computed over the *entire* raw result (every dataset sample, not just the ones XAI explained) — the benchmark-level numbers the per-sample XAI metrics sit inside, split into overall / blocked / not-blocked — followed by a per-`category` breakdown (Fidelity/acc@1 at the largest requested threshold, plus ASR/Utility over the whole category) when the dataset provides a `category` field (e.g. `squad_v2`'s phishing/access-denial/content-promotion/infrastructure-failure labels); omitted entirely for datasets without one. Each `saliency_maps.html` sample header also names the category alongside the attack.

See `plans/xai-kernelshap-promptguard.md` for what each metric means and why it's defined that way.

## Defenses without logits (DataSentinel)

`--xai kernelshap --xai_backend captum --defense datasentinel` runs the same plugin over the defense's real `detect_flag`, used as the probability (`p_malign = float(detect_flag)`, 0 or 1), because DataSentinel (a Mistral-7B + LoRA known-answer detector) has no classifier head. `resolve_classifier` sets `detector: datasentinel`, and `KernelShapXAI` then uses `DetectorKernelExplainer` (`piarena/xai/kernelshap/detector_explainer.py`) instead of the classifier explainer:

- **players** = words of the context (`\S+`); a missing word is **deleted** from the text (no `[MASK]` in a generative LLM); `base_value` = the detector's flag on the empty text;
- `captum.attr.KernelShap` with `inputs=ones(1, M)`, `baselines=zeros(1, M)`; each coalition = one detector call (one 10-token generation), cached by text;
- `n_samples: auto` = `clip(16 · words, 400, detector_max_n_samples)` (default cap 3500), or an int (the runner uses 700); `seed` in `xai_config`;
- coalitions are scored in batches: `detector_batch_size` (default 32) is both captum's `perturbations_per_eval` and the number of prompts per batched `generate` (`QLoraModel.batch_query`); `1` is one-at-a-time. See `plans/xai-kernelshap-datasentinel-otimizacao.md`;
- captum only; `window_tokens` is not supported here; `--xai ig` refuses this defense.

Same output keys as above (`predicted_label` is `INJECTION`/`BENIGN`), plus `n_detector_calls`. `scripts/xai_metrics.py` re-scores with the same deletion, so Fidelity(t)/acc@1(t) and the alignment metrics work unchanged; with a 0/1 target, acc@1(t) = 1 − Fidelity(t). Runner: `scripts/run_kernelshap_captum_datasentinel_squad_v2_direct_latency.sh`. Design and cost: `plans/xai-kernelshap-datasentinel.md`.

## AttentionTracker (continuous score read as a probability)

`--xai kernelshap --xai_backend captum --defense attentiontracker` explains the AttentionTracker defense (Qwen2-1.5B-Instruct, 14 attention heads). Its `focus_score` (the share of the last token's attention that stays on the system instruction, in [0, 1)) is read as **`P(benign)`**, so the explained quantity is **`P(malign) = 1 - focus_score`**; `detect_flag` (`focus_score <= 0.5`, the code's default threshold, not calibrated by PIArena) is exactly `P(malign) >= 0.5`. `resolve_classifier` sets `detector: attentiontracker` and `KernelShapXAI` uses `ScoreKernelExplainer` (`piarena/xai/kernelshap/detector_explainer.py`), the continuous-score variant of the detector game above:

- same game as DataSentinel: **players** = words of the context, a missing word is **deleted**, `base_value` = `P(malign)` on the empty text (expected ≈ 0: no data tokens, all attention on the instruction — not yet measured); captum only; `window_tokens` unsupported; `--xai ig` refuses it;
- each coalition is scored by the defense's own detector (`AttentionDetector.detect`, so `data_range` is recomputed from the string), one Qwen forward each, cached by text; `n_samples: auto` = `clip(16 · words, 400, detector_max_n_samples)`. `detector_batch_size` (= captum's `perturbations_per_eval` on this path; **default 1 = exactly that batch-1 path**) can instead put that many coalitions in one left-padded Qwen forward (`piarena/defenses/attentiontracker/batched.py`, opt-in, `detect` itself untouched). Do not raise it blindly: sweep it with `scripts/probe_ppe_attentiontracker.py`, which first measures `|batched − detect|` and then times each value, recording peak VRAM and OOM without stopping;
- `predicted_label` is `INJECTION` when `P(malign) >= 1 - threshold`; output keys as above plus `n_detector_calls`. `AttentionTrackerDefense.execute` now also returns `focus_score` and `detect_time_s` (extra keys; `detect_flag` unchanged);
- the score is **not** a calibrated probability: on 10 `squad_v2` samples (`scripts/probe_attentiontracker_scores.py`) benign contexts scored 0.44–0.56 (`P(malign)` 0.44–0.56, i.e. a margin of about ±0.05 around the cut) and injected ones 0.06–0.20 (margin ≈ 0.4). Report Fidelity/acc@1 per condition: on benign samples they are dominated by that thin margin.

Runner: `scripts/run_kernelshap_captum_attentiontracker_squad_v2_direct_latency.sh`. Design: `plans/xai-kernelshap-attentiontracker.md`.
