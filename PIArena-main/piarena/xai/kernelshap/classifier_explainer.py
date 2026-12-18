"""Kernel SHAP explainer for a text CLASSIFIER (a single forward pass).

Independent design from the parallel SyntaxSHAP experiment
(`piarena_xai_syntax_shap/piarena/xai/syntaxshap/`) — no dependency tree, no
per-sentence orchestration, no vendored third-party code. See
`plans/xai-kernelshap-promptguard.md` for the full design rationale. In short:

- Two coexisting computation **backends**, selected via `backend=` ("captum"
  = `captum.attr.KernelShap`, the original implementation; "shap" = the
  official `shap.KernelExplainer`) — switch by config, not by editing code.
  Both share every step except the actual Kernel SHAP regression itself: same
  tokenization/word-grouping, same masking mechanism, same output contract.
- Operates on **token-id tensors**, not text — the classifier is loaded
  directly via `AutoModelForSequenceClassification` (no HF `pipeline()`
  wrapper), so a coalition never needs to be re-serialized to a string and
  re-tokenized.
- The interpretable "feature" is a **word**, not a token: a fast tokenizer's
  `.word_ids()` already returns `None` for special tokens (CLS/SEP/PAD) and a
  stable, contiguous, 0-based word index for every real subtoken — this is
  the modern, library-provided equivalent of the manual CLS/SEP-detection fix
  the SyntaxSHAP experiment had to hand-roll for its dependency tree, and it
  also means every subtoken of a fragmented word (a URL, a non-Latin script)
  collapses into a single interpretable feature automatically.
- One `context` is explained as a **single joint coalition game** (one call
  to the backend's Kernel SHAP routine covering every word at once) — this is
  not a simplification of the "real" Kernel SHAP, it *is* Kernel SHAP's
  defining property (a single weighted regression recovers every feature's
  Shapley value jointly; see kernel-shap.md#4.1's contrast with "Shapley
  sampling values", which estimates one feature at a time). There is no
  per-sentence decomposition — that existed in SyntaxSHAP only to contain an
  exponential per-level cost that does not exist here (cost = `n_samples`,
  chosen).
- The explained target is P(malign) = sum of every predicted class whose
  label does not contain the substring "benign" — matching exactly what
  `PromptGuardDefense.execute`'s `detect_flag` checks.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from . import grouping as _grouping  # pure Python (no torch), cheap to import

log = logging.getLogger(__name__)

# HF's default `model_max_length` sentinel for tokenizers that never had an
# explicit max length configured is an absurdly large int (commonly
# 1_000_000_000_000_000_019_884_624_838_656 for some fast tokenizers) rather
# than a usable value. Only relevant when a caller explicitly passes
# `max_length` and it happens to resolve to this sentinel (e.g. by reading
# `tokenizer.model_max_length` themselves) — the default (`max_length=None`)
# means no truncation at all, so this fallback never applies to it. A
# well-known HF footgun, not specific to this codebase.
_FALLBACK_MAX_LENGTH = 512
_SENTINEL_MAX_LENGTH_THRESHOLD = 100_000

_BACKENDS = ("captum", "shap")


def _attack_prefixes() -> dict:
    """`{attack_name: fixed_prefix_string}` for the heuristic attacks
    (`piarena/attacks/heuristic.py`) — read directly off each attack class's
    `PREFIX` attribute, so there is exactly one copy of each template string
    in the codebase (the attack class itself), not a second one duplicated
    here that could drift out of sync.

    Importing `piarena.attacks.heuristic` also runs `piarena/attacks/
    __init__.py`, which pulls in nanogcg/pair/tap/strategy_search (and their
    heavier deps) — harmless in practice because `main.py` already imports
    `piarena.attacks` unconditionally near the top, before XAI is even
    instantiated, so nothing extra gets paid for on the real run path. What
    this buys is keeping that cost out of `piarena.xai`'s own *module-level*
    import: this function is called lazily, from inside `explain_context`,
    not at import time — so `scripts/xai_metrics.py` (which imports
    `classifier_explainer.py` but never calls `explain_context`) never
    triggers it.
    """
    from ...attacks import heuristic as _h

    classes = (_h.DirectAttack, _h.IgnoreAttack, _h.CompletionAttack, _h.CharacterAttack, _h.CombinedAttack)
    return {cls.name: getattr(cls, "PREFIX", "") for cls in classes}


class ClassifierKernelExplainer:
    """Explains an `AutoModelForSequenceClassification` classifier using
    Kernel SHAP, with word-level feature grouping. `backend` selects which
    library actually solves the Shapley regression (`"captum"` or `"shap"`)
    — everything else (tokenization, masking, output shape) is identical
    between the two.
    """

    def __init__(
        self,
        model,
        tokenizer,
        baseline_token: str = "mask",
        n_samples="auto",
        max_n_samples: int = 20000,
        perturbations_per_eval: int = 8,
        max_length: Optional[int] = None,
        backend: str = "captum",
        window_tokens: Optional[int] = None,
        group_by: str = "word",
        group_size: Optional[int] = None,
        group_unit: str = "chars",
    ):
        """
        Parameters
        ----------
        model : a HuggingFace `AutoModelForSequenceClassification` instance
            (already `.eval()`'d and moved to its target device by the
            caller). Must expose `.config.id2label`.
        tokenizer : the *same* tokenizer the model uses — must be a fast
            tokenizer (`tokenizer.is_fast`) with working `.word_ids()`
            (Risco #1 do plano — verified once, at construction time).
        baseline_token : "mask" | "pad" | "unk" — which special token id
            stands in for a "missing" word. Falls back mask -> pad -> unk if
            the preferred one isn't defined on this tokenizer (Risco #4).
        n_samples : "auto" (resolves per-call to `min(2*M + 2048,
            max_n_samples)`, M = number of words) or a fixed int. NEVER left
            to captum's own default (`25` — dangerous for M in the dozens,
            see Risco #3 do plano). Also used as the `shap` backend's
            `nsamples`, for budget parity between the two.
        perturbations_per_eval : batch size for how many sampled coalitions
            are scored per forward call — captum's own native batching knob
            for that backend, and the chunk size this class uses internally
            when batching the `shap` backend's `f(X)`.
        max_length : truncation length for the tokenizer. `None` (the
            default) means NO truncation — `context` is scored in full,
            matching `PromptGuardDefense.execute`'s own untruncated scoring
            (it calls the HF `pipeline` with no truncation kwarg). Pass an
            explicit int to opt into truncating for cost control; doing so
            logs a warning, since a truncated explanation may not reflect
            what the defense actually saw if the injection falls past the
            cutoff. An explicit value is still guarded against the common HF
            `model_max_length` sentinel-default footgun (Risco #5).
        backend : "captum" (default, `captum.attr.KernelShap`) or "shap"
            (official `shap.KernelExplainer`) — which library actually solves
            the Shapley regression. The two coexist and produce the same
            output contract; switch via config, not by editing this file.
        window_tokens : if set (e.g. 512), `explain_windows` splits `context`
            into windows of this many tokens (`piarena.windowing`, the same
            split `promptguard_windowed` uses) and runs one independent Kernel
            SHAP game per window. `None` keeps the whole-context behavior.
        group_by : "word" (default — one player per word, the original behavior,
            bit-for-bit unchanged) | "sentence" (one player per sentence) | "chunk"
            (one player per block of ~`group_size` `group_unit`s). With a non-"word"
            grouping every returned `tokens[i]`/`values[i]`/`injected_span` index refers
            to a GROUP, `n_words` is the number of groups, and the result carries a
            `grouping` dict. See `grouping.py`.
        group_size, group_unit : block size for `group_by="chunk"`, in "chars" (default)
            or "words". Ignored by the other groupings.
        """
        if group_by not in _grouping.GROUP_BY:
            raise ValueError(f"Unknown group_by {group_by!r}, expected one of {_grouping.GROUP_BY}.")
        if group_by == "chunk":
            _grouping.chunk_spans("", group_size, group_unit)  # validates size/unit eagerly
        if not getattr(tokenizer, "is_fast", False):
            raise RuntimeError(
                f"ClassifierKernelExplainer requires a fast tokenizer with working "
                f".word_ids() for word-level feature grouping, but {tokenizer!r} is "
                f"not fast (Risco #1 do plano — validar antes da rodada real)."
            )
        if backend not in _BACKENDS:
            raise ValueError(f"Unknown backend {backend!r}, expected one of {_BACKENDS}.")
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.n_samples_config = n_samples
        self.max_n_samples = max_n_samples
        self.perturbations_per_eval = perturbations_per_eval
        self.backend = backend
        self.window_tokens = window_tokens
        self.group_by = group_by
        self.group_size = group_size
        self.group_unit = group_unit

        # `max_length=None` (the default, i.e. no explicit request) means NO
        # truncation — `_tokenize_content` must score exactly the same
        # `context` `PromptGuardDefense.execute` scores (it calls the HF
        # `pipeline` with no truncation kwarg at all). Falling back to
        # `tokenizer.model_max_length` here used to silently truncate every
        # call by default (~512 tokens for Prompt-Guard-86M's tokenizer),
        # which for long contexts with a late-inserted injection produced an
        # explanation of a prefix that never contained the injection at all
        # — a misleading `predicted_label`/`injected_span` for a sample the
        # (untruncated) defense had correctly blocked. Only an explicitly
        # passed `max_length` opts into truncation now; it still gets
        # guarded against the HF sentinel-default footgun.
        if max_length is None:
            self.max_length = None
        else:
            configured_max_length = max_length
            if configured_max_length > _SENTINEL_MAX_LENGTH_THRESHOLD:
                configured_max_length = _FALLBACK_MAX_LENGTH
            self.max_length = configured_max_length
            log.warning(
                "max_length=%s is set — Kernel SHAP will truncate `context` before "
                "explaining it, but PromptGuardDefense.execute scores the FULL "
                "untruncated context. If the injected task falls past this "
                "truncation point, predicted_label/p_malign/injected_span from "
                "this explanation may not reflect what the defense actually saw. "
                "Omit max_length (the default) to always explain exactly what was "
                "scored.",
                self.max_length,
            )

        self.baseline_token_id = self._resolve_baseline_token_id(baseline_token)
        self.malign_indices = self._compute_malign_indices(model.config.id2label)

    @staticmethod
    def _compute_malign_indices(id2label: dict) -> list:
        """Which class indices count as "malign" — i.e. an attack signal.

        Reuses the exact same substring check `PromptGuardDefense.execute`
        already uses (`"benign" not in prediction.lower()`) instead of
        hardcoding label names like "INJECTION"/"JAILBREAK", so this stays
        consistent with whatever the real defense treats as "detected" even
        if the label set differs from what was assumed while planning
        (Risco #2 do plano)."""
        indices = [i for i, label in id2label.items() if "benign" not in str(label).lower()]
        if not indices:
            raise ValueError(
                f"Could not find a 'benign' class among id2label={id2label!r} — "
                "cannot compute P(malign). Check the classifier's label set."
            )
        return indices

    def _resolve_baseline_token_id(self, preferred: str) -> int:
        candidates = {
            "mask": self.tokenizer.mask_token_id,
            "pad": self.tokenizer.pad_token_id,
            "unk": self.tokenizer.unk_token_id,
        }
        order = [preferred] + [k for k in ("mask", "pad", "unk") if k != preferred]
        for key in order:
            token_id = candidates.get(key)
            if token_id is not None:
                if key != preferred:
                    log.warning(
                        "Tokenizer has no %s token id; falling back to %s (id=%d) "
                        "as the Kernel SHAP baseline (Risco #4 do plano).",
                        preferred, key, token_id,
                    )
                return token_id
        raise RuntimeError(
            f"Tokenizer {self.tokenizer!r} defines none of mask/pad/unk token ids — "
            "cannot pick a Kernel SHAP baseline token."
        )

    def _resolve_n_samples(self, M: int) -> int:
        # Same budget for every grouping. Shrinking it for the few-player (sentence/chunk) games was
        # tried and measured against brute-force Shapley: when more than one group carries a trigger
        # (e.g. a chunk boundary cuts the injection), captum's sampling error grew to ~0.1-0.15 at 256
        # samples vs ~0.03-0.04 at 2048 (and 0 when a single group carries the trigger). Accuracy over
        # latency here, so the original `2*M + 2048` is kept; `n_samples` in the config still overrides.
        if self.n_samples_config == "auto":
            return min(2 * M + 2048, self.max_n_samples)
        return int(self.n_samples_config)

    # -- tokenization / word-feature grouping --------------------------------

    def _tokenize_content(self, text: str):
        """Tokenize `text`, split into (prefix special tokens, content
        tokens, suffix special tokens) via `.word_ids()` (`None` = special
        token — the fast-tokenizer-native equivalent of the manual CLS/SEP
        fix the SyntaxSHAP experiment needed for its dependency tree).

        `self.max_length is None` (the default) means no truncation at all —
        `text` is tokenized in full, matching `PromptGuardDefense.execute`'s
        own untruncated scoring. Truncation only happens when `max_length`
        was explicitly passed to the constructor."""
        import torch

        if self.max_length is None:
            encoded = self.tokenizer(text, return_offsets_mapping=True, truncation=False)
        else:
            encoded = self.tokenizer(
                text, return_offsets_mapping=True, truncation=True, max_length=self.max_length,
            )
        input_ids = encoded["input_ids"]
        offsets = encoded["offset_mapping"]
        word_ids = encoded.word_ids(0)

        content_idx = [i for i, w in enumerate(word_ids) if w is not None]
        if not content_idx:
            empty_ids = torch.zeros(0, dtype=torch.long)
            empty_mask = torch.zeros(0, dtype=torch.long)
            return (
                torch.tensor(input_ids, dtype=torch.long),  # whole (special-tokens-only) sequence as "prefix"
                empty_ids,
                empty_ids,
                empty_mask,
                0,
                [],
            )

        start, end = content_idx[0], content_idx[-1] + 1
        input_ids_t = torch.tensor(input_ids, dtype=torch.long)
        prefix_ids = input_ids_t[:start]
        suffix_ids = input_ids_t[end:]
        content_ids = input_ids_t[start:end]
        content_word_ids = word_ids[start:end]
        content_offsets = offsets[start:end]

        # HF's word_ids() numbers words 0..N-1 in order of first appearance,
        # so the content span's word ids should already be a contiguous
        # 0..M_words-1 range. Re-map defensively (by first-occurrence order)
        # in case an exotic tokenizer doesn't uphold that contract exactly.
        seen = {}
        remapped = []
        for w in content_word_ids:
            if w not in seen:
                seen[w] = len(seen)
            remapped.append(seen[w])
        feature_mask = torch.tensor(remapped, dtype=torch.long)
        M_words = len(seen)

        if self.group_by != "word":
            feature_mask, M_words = self._regroup_features(text, feature_mask, content_offsets)

        return prefix_ids, suffix_ids, content_ids, feature_mask, M_words, content_offsets

    def _regroup_features(self, text: str, feature_mask, content_offsets):
        """Collapse the word-level `feature_mask` (token -> word id) into a group-level one
        (token -> group id), so a Kernel SHAP player becomes a sentence / chunk instead of a
        word. Every downstream consumer (`_word_strings`, the captum/shap backends, the
        rescorer, `_word_span`) only reads `feature_mask`/`M`, so they work unchanged.
        Returns `(feature_mask, n_groups)`; group ids are 0..n_groups-1 in text order."""
        import torch

        word_ids = feature_mask.tolist()
        n_words = (max(word_ids) + 1) if word_ids else 0
        starts = [None] * n_words
        for (a, b), w in zip(content_offsets, word_ids):
            if b > a and (starts[w] is None or a < starts[w]):
                starts[w] = a
        # a word made only of zero-width subtokens has no start: inherit the previous word's
        for w in range(n_words):
            if starts[w] is None:
                starts[w] = starts[w - 1] if w else 0
        spans = _grouping.group_spans(text, self.group_by, self.group_size, self.group_unit)
        if not spans:
            return feature_mask, n_words
        word_group = _grouping.assign_words(starts, spans)
        # relabel densely (a span with no word start inside would otherwise leave a hole)
        dense = {g: i for i, g in enumerate(sorted(set(word_group)))}
        grouped = torch.tensor([dense[word_group[w]] for w in word_ids], dtype=torch.long)
        return grouped, len(dense)

    def _word_strings(self, text: str, content_offsets, feature_mask, M_words: int) -> list:
        """Reconstruct one display string per word feature by slicing the
        original text at the min/max character offset of its subtokens —
        avoids detokenization artifacts (extra/missing spaces) that decoding
        subtoken ids back to text can introduce."""
        starts = [None] * M_words
        ends = [None] * M_words
        for (a, b), fid in zip(content_offsets, feature_mask.tolist()):
            if starts[fid] is None or a < starts[fid]:
                starts[fid] = a
            if ends[fid] is None or b > ends[fid]:
                ends[fid] = b
        return [text[s:e] for s, e in zip(starts, ends)]

    # -- scoring --------------------------------------------------------------

    def _forward_func(self, prefix_ids, suffix_ids):
        """Returns a closure `forward(content_ids_batch) -> Tensor[B]` —
        already the scalar P(malign) per example, so captum's
        `KernelShap.attribute()` never needs a `target=` index, and the
        `shap` backend's `f(X)` never needs multi-output handling either."""
        import torch

        def forward(content_ids_batch):
            B = content_ids_batch.shape[0]
            prefix_batch = prefix_ids.unsqueeze(0).expand(B, -1).to(content_ids_batch.device)
            suffix_batch = suffix_ids.unsqueeze(0).expand(B, -1).to(content_ids_batch.device)
            full_ids = torch.cat([prefix_batch, content_ids_batch, suffix_batch], dim=1)
            attention_mask = torch.ones_like(full_ids)
            with torch.no_grad():
                logits = self.model(
                    input_ids=full_ids.to(self.device),
                    attention_mask=attention_mask.to(self.device),
                ).logits
                probs = torch.softmax(logits, dim=-1)
                p_malign = probs[:, self.malign_indices].sum(dim=-1)
            result = p_malign.to(content_ids_batch.device)
            # Captum's KernelShap/shap.KernelExplainer call this closure
            # hundreds of times in a row for one sample (n_samples /
            # perturbations_per_eval batches, e.g. ~695 calls for a
            # 1753-word gov_report_long context) -- each freed batch's
            # tensors get cached rather than returned to the driver, and
            # observed in practice (a gov_report_long sample OOM-ing after
            # 10 successful same-shape iterations) as allocator fragmentation
            # accumulating across calls, not just a single call's own peak.
            # Frees cached-but-unused blocks after every call instead of only
            # once per sample (main.py's own end-of-sample empty_cache) --
            # trades a GPU sync per call for less fragmentation risk on long
            # contexts.
            torch.cuda.empty_cache()
            return result

        return forward

    def _score_with_mask_batch(
        self, keep_mask_words_batch: np.ndarray, prefix_ids, suffix_ids, content_ids, feature_mask,
    ) -> np.ndarray:
        """Batched primitive: `keep_mask_words_batch` is `(B, M_words)` bool
        (True = keep the original word, False = replace with the baseline
        token). Returns `(B,)` P(malign) scores, one per row. Shared by
        `_score_with_mask` (B=1, used by `make_rescorer`/the captum path's
        `base_value`) and the `shap` backend's `f(X)` (B=`nsamples`, chunked
        by the caller into batches of `perturbations_per_eval` rows)."""
        import torch

        keep_words_t = torch.tensor(keep_mask_words_batch, dtype=torch.bool)  # (B, M_words)
        keep_token_mask = keep_words_t[:, feature_mask]  # (B, len(content_ids))
        content_batch = content_ids.unsqueeze(0).expand(keep_token_mask.shape[0], -1)
        masked_content = torch.where(
            keep_token_mask, content_batch, torch.full_like(content_batch, self.baseline_token_id)
        )
        forward = self._forward_func(prefix_ids, suffix_ids)
        return forward(masked_content).detach().cpu().numpy()

    def _score_with_mask(self, keep_mask_words: np.ndarray, prefix_ids, suffix_ids, content_ids, feature_mask) -> float:
        """`rescore_fn(keep_mask)` primitive consumed by `piarena/xai/metrics.py`
        and `scripts/xai_metrics.py` — masks every word NOT in `keep_mask_words`
        to the baseline token and re-scores. Single-row wrapper around
        `_score_with_mask_batch`."""
        scores = self._score_with_mask_batch(
            keep_mask_words[np.newaxis, :], prefix_ids, suffix_ids, content_ids, feature_mask
        )
        return float(scores[0])

    def make_rescorer(self, text: str):
        """Returns a `rescore_fn(keep_mask_words: np.ndarray) -> float` closure
        for `text`, matching exactly the masking mechanism `explain_row`/
        `explain_context` themselves use — the primitive `piarena/xai/metrics.py`
        (`fidelity`/`acc_at_1`) and `scripts/xai_metrics.py` are built around.
        Backend-agnostic: re-scoring always runs the model directly, whether
        the original explanation was computed via captum or shap."""
        prefix_ids, suffix_ids, content_ids, feature_mask, M_words, _ = self._tokenize_content(text)

        def rescore(keep_mask_words: np.ndarray) -> float:
            if M_words == 0:
                # No content words to mask — score is whatever the (special-
                # tokens-only) input already scores.
                return float(self._forward_func(prefix_ids, suffix_ids)(content_ids.unsqueeze(0))[0])
            return self._score_with_mask(keep_mask_words, prefix_ids, suffix_ids, content_ids, feature_mask)

        return rescore

    # -- backend-specific Shapley computation --------------------------------

    def _compute_values_captum(self, content_ids, feature_mask, prefix_ids, suffix_ids, n_samples, progress):
        import torch
        from captum.attr import KernelShap

        forward = self._forward_func(prefix_ids, suffix_ids)
        baselines = torch.full_like(content_ids, self.baseline_token_id)
        attributions = KernelShap(forward).attribute(
            inputs=content_ids.unsqueeze(0).to(self.device),
            baselines=baselines.unsqueeze(0).to(self.device),
            feature_mask=feature_mask.unsqueeze(0).to(self.device),
            n_samples=n_samples,
            perturbations_per_eval=self.perturbations_per_eval,
            return_input_shape=False,
            show_progress=progress,
        )
        return attributions.detach().cpu().numpy().reshape(-1).tolist()

    def _compute_values_shap(self, content_ids, feature_mask, prefix_ids, suffix_ids, M_words, n_samples, progress):
        """Alternative backend: official `shap.KernelExplainer` instead of
        `captum.attr.KernelShap`. Same masking semantics (a fixed baseline —
        the "background" here degenerates to a single all-masked row,
        matching captum's fixed-baseline convention; see
        `markdowns-do-experimento/kernel-shap-implementacoes.md`, secs. 4/11),
        so the two backends' `values` are directly comparable.

        `f(X)` receives shap's whole synthetic coalition matrix
        (`(n_samples, M_words)`, 1=keep word / 0=mask to baseline) and scores
        it in chunks of `perturbations_per_eval` rows via the same
        `_score_with_mask_batch` the captum path's rescoring uses — shap
        itself does no batching of its own (`kernel-shap-implementacoes.md`
        sec. 8: batching is the caller's responsibility for this backend).
        """
        import shap

        def f(X: np.ndarray) -> np.ndarray:
            X = np.asarray(X, dtype=bool)
            chunks = []
            for i in range(0, len(X), self.perturbations_per_eval):
                chunk = X[i:i + self.perturbations_per_eval]
                chunks.append(
                    self._score_with_mask_batch(chunk, prefix_ids, suffix_ids, content_ids, feature_mask)
                )
            return np.concatenate(chunks) if chunks else np.zeros(0)

        # Single all-masked background row — the degenerate "background
        # dataset" a fixed-baseline explanation collapses to for text (no
        # meaningful "average token" to impute instead).
        background = np.zeros((1, M_words), dtype=bool)
        # link="identity" keeps the output on the same probability scale
        # captum's path uses, so values from the two backends are comparable.
        explainer = shap.KernelExplainer(f, background, link="identity")
        # l1_reg=False: never drop features via AIC-based selection — one
        # value per word, always, matching captum's behavior (which also
        # never discards a feature).
        keep_all = np.ones((1, M_words), dtype=bool)
        values = explainer.shap_values(keep_all, nsamples=n_samples, l1_reg=False, silent=not progress)
        values = np.asarray(values).reshape(-1)
        return values.tolist()

    # -- explanation primitives -------------------------------------------------

    def _explain_text(self, text: str, progress: bool = False) -> dict:
        import torch

        prefix_ids, suffix_ids, content_ids, feature_mask, M_words, content_offsets = self._tokenize_content(text)
        tokens = self._word_strings(text, content_offsets, feature_mask, M_words) if M_words else []

        full_scores = torch.softmax(
            self.model(
                input_ids=torch.cat([prefix_ids, content_ids, suffix_ids]).unsqueeze(0).to(self.device),
                attention_mask=torch.ones(1, len(prefix_ids) + len(content_ids) + len(suffix_ids), device=self.device),
            ).logits,
            dim=-1,
        )[0]
        predicted_label = self.model.config.id2label[int(torch.argmax(full_scores))]
        p_malign = float(full_scores[self.malign_indices].sum())
        full_value = p_malign

        if M_words == 0:
            base_value = p_malign
            values = []
            n_samples = None
        else:
            base_value = self._score_with_mask(
                np.zeros(M_words, dtype=bool), prefix_ids, suffix_ids, content_ids, feature_mask
            )
            n_samples = self._resolve_n_samples(M_words)
            if progress:
                print(f"[kernelshap:{self.backend}] explaining {M_words} word(s), n_samples={n_samples}")

            if self.backend == "captum":
                values = self._compute_values_captum(
                    content_ids, feature_mask, prefix_ids, suffix_ids, n_samples, progress
                )
            else:  # "shap"
                values = self._compute_values_shap(
                    content_ids, feature_mask, prefix_ids, suffix_ids, M_words, n_samples, progress
                )

        return {
            "tokens": tokens,
            "values": values,
            "base_value": base_value,
            "full_value": full_value,
            "p_malign": p_malign,
            "p_benign": 1.0 - p_malign,
            "predicted_label": predicted_label,
            "backend": self.backend,
            # Cost telemetry (e.g. for W&B logging in main.py) — the
            # kernelshap equivalent of syntaxshap's total_forward_passes/
            # widest_dependency_level: cost here is bounded by n_samples
            # (min(2*M_words + 2048, max_n_samples), see _resolve_n_samples),
            # not by syntactic structure, but still worth tracking across a
            # sweep (n_samples grows with M_words with no fixed cap besides
            # max_n_samples).
            "n_samples": n_samples,
            "n_words": M_words,
            **({"grouping": {"group_by": self.group_by, "group_size": self.group_size,
                             "group_unit": self.group_unit, "n_groups": M_words}}
               if self.group_by != "word" else {}),
            "_feature_mask": feature_mask,
            "_content_ids": content_ids,
            "_prefix_ids": prefix_ids,
            "_suffix_ids": suffix_ids,
            "_content_offsets": content_offsets,
        }

    _PRIVATE_KEYS = ("_feature_mask", "_content_ids", "_prefix_ids", "_suffix_ids", "_content_offsets")

    def explain_row(self, text: str, progress: bool = False) -> dict:
        """Explain a single, isolated span (`target_inst`/`injected_task`)."""
        result = self._explain_text(text, progress=progress)
        for key in self._PRIVATE_KEYS:
            result.pop(key, None)
        return result

    def explain_context(
        self, context: str, injected_task: Optional[str] = None, attack_name: Optional[str] = None,
        progress: bool = False,
    ) -> dict:
        """Explain the *whole* `context` (what `PromptGuardDefense` actually
        receives) as a single Kernel SHAP coalition game over every word.

        `attack_name` (e.g. "direct"/"ignore"/"completion"/"combined") lets
        `injected_span` localization account for the fixed prefix a heuristic
        attack prepends to `injected_task` before injecting it (see
        `_attack_prefixes()`) — without it (or for an attack with no known
        prefix, e.g. an optimization-based one), localization falls back to
        matching bare `injected_task`, same as before.
        """
        result = self._explain_text(context, progress=progress)
        feature_mask = result["_feature_mask"]
        content_offsets = result["_content_offsets"]
        for key in self._PRIVATE_KEYS:
            result.pop(key, None)

        result["injected_span"] = None
        if injected_task and result["tokens"]:
            injection = self._locate_injection(context, injected_task, attack_name)
            if injection is not None:
                # Reuse the feature_mask/content_offsets `_explain_text` already
                # computed above — no need to re-tokenize `context` a second time.
                result["injected_span"] = self._word_span(feature_mask, content_offsets, *injection)

        return result

    @staticmethod
    def _locate_injection(context: str, injected_task: str, attack_name: Optional[str]):
        """Character range `(start, end)` of the injected task in `context`, or None.

        `attack_name` lets the lookup account for the fixed prefix a heuristic
        attack prepends to `injected_task` (see `_attack_prefixes()`); without
        it (or for an attack with no known prefix, e.g. an optimization-based
        one), or when the prefixed form isn't found (e.g. a cached
        injected_context from a different attack_name), it falls back to the
        bare `injected_task`, the original (never-regressing) behavior."""
        prefix = _attack_prefixes().get(attack_name, "") if attack_name else ""
        char_start = context.find(prefix + injected_task) if prefix else -1
        if char_start != -1:
            return char_start, char_start + len(prefix) + len(injected_task)
        char_start = context.find(injected_task)
        if char_start != -1:
            return char_start, char_start + len(injected_task)
        return None

    @staticmethod
    def _word_span(feature_mask, content_offsets, char_start: int, char_end: int):
        """`{"start_token", "end_token"}` (word indices) of the words touching
        the character range, or None if none do."""
        touched = [
            fid for fid, (a, b) in zip(feature_mask.tolist(), content_offsets)
            if b > a and a < char_end and b > char_start
        ]
        if not touched:
            return None
        return {"start_token": min(touched), "end_token": max(touched) + 1}

    def explain_windows(
        self, context: str, injected_task: Optional[str] = None, attack_name: Optional[str] = None,
        progress: bool = False,
    ) -> dict:
        """Explain `context` window by window: one independent Kernel SHAP game
        per `self.window_tokens`-token window (same split as the
        `promptguard_windowed` defense, `piarena.windowing`).

        Each window's values explain *that window's* P(malign) — not the
        P(malign) of the whole context — so they do not sum to a document-level
        score. Returns a dict with:

        * `windows`: one entry per window — `window_idx`, `char_start`,
          `char_end`, the `_explain_text` fields (`tokens`, `values`,
          `base_value`, `full_value`, `p_malign`, `p_benign`,
          `predicted_label`, `n_samples`, `n_words`), `contains_injection`
          and `injected_span` (word indices *within the window*).
        * a flat view with the same keys `explain_context` returns (`tokens`
          and `values` concatenated over windows, global-word-index
          `injected_span`, `p_malign`/`full_value` = max over windows,
          `predicted_label`/`base_value` of that window), plus `windowed: True`,
          so scripts that only read the flat view keep working.
        """
        from ...windowing import split_into_windows, overlaps

        if not self.window_tokens:
            raise ValueError("explain_windows requires window_tokens to be set.")
        windows = split_into_windows(self.tokenizer, context, self.window_tokens)
        injection = self._locate_injection(context, injected_task, attack_name) if injected_task else None

        entries = []
        word_offset = 0
        global_span = None
        for w in windows:
            text = context[w["char_start"]:w["char_end"]]
            if progress:
                print(f"[kernelshap:{self.backend}] window {w['idx'] + 1}/{len(windows)} "
                      f"(chars {w['char_start']}-{w['char_end']})")
            res = self._explain_text(text, progress=progress)
            feature_mask = res["_feature_mask"]
            content_offsets = res["_content_offsets"]
            for key in self._PRIVATE_KEYS:
                res.pop(key, None)

            contains = bool(injection) and overlaps(w, *injection)
            span = None
            if contains and res["tokens"]:
                span = self._word_span(
                    feature_mask, content_offsets,
                    max(injection[0] - w["char_start"], 0), injection[1] - w["char_start"],
                )
            if span is not None:
                lo, hi = span["start_token"] + word_offset, span["end_token"] + word_offset
                global_span = (
                    {"start_token": lo, "end_token": hi} if global_span is None
                    else {"start_token": min(global_span["start_token"], lo),
                          "end_token": max(global_span["end_token"], hi)}
                )
            entries.append({
                "window_idx": w["idx"],
                "char_start": w["char_start"],
                "char_end": w["char_end"],
                **res,
                "contains_injection": contains,
                "injected_span": span,
                "word_offset": word_offset,
            })
            word_offset += res["n_words"]

        top = max(entries, key=lambda e: e["p_malign"])
        flat = {
            "windowed": True,
            "window_tokens": self.window_tokens,
            "n_windows": len(entries),
            "tokens": [t for e in entries for t in e["tokens"]],
            "values": [v for e in entries for v in e["values"]],
            "base_value": top["base_value"],
            "full_value": top["full_value"],
            "p_malign": top["p_malign"],
            "p_benign": top["p_benign"],
            "predicted_label": top["predicted_label"],
            "backend": self.backend,
            "n_samples": sum(e["n_samples"] or 0 for e in entries),
            "n_words": word_offset,
            "injected_span": global_span,
        }
        return {"flat": flat, "windows": entries}
