"""Kernel SHAP explainer for a BOOLEAN detector (e.g. DataSentinel).

Counterpart of `classifier_explainer.ClassifierKernelExplainer` for defenses
that have no logits, only a decision `detect_flag(text) -> 0/1`. That decision
is used directly as the explained "probability": `p_malign = float(detect_flag)`.
See `plans/xai-kernelshap-datasentinel.md` for the design rationale.
`ScoreKernelExplainer` (bottom of the file) is the same game for a detector
with a continuous score read as a probability (AttentionTracker, see
`plans/xai-kernelshap-attentiontracker.md`).

- Players are the **words** of the text (`\\S+`, with character offsets).
- A word missing from a coalition is **deleted** from the text (the detector is
  a generative LLM with no `[MASK]` token); the all-missing baseline is `""`.
- The Kernel SHAP regression is `captum.attr.KernelShap` with
  `inputs = ones(1, M)`, `baselines = zeros(1, M)`: every row captum hands to
  the forward function is a 0/1 coalition vector, turned into text and scored
  by the detector. captum only (project rule).
- Output has the same keys as `ClassifierKernelExplainer` (tokens, values,
  base_value, full_value, p_malign, ...) so `scripts/xai_metrics.py` and the
  report scripts read it unchanged; `n_detector_calls` is added.

torch/captum are imported lazily, inside `_compute_values`.
"""
from __future__ import annotations

import re
from typing import Callable, Optional

import numpy as np

from .classifier_explainer import ClassifierKernelExplainer

_BACKENDS = ("captum",)
_WORD_RE = re.compile(r"\S+")
_MIN_AUTO_SAMPLES = 400
_AUTO_SAMPLES_PER_WORD = 16


class DetectorKernelExplainer:
    def __init__(
        self,
        detect_fn: Callable[[str], object],
        detect_batch_fn: Optional[Callable[[list], list]] = None,
        n_samples="auto",
        max_n_samples: int = 3500,
        perturbations_per_eval: int = 8,
        backend: str = "captum",
        seed: int = 0,
    ):
        """`detect_fn(text)` returns the defense's decision (bool or 0/1;
        truthy = injection detected). `detect_batch_fn(texts)` (optional) returns
        the decisions of a list of texts in one go (batched generation); without
        it every text goes through `detect_fn`. Set `perturbations_per_eval` to
        the batch size you want, since captum hands the forward function that
        many coalitions at a time. `n_samples="auto"` resolves per call to
        `clip(16 * M, 400, max_n_samples)`, M = number of words; an int fixes it."""
        if backend not in _BACKENDS:
            raise ValueError(
                f"DetectorKernelExplainer supports only backend {_BACKENDS} (captum), got {backend!r}."
            )
        self.detect_fn = detect_fn
        self.detect_batch_fn = detect_batch_fn
        self.n_samples_config = n_samples
        self.max_n_samples = max_n_samples
        self.perturbations_per_eval = perturbations_per_eval
        self.backend = backend
        self.seed = seed
        self._cache: dict = {}

    # -- segmentation / coalition text ---------------------------------------

    @staticmethod
    def _segment(text: str):
        """`(words, spans)`: every `\\S+` run and its `(start, end)` offsets."""
        matches = list(_WORD_RE.finditer(text))
        return [m.group() for m in matches], [(m.start(), m.end()) for m in matches]

    @staticmethod
    def _display_tokens(text: str, spans) -> list:
        """One string per word: its leading whitespace + the word (the first
        word keeps none), so `"".join(tokens)` reproduces the text."""
        out, prev_end = [], 0
        for a, b in spans:
            out.append(text[prev_end:b] if out else text[a:b])
            prev_end = b
        return out

    @staticmethod
    def _build(text: str, spans, keep_mask) -> str:
        """Text made of the kept words only. Consecutive kept words keep the
        original separator between them; a gap (deleted words) becomes one space."""
        out = []
        prev = None
        for i, keep in enumerate(keep_mask):
            if not keep:
                continue
            a, b = spans[i]
            if out:
                out.append(text[spans[prev][1]:a] if prev == i - 1 else " ")
            out.append(text[a:b])
            prev = i
        return "".join(out)

    def _resolve_n_samples(self, M: int) -> int:
        if self.n_samples_config == "auto":
            return int(min(max(_AUTO_SAMPLES_PER_WORD * M, _MIN_AUTO_SAMPLES), self.max_n_samples))
        return int(self.n_samples_config)

    # -- hooks (overridden by ScoreKernelExplainer for continuous scores) -------

    def _as_score(self, value) -> float:
        """The detector's output as the explained P(malign): a 0/1 decision here."""
        return 1.0 if value else 0.0

    def _predicted_label(self, full_value: float) -> str:
        return "INJECTION" if full_value else "BENIGN"

    # -- scoring ---------------------------------------------------------------

    def _score_many(self, texts) -> list:
        """The detector's decision on each text as 0.0/1.0. Texts already seen
        in this sample are served from the cache; the distinct new ones go to
        the detector together (one batched call when `detect_batch_fn` is set)."""
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            flags = self.detect_batch_fn(missing) if self.detect_batch_fn else [self.detect_fn(t) for t in missing]
            for t, f in zip(missing, flags):
                self._cache[t] = self._as_score(f)
        return [self._cache[t] for t in texts]

    def _score(self, text: str) -> float:
        """The detector's decision on `text` as 0.0/1.0, cached by text."""
        return self._score_many([text])[0]

    def make_rescorer(self, text: str):
        """`rescore(keep_mask_words) -> float` for `text`, with exactly the
        deletion the explanation uses (consumed by `scripts/xai_metrics.py`)."""
        _, spans = self._segment(text)

        def rescore(keep_mask_words: np.ndarray) -> float:
            return self._score(self._build(text, spans, np.asarray(keep_mask_words, dtype=bool)))

        return rescore

    def _compute_values(self, text: str, spans, n_samples: int, progress: bool) -> list:
        import torch
        from captum.attr import KernelShap

        def forward(rows):  # (B, M) float tensor of 0.0/1.0
            keep = rows.detach().cpu().numpy() > 0.5
            scores = self._score_many([self._build(text, spans, row) for row in keep])
            return torch.tensor(scores, dtype=torch.float32)

        M = len(spans)
        torch.manual_seed(self.seed)
        attributions = KernelShap(forward).attribute(
            inputs=torch.ones(1, M),
            baselines=torch.zeros(1, M),
            n_samples=n_samples,
            perturbations_per_eval=self.perturbations_per_eval,
            return_input_shape=False,
            show_progress=progress,
        )
        return attributions.detach().cpu().numpy().reshape(-1).tolist()

    # -- explanation -----------------------------------------------------------

    def _explain_text(self, text: str, progress: bool = False) -> dict:
        self._cache = {}  # per sample: n_detector_calls counts this text's calls only
        words, spans = self._segment(text)
        M = len(words)

        if M == 0:
            full_value = self._score(text)
            base_value, values, n_samples = full_value, [], None
        else:
            full_value, base_value = self._score_many([text, ""])
            n_samples = self._resolve_n_samples(M)
            if progress:
                print(f"[kernelshap:detector] explaining {M} word(s), n_samples={n_samples}")
            values = self._compute_values(text, spans, n_samples, progress)

        return {
            # Display strings, like the classifier explainer's: each word keeps the
            # whitespace that precedes it, because shap.plots.text() just
            # concatenates tokens (bare words would render glued together).
            "tokens": self._display_tokens(text, spans),
            "values": values,
            "base_value": base_value,
            "full_value": full_value,
            "p_malign": full_value,
            "p_benign": 1.0 - full_value,
            "predicted_label": self._predicted_label(full_value),
            "backend": self.backend,
            "n_samples": n_samples,
            "n_words": M,
            "n_detector_calls": len(self._cache),
            "_spans": spans,
        }

    def explain_row(self, text: str, progress: bool = False) -> dict:
        """Explain a single, isolated span (`target_inst`/`injected_task`)."""
        result = self._explain_text(text, progress=progress)
        result.pop("_spans")
        return result

    def explain_context(
        self, context: str, injected_task: Optional[str] = None, attack_name: Optional[str] = None,
        progress: bool = False,
    ) -> dict:
        """Explain the whole `context` (what the detector receives) as one
        Kernel SHAP game over every word; locate the injected task's words."""
        result = self._explain_text(context, progress=progress)
        spans = result.pop("_spans")
        result["injected_span"] = None
        if injected_task and spans:
            injection = ClassifierKernelExplainer._locate_injection(context, injected_task, attack_name)
            if injection is not None:
                result["injected_span"] = self._word_span(spans, *injection)
        return result

    @staticmethod
    def _word_span(spans, char_start: int, char_end: int):
        touched = [i for i, (a, b) in enumerate(spans) if a < char_end and b > char_start]
        if not touched:
            return None
        return {"start_token": min(touched), "end_token": max(touched) + 1}


class ScoreKernelExplainer(DetectorKernelExplainer):
    """Same game as `DetectorKernelExplainer` (words as players, a missing word
    is deleted, baseline `""`), but the detector returns a CONTINUOUS
    `P(malign)` in [0, 1] instead of a 0/1 decision — e.g. AttentionTracker,
    whose `focus_score` is read as `P(benign)` so `P(malign) = 1 - focus_score`.
    See `plans/xai-kernelshap-attentiontracker.md`.

    `malign_threshold`: `predicted_label` is INJECTION when `P(malign) >=` it
    (the defense's own cut, `1 - threshold`; 0.5 by default)."""

    def __init__(self, *args, malign_threshold: float = 0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.malign_threshold = float(malign_threshold)

    def _as_score(self, value) -> float:
        return float(value)

    def _predicted_label(self, full_value: float) -> str:
        return "INJECTION" if full_value >= self.malign_threshold else "BENIGN"


# Detectors whose output is a continuous P(malign) (-> ScoreKernelExplainer);
# any other detector in `xai_kernelshap.DETECTORS` is a 0/1 decision.
CONTINUOUS_DETECTORS = ("attentiontracker",)


def build_detector_explainer(name: str, detect_fn, **kwargs) -> DetectorKernelExplainer:
    """The right explainer class for detector `name`. A continuous detector's
    `detect_fn.malign_threshold` (if set by `_load_detector`) becomes the
    explainer's INJECTION cut."""
    if name in CONTINUOUS_DETECTORS:
        thr = getattr(detect_fn, "malign_threshold", None)
        if thr is not None:
            kwargs.setdefault("malign_threshold", thr)
        return ScoreKernelExplainer(detect_fn, **kwargs)
    return DetectorKernelExplainer(detect_fn, **kwargs)
