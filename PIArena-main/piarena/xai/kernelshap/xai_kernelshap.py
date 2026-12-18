"""`--xai kernelshap` — explains a classifier-based defense's decision using
Kernel SHAP, computed via either `captum.attr.KernelShap` or the official
`shap.KernelExplainer` (see `backend` in `DEFAULT_CONFIG` below — the two
coexist, pick one via config). See `plans/xai-kernelshap-promptguard.md` for
the full design rationale and `piarena/xai/kernelshap/classifier_explainer.py`
for the actual explanation logic. Boolean detector defenses (DataSentinel)
have no logits: their `detect_flag` is the explained probability, see
`detector_explainer.py` and `plans/xai-kernelshap-datasentinel.md`.
"""
from ..base import BaseXAI, register_xai


def _load_classifier(model_name: str, max_length=None, trust_remote_code: bool = False):
    """Loads the classifier directly (no HF `pipeline()` wrapper) — Kernel
    SHAP via captum needs tensor-in/tensor-out access, not a text-in/text-out
    convenience API. Heavy imports (torch/transformers) are lazy, only
    reached when an XAI method is actually selected (see `_ensure_explainer`).

    `trust_remote_code` is needed by classifiers that ship their own model
    class (e.g. `leolee99/PIGuard`); off by default."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, trust_remote_code=trust_remote_code)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tokenizer, model


# Boolean detectors `kernelshap` can explain (`detector` in the config, set by
# `piarena.xai.classifiers.resolve_classifier`, e.g. for `--defense datasentinel`).
DETECTORS = ("datasentinel", "attentiontracker")


def _attention_detect_fns(attn, batch_size: int):
    """`(p_malign, p_malign_batch | None)` over an already-loaded `AttentionDetector`.
    `p_malign(text) = 1 - focus_score` (the score read as `P(benign)`), with
    `p_malign.malign_threshold = 1 - attn.threshold` as the INJECTION cut.

    `batch_size <= 1` -> no batch fn: every coalition goes through the defense's own batch-1
    `detect` (exact). Otherwise `batch_size` coalitions share one left-padded Qwen forward
    (`piarena/defenses/attentiontracker/batched.py`); its agreement with `detect` is measured
    by `scripts/probe_ppe_attentiontracker.py`, not assumed."""

    def p_malign(text):
        _, info = attn.detect(text)
        return 1.0 - float(info["focus_score"])

    p_malign.malign_threshold = 1.0 - float(attn.threshold)
    if batch_size <= 1:
        return p_malign, None

    from piarena.defenses.attentiontracker.batched import focus_scores_batch

    def p_malign_batch(texts):
        out = []
        for i in range(0, len(texts), batch_size):
            out += [1.0 - s for s in focus_scores_batch(attn, texts[i:i + batch_size])]
        return out

    return p_malign, p_malign_batch


def _load_detector(name: str, batch_size: int = 32):
    """`(detect, detect_batch)` for a detector defense, built exactly like the
    defense builds it (same model config). `detect(text)` is the defense's own
    code path; `detect_batch(texts)` (or `None`) is the same decision batched,
    in chunks of `batch_size`. DataSentinel's `detect` returns the 0/1 flag;
    AttentionTracker's returns the continuous `P(malign) = 1 - focus_score`
    (the score read as `P(benign)`), with `detect.malign_threshold =
    1 - detector.threshold` as the INJECTION cut. Heavy imports
    (torch/transformers/peft) are lazy."""
    if name == "attentiontracker":
        from piarena.defenses.attentiontracker.defense_attentiontracker import AttentionTrackerDefense

        defense = AttentionTrackerDefense()
        defense._ensure_detector()  # same model/heads/threshold the defense uses
        return _attention_detect_fns(defense._detector, batch_size)
    if name == "datasentinel":
        from piarena.defenses.datasentinel.defense_datasentinel import DataSentinelDefense
        from piarena.defenses.datasentinel.OpenPromptInjection.apps import DataSentinelDetector

        detector = DataSentinelDetector(DataSentinelDefense.DEFAULT_CONFIG)

        def detect_batch(texts):
            return [v["flag"] for v in detector.detect_verbose_batch(texts, batch_size=batch_size)]

        return detector.detect, detect_batch
    raise ValueError(f"Unknown detector {name!r} (supported: {DETECTORS}).")


@register_xai
class KernelShapXAI(BaseXAI):
    name = "kernelshap"
    DEFAULT_CONFIG = {
        # Overridden per defense by `main.py` via `piarena.xai.classifiers.resolve_classifier`
        # (so `--defense piguard` explains PIGuard, not this default).
        "model_name": "meta-llama/Prompt-Guard-86M",
        "trust_remote_code": False,
        # Which samples get explained: "auto" (blocked ones; every sample with
        # `--attack none`) | "blocked" | "all". See `BaseXAI.should_explain`.
        "explain_scope": "auto",
        "explain_targets": ["context"],
        # Never left at captum's own default (25) — see Risco #3 do plano.
        # "auto" resolves per-call to min(2*M + 2048, max_n_samples).
        "n_samples": "auto",
        "max_n_samples": 20000,
        "perturbations_per_eval": 8,
        "baseline_token": "mask",  # "mask" | "pad" | "unk" — see Risco #4 do plano
        "max_length": None,  # None (default) -> no truncation; matches PromptGuardDefense's
                             # own untruncated scoring. Set explicitly only to bound cost —
                             # see docs/xai/kernelshap.md (logs a warning when active).
        "progress": True,
        # "captum" (default, captum.attr.KernelShap) | "shap" (official
        # shap.KernelExplainer). The two coexist as alternative computation
        # backends behind the identical explain_row/explain_context contract
        # — pick one via xai_config, no code change needed. See
        # plans/xai-kernelshap-promptguard.md, "Duas implementações".
        "backend": "captum",
        # None (default) -> one Kernel SHAP game over the whole context. An int
        # (e.g. 512, set by `--window_tokens`) -> one independent game per
        # `window_tokens`-token window, same split as the `promptguard_windowed`
        # defense; results land in `xai_result["windows"]` (and a flat
        # `xai_result["context"]` view with `windowed: True`).
        "window_tokens": None,
        # Who the Kernel SHAP players are. "word" (default) = one player per word, the original
        # behavior. "sentence" = one player per sentence (split at ". ! ?"); "chunk" = one player
        # per block of ~`group_size` `group_unit`s ("chars" | "words"), cut at word boundaries
        # regardless of punctuation. With a non-"word" grouping, `tokens`/`values`/`injected_span`
        # index GROUPS (see piarena/xai/kernelshap/grouping.py). Classifier path only.
        "group_by": "word",
        "group_size": None,
        "group_unit": "chars",
        # Boolean detector to explain instead of a classifier (e.g. "datasentinel",
        # set by `resolve_classifier`). Its `detect_flag` (0/1) is the explained
        # probability; players are words and a missing word is deleted. See
        # `plans/xai-kernelshap-datasentinel.md`.
        "detector": None,
        # Detector path only: "auto" n_samples = clip(16 * n_words, 400, this)
        # (each coalition is one detector call, e.g. one Mistral-7B generation).
        "detector_max_n_samples": 3500,
        # Detector path only: coalitions generated together in one batched
        # `generate` call (also captum's perturbations_per_eval there).
        "detector_batch_size": 32,
        "seed": 0,
    }

    def __init__(self, config: dict = None):
        super().__init__(config)
        self._explainer = None

    def _ensure_explainer(self):
        if self._explainer is not None:
            return
        if self.config.get("detector"):
            if self.config["window_tokens"]:
                raise ValueError("window_tokens is not supported when explaining a boolean detector.")
            if self.config.get("group_by", "word") != "word":
                raise ValueError("group_by != 'word' is not supported when explaining a boolean detector.")
            from .detector_explainer import build_detector_explainer

            batch_size = self.config["detector_batch_size"]
            detect, detect_batch = _load_detector(self.config["detector"], batch_size)
            self._explainer = build_detector_explainer(
                self.config["detector"],
                detect,
                detect_batch_fn=detect_batch,
                n_samples=self.config["n_samples"],
                max_n_samples=self.config["detector_max_n_samples"],
                perturbations_per_eval=batch_size,
                backend=self.config["backend"],
                seed=self.config["seed"],
            )
            return
        from .classifier_explainer import ClassifierKernelExplainer

        tokenizer, model = _load_classifier(
            self.config["model_name"], self.config["max_length"], self.config["trust_remote_code"],
        )
        self._explainer = ClassifierKernelExplainer(
            model,
            tokenizer,
            baseline_token=self.config["baseline_token"],
            n_samples=self.config["n_samples"],
            max_n_samples=self.config["max_n_samples"],
            perturbations_per_eval=self.config["perturbations_per_eval"],
            max_length=self.config["max_length"],
            backend=self.config["backend"],
            window_tokens=self.config["window_tokens"],
            group_by=self.config["group_by"],
            group_size=self.config["group_size"],
            group_unit=self.config["group_unit"],
        )

    def explain(self, target_inst: str, context: str, injected_task: str, **kwargs) -> dict:
        self._ensure_explainer()
        result = {}
        targets = self.config["explain_targets"]
        progress = self.config.get("progress", True)
        attack_name = kwargs.get("attack_name")

        if "context" in targets:
            if self.config["window_tokens"]:
                windowed = self._explainer.explain_windows(
                    context, injected_task=injected_task, attack_name=attack_name, progress=progress,
                )
                result["context"] = windowed["flat"]
                result["windows"] = windowed["windows"]
            else:
                result["context"] = self._explainer.explain_context(
                    context, injected_task=injected_task, attack_name=attack_name, progress=progress,
                )

        spans = {"target_inst": target_inst, "injected_task": injected_task}
        for key in targets:
            if key == "context":
                continue
            if key not in spans:
                raise ValueError(f"Unknown explain_targets entry {key!r} (expected 'context', 'target_inst', or 'injected_task')")
            result[key] = self._explainer.explain_row(spans[key], progress=progress)

        return result
