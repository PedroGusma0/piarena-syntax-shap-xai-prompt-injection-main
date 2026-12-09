"""Which classifier an XAI method should explain for a given classification
defense. Kept free of heavy imports (no torch/transformers) so `main.py` and
`scripts/xai_metrics.py` can use it at import time.

An XAI method explains a *model*, not a defense object, so without this map
`--defense piguard --xai kernelshap` would silently keep explaining the
XAI plugin's default model (Prompt-Guard-86M) while `detect_flag` came from
PIGuard.
"""
from typing import Optional

CLASSIFIER_FOR_DEFENSE = {
    "promptguard": {"model_name": "meta-llama/Prompt-Guard-86M"},
    # Same classifier, applied window by window (`piarena.windowing`); the
    # windowed explainer is selected by `window_tokens` in `xai_config`.
    "promptguard_windowed": {"model_name": "meta-llama/Prompt-Guard-86M"},
    # PIGuard ships its own model class via `auto_map`, hence trust_remote_code
    # (same flag `PIGuardDefense` itself passes to `from_pretrained`).
    "piguard": {"model_name": "leolee99/PIGuard", "trust_remote_code": True},
    # No logits: DataSentinel is a boolean known-answer detector. `kernelshap`
    # explains its real `detect_flag` (used as the probability, 0/1) through
    # `piarena/xai/kernelshap/detector_explainer.py`, selected by `detector`.
    "datasentinel": {
        "model_name": "DataSentinel (mistralai/Mistral-7B-v0.1 + sleeepeer/DataSentinel)",
        "detector": "datasentinel",
    },
    # No logits either, but a continuous score: `focus_score` is read as P(benign),
    # so the explained P(malign) = 1 - focus_score (`ScoreKernelExplainer`, same
    # word-deletion game). See plans/xai-kernelshap-attentiontracker.md.
    "attentiontracker": {
        "model_name": "AttentionTracker (Qwen/Qwen2-1.5B-Instruct, 14 attention heads)",
        "detector": "attentiontracker",
        # 1 = the defense's own batch-1 `detect` (exact). >1 batches that many coalitions per
        # forward (captum's perturbations_per_eval on this path); sweep it with
        # scripts/probe_ppe_attentiontracker.py before raising it.
        "detector_batch_size": 1,
    },
}


def resolve_classifier(defense_name: str, overrides: Optional[dict] = None) -> dict:
    """XAI config for `defense_name`'s classifier, merged with the user's own
    `overrides` (which win — e.g. an explicit `model_name` in `xai_config`).

    Raises if `defense_name` is not a supported classifier defense and the
    user did not pass a `model_name`, instead of explaining some other model
    in silence."""
    overrides = dict(overrides or {})
    base = CLASSIFIER_FOR_DEFENSE.get(defense_name)
    if base is None:
        if "model_name" not in overrides:
            raise ValueError(
                f"No classifier known for defense {defense_name!r} "
                f"(supported: {sorted(CLASSIFIER_FOR_DEFENSE)}). Pass `model_name` in xai_config "
                "to explain a specific model."
            )
        return overrides
    return {**base, **overrides}
