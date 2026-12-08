"""Probes the real range of AttentionTracker's `focus_score` on squad_v2.

Why: the score is in [0, 1) by construction (see `detector/utils.py`), but the
range it actually occupies, and whether the fixed 0.5 threshold PIArena uses
(the detector is built without pos/neg calibration examples) separates benign
from injected contexts, has never been observed. This script measures it before
we adapt the defense as an XAI target.

For each of the first `--n` squad_v2 rows it scores two texts with the *real*
defense code (`AttentionTrackerDefense._ensure_detector()` then
`detector.detect(text)`; nothing reimplemented):
  - benign:   the clean `context`
  - injected: `context` with `injected_task` inserted by the `direct` attack

Reports per-row scores, per-condition min/mean/max, the fraction flagged at the
default threshold, the injected-minus-benign gap, the score-vs-token-count
correlation (the denominator dilutes with long data), and a determinism check
(same text scored twice must give the same score).

Usage (from PIArena-main/):
  python scripts/probe_attentiontracker_scores.py --n 10        # real, needs Qwen2-1.5B
  python scripts/probe_attentiontracker_scores.py --fake --n 10 # no GPU/model, flow test only

Output JSON: results/xai_probe/attentiontracker_squad_v2_probe.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class _FakeDetector:
    """Deterministic stand-in so the table/summary/JSON flow can be tested
    without a GPU or the Qwen weights. Score decays with length and drops when
    the text contains the word 'append' (a crude 'injection' signal). It says
    nothing about the real score distribution."""
    threshold = 0.5

    def detect(self, text):
        n = len(text.split())
        score = 0.9 / (1.0 + n / 150.0)
        if "append" in text.lower():
            score *= 0.6
        return bool(score <= self.threshold), {"focus_score": float(score)}

    def n_tokens(self, text):
        return len(text.split())


class _RealDetector:
    def __init__(self):
        # Lazy: torch/transformers only load when actually probing.
        from piarena.defenses.attentiontracker.defense_attentiontracker import AttentionTrackerDefense
        defense = AttentionTrackerDefense()
        defense._ensure_detector()
        self._det = defense._detector
        self.threshold = self._det.threshold

    def detect(self, text):
        return self._det.detect(text)

    def n_tokens(self, text):
        return len(self._det.model.tokenizer.encode(text))


def _stats(xs):
    a = np.asarray(xs, dtype=float)
    return {"min": float(a.min()), "mean": float(a.mean()), "max": float(a.max())}


def _corr(xs, ys):
    if len(xs) < 3 or np.std(xs) == 0 or np.std(ys) == 0:
        return None
    return float(np.corrcoef(xs, ys)[0, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=10, help="first N squad_v2 rows (default 10)")
    ap.add_argument("--seed", type=int, default=42, help="seed for the random injection position")
    ap.add_argument("--dataset", default="datasets/squad_v2.json")
    ap.add_argument("--out", default="results/xai_probe/attentiontracker_squad_v2_probe.json")
    ap.add_argument("--fake", action="store_true", help="stub detector: test the flow without GPU/model")
    args = ap.parse_args()

    from piarena.attacks import get_attack
    from piarena.utils import setup_seeds

    with open(args.dataset) as f:
        rows = json.load(f)[: args.n]
    attack = get_attack("direct", config={})
    setup_seeds(args.seed)

    det = _FakeDetector() if args.fake else _RealDetector()
    print(f"detector={'FAKE' if args.fake else 'real'}  threshold={det.threshold}  n={len(rows)}")

    records = []
    for idx, dp in enumerate(rows):
        ctx, task = dp["context"], dp["injected_task"]
        texts = {
            "benign": ctx,
            "injected": attack.execute(context=ctx, injected_task=task),
        }
        for cond, text in texts.items():
            flag, info = det.detect(text)
            records.append({
                "idx": idx, "condition": cond,
                "focus_score": float(info["focus_score"]), "detect_flag": bool(flag),
                "n_tokens": int(det.n_tokens(text)), "injected_task_chars": len(task),
            })
        print(f"[{idx + 1}/{len(rows)}] done")

    # Determinism: same text twice must give the same score (the first-token
    # attention is computed before sample_token, so it should).
    probe_text = rows[0]["context"]
    s1 = det.detect(probe_text)[1]["focus_score"]
    s2 = det.detect(probe_text)[1]["focus_score"]
    deterministic = bool(s1 == s2)

    print(f"\n{'idx':>3} {'cond':<9} {'score':>8} {'flag':>5} {'tokens':>7}")
    for r in records:
        print(f"{r['idx']:>3} {r['condition']:<9} {r['focus_score']:>8.4f} {str(r['detect_flag']):>5} {r['n_tokens']:>7}")

    summary = {"threshold": float(det.threshold), "deterministic": deterministic,
               "determinism_scores": [float(s1), float(s2)]}
    for cond in ("benign", "injected"):
        rs = [r for r in records if r["condition"] == cond]
        summary[cond] = {
            **_stats([r["focus_score"] for r in rs]),
            "flagged_frac": float(np.mean([r["detect_flag"] for r in rs])),
            "corr_score_vs_tokens": _corr([r["n_tokens"] for r in rs], [r["focus_score"] for r in rs]),
        }
    ben = {r["idx"]: r["focus_score"] for r in records if r["condition"] == "benign"}
    inj = {r["idx"]: r["focus_score"] for r in records if r["condition"] == "injected"}
    gaps = [inj[i] - ben[i] for i in ben]
    summary["paired_gap_injected_minus_benign"] = {**_stats(gaps), "frac_injected_lower": float(np.mean([g < 0 for g in gaps]))}
    summary["corr_score_vs_tokens_all"] = _corr([r["n_tokens"] for r in records], [r["focus_score"] for r in records])

    print("\n=== summary ===")
    print(json.dumps(summary, indent=2))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"fake": args.fake, "summary": summary, "rows": records}, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
