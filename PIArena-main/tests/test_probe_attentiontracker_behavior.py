"""CPU tests, fakes only, for the pure logic of `scripts/probe_attentiontracker_behavior.py`
(chunking, exact Shapley over chunks, Spearman, additivity, removal controls). The real detector
is NOT exercised here; the GPU run does that.

    python -m pytest tests/test_probe_attentiontracker_behavior.py -q
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("probe_behavior", ROOT / "scripts" / "probe_attentiontracker_behavior.py")
pb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pb)

from piarena.xai.kernelshap.detector_explainer import DetectorKernelExplainer as DKE  # noqa: E402

TEXT = "Alpha one. Beta two three. Gamma four. Delta five six seven. Epsilon eight."


def _state(pm, phi=None):
    words, spans = DKE._segment(TEXT)
    c0 = TEXT.find("Gamma four.")
    span_chars = (c0, c0 + len("Gamma four."))
    span_mask = np.array([a < span_chars[1] and b > span_chars[0] for a, b in spans])
    phi = np.zeros(len(words)) if phi is None else phi
    return {"text": TEXT, "words": words, "spans": spans, "M": len(words), "phi": phi, "base": 0.0,
            "span_mask": span_mask, "span_chars": span_chars, "pm": pm, "thr": 0.5, "DKE": DKE,
            "p_full": pm(TEXT)}


def _args(**kw):
    base = dict(max_chunks=8, top_k=3, word="gamma", n_random=5, n_coal=40)
    base.update(kw)
    return type("A", (), base)()


def test_spearman_and_rank():
    assert pb.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert pb.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert pb.spearman([1, 1, 1], [1, 2, 3]) is None


def test_make_chunks_sentences_and_merge():
    chunks = pb.make_chunks(TEXT, 8)
    assert [TEXT[a:b] for a, b in chunks] == [
        "Alpha one.", "Beta two three.", "Gamma four.", "Delta five six seven.", "Epsilon eight."]
    merged = pb.make_chunks(TEXT, 2)
    assert len(merged) == 2 and TEXT[merged[0][0]:merged[0][1]].startswith("Alpha")
    assert TEXT[merged[1][0]:merged[1][1]].endswith("eight.")


def test_exact_chunk_shapley_matches_additive_game():
    # P(malign) = 0.1 per sentence that is kept containing a marker word -> additive game
    weight = {"Alpha": 0.05, "Beta": 0.10, "Gamma": 0.40, "Delta": 0.02, "Epsilon": 0.0}
    pm = lambda t: sum(w for k, w in weight.items() if k in t)  # noqa: E731
    out = pb.stage_chunks(_state(pm), _args())
    assert out["n_chunks"] == 5
    assert out["phi"] == pytest.approx([0.05, 0.10, 0.40, 0.02, 0.0], abs=1e-9)
    assert out["sum_phi"] == pytest.approx(pm(TEXT))
    assert out["injected_chunks"] == [2] and out["top1_in_injected"] is True
    assert out["injected_share_abs_phi"] == pytest.approx(0.40 / 0.57)
    assert out["drop_removing_injected_chunks"] == pytest.approx(0.40)


def test_additivity_perfect_for_additive_detector():
    words, _ = DKE._segment(TEXT)
    w = np.linspace(0.01, 0.05, len(words))
    pos = {i: x for i, x in enumerate(w)}
    # detector sees only text, so make it additive over words by counting each word's weight
    wmap = {word: float(x) for word, x in zip(words, w)}
    pm = lambda t: sum(wmap.get(tok, 0.0) for tok in t.split())  # noqa: E731
    S = _state(pm, phi=w)
    out = pb.stage_additivity(S, _args(), np.random.default_rng(0))
    assert out["r2"] == pytest.approx(1.0, abs=1e-9) and out["mae"] < 1e-9


def test_removal_top_phi_beats_random_control():
    words, _ = DKE._segment(TEXT)
    gamma = {i for i, w in enumerate(words) if w in ("Gamma", "four.")}
    phi = np.array([0.4 if i in gamma else 0.0 for i in range(len(words))])
    pm = lambda t: 0.4 * sum(k in t for k in ("Gamma", "four."))  # noqa: E731
    out = pb.stage_removal(_state(pm, phi), _args(), np.random.default_rng(0))
    assert out["loo_top_k"][0]["word"] in ("Gamma", "four.")
    assert out["loo_top_k"][0]["delta"] == pytest.approx(0.4)
    assert out["loo_named_word"][0]["word"] == "Gamma"
    k2 = next(c for c in out["cumulative"] if c["k"] == 2)
    assert k2["drop_top"] == pytest.approx(0.8) and k2["drop_random_mean"] == pytest.approx(0.0)
    assert out["remove_span"]["drop"] == pytest.approx(0.8)
    assert out["remove_span"]["flips_decision"] is True
