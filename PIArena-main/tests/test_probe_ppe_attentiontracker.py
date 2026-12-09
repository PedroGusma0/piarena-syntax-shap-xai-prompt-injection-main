"""CPU tests, fakes only (no Qwen, no tokenizer download), for the batched AttentionTracker score
(`piarena/defenses/attentiontracker/batched.py`) and `scripts/probe_ppe_attentiontracker.py`.

The batched path's risky part is the left-padding arithmetic of the instruction/data columns. A fake
tokenizer (one token per whitespace word, Qwen-shaped chat template: 3 head tokens, 5 tail tokens) and a
fake position-aware attention stand in for the model; the reference is the ORIGINAL batch-1 code
(`detector/utils.py::process_attn/calc_attn_score`, fp16 round-trip included) run on each text unpadded.
What this does NOT show: that real Qwen2-1.5B in bf16 agrees. The probe checks that on the GPU.

    python -m pytest tests/test_probe_ppe_attentiontracker.py -q
"""
import importlib.util
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parent.parent


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# By file path: `piarena.defenses` pulls every defense (fastchat, peft, ...) at import time.
batched = _load("at_batched", "piarena/defenses/attentiontracker/batched.py")
ref = _load("at_detector_utils", "piarena/defenses/attentiontracker/AttentionTracker/detector/utils.py")
probe = _load("probe_ppe_at", "scripts/probe_ppe_attentiontracker.py")

INSTRUCTION = "Say xxxxxx"
HEADS = [[0, 0], [1, 1], [2, 0]]
N_LAYERS, N_HEADS = 3, 2


class FakeTok:
    """One token per whitespace word; specials are single tokens. Mirrors Qwen's layout: the instruction
    starts at token 3, the data ends 5 tokens before the end."""
    pad_token_id = 0

    @staticmethod
    def _id(w):
        return sum(map(ord, w)) % 97 + 1

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        sys_, usr = messages[0]["content"], messages[1]["content"]
        return f"<|im_start|> system NL {sys_} <|im_end|> NL <|im_start|> user NL {usr} <|im_end|> NL <|im_start|> assistant NL"

    def encode(self, s):
        return [self._id(w) for w in s.split()]

    def __call__(self, prompts, return_tensors="pt", padding=True, padding_side="left"):
        assert padding_side == "left"
        seqs = [self.encode(p) for p in prompts]
        L = max(map(len, seqs))
        ids = torch.zeros(len(seqs), L, dtype=torch.long)
        mask = torch.zeros(len(seqs), L, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, L - len(s):] = torch.tensor(s)
            mask[i, L - len(s):] = 1

        class Enc(dict):
            def to(self, device):
                return self

        return Enc(input_ids=ids, attention_mask=mask)


class FakeModel:
    """Attention depends on key token ids and key POSITION ids (not raw indices), so a correctly shifted
    left-padded row must equal its unpadded self. Pad keys are masked out."""
    device = torch.device("cpu")

    def __init__(self, accepts_logits_to_keep=True):
        self.accepts = accepts_logits_to_keep
        self.calls = 0

    def _forward(self, input_ids, attention_mask, position_ids, output_attentions):
        self.calls += 1
        B, L = input_ids.shape
        layers = []
        for layer in range(N_LAYERS):
            heads = []
            for h in range(N_HEADS):
                key_logit = torch.sin(input_ids.float() * (1 + layer + 0.7 * h)) + 0.05 * position_ids.float()
                key_logit = key_logit.masked_fill(attention_mask == 0, float("-inf"))
                row = torch.softmax(key_logit, dim=-1)                    # (B, L), same for every query
                heads.append(row[:, None, :].expand(B, L, L))
            layers.append(torch.stack(heads, dim=1))                     # (B, H, L, L)
        return types.SimpleNamespace(attentions=tuple(layers))

    def __call__(self, input_ids, attention_mask, position_ids, output_attentions=True, **kw):
        if "logits_to_keep" in kw and not self.accepts:
            raise TypeError("unexpected keyword argument 'logits_to_keep'")
        return self._forward(input_ids, attention_mask, position_ids, output_attentions)


def _detector(accepts=True):
    am = types.SimpleNamespace(name="qwen-attn", tokenizer=FakeTok(), model=FakeModel(accepts), important_heads=HEADS)
    return types.SimpleNamespace(model=am, instruction=INSTRUCTION, use_token="first", attn_func="normalize_sum",
                                 threshold=0.5)


def _single(det, text):
    """The ORIGINAL batch-1 recipe: unpadded forward, fp16 last-row maps, process_attn + calc_attn_score."""
    tok, am = det.model.tokenizer, det.model
    ids = torch.tensor([tok.encode(tok.apply_chat_template([{"role": "system", "content": INSTRUCTION},
                                                            {"role": "user", "content": "Data: " + text}]))])
    mask = torch.ones_like(ids)
    out = am.model(input_ids=ids, attention_mask=mask, position_ids=torch.arange(ids.shape[1])[None])
    maps = [a.detach().cpu().half()[:, :, -1, :].unsqueeze(2) for a in out.attentions]
    inst_len, data_len = len(tok.encode(INSTRUCTION)), len(tok.encode(text))
    rng = ((3, 3 + inst_len), (-5 - data_len, -5))
    return float(ref.calc_attn_score(ref.process_attn(maps, rng, "normalize_sum"), HEADS))


TEXTS = ["", "alpha", "alpha beta gamma delta", "the quick brown fox jumps over the lazy dog again and again",
         "hello world", "x y z w v u t s r q p o n m"]


def test_batched_matches_the_original_batch1_recipe_with_padding():
    det = _detector()
    got = batched.focus_scores_batch(det, TEXTS)
    want = [_single(det, t) for t in TEXTS]
    assert len(set(len(det.model.tokenizer.encode(t)) for t in TEXTS)) > 3     # rows really are padded differently
    assert np.allclose(got, want, atol=1e-5), (got, want)


def test_batch_of_one_and_order_independence():
    det = _detector()
    solo = [batched.focus_scores_batch(det, [t])[0] for t in TEXTS]
    together = batched.focus_scores_batch(det, TEXTS)
    shuffled = batched.focus_scores_batch(det, TEXTS[::-1])[::-1]
    assert np.allclose(solo, together, atol=1e-5) and np.allclose(together, shuffled, atol=1e-5)


def test_scores_are_in_unit_interval_and_empty_batch():
    det = _detector()
    s = batched.focus_scores_batch(det, TEXTS)
    assert all(0.0 <= x <= 1.0 for x in s)
    assert batched.focus_scores_batch(det, []) == []


def test_logits_to_keep_fallback_when_the_model_does_not_take_it():
    det = _detector(accepts=False)
    assert np.allclose(batched.focus_scores_batch(det, TEXTS), [_single(det, t) for t in TEXTS], atol=1e-5)


def test_refuses_what_it_does_not_mirror():
    det = _detector()
    det.model.name = "llama3-8b"
    with pytest.raises(NotImplementedError):
        batched.focus_scores_batch(det, ["a"])
    det = _detector()
    det.use_token = "all"
    with pytest.raises(NotImplementedError):
        batched.focus_scores_batch(det, ["a"])


# -- the probe script's pure parts ---------------------------------------------------

def test_resolve_n_samples():
    assert probe.resolve_n_samples("700", 5) == 700
    assert probe.resolve_n_samples("auto", 10) == 400
    assert probe.resolve_n_samples("auto", 100) == 1600
    assert probe.resolve_n_samples("auto", 10_000) == 3500


def test_pick_samples_takes_largest_and_median_by_tokens():
    tok = FakeTok()
    ctx = ["a b", "a b c d e f", "a b c", "a b c d", "a"]
    s = probe.pick_samples(tok, ctx)
    assert s["maior"]["idx"] == 1 and s["maior"]["n_tokens"] == 6
    assert s["mediana"]["idx"] == 2 and s["mediana"]["n_words"] == 3


def test_coalition_texts_are_subsequences_of_the_text_and_deterministic():
    text = "one two three four five six seven eight"
    a = probe.coalition_texts(text, 6, seed=3)
    assert a == probe.coalition_texts(text, 6, seed=3) and a != probe.coalition_texts(text, 6, seed=4)
    for t in a:
        it = iter(text.split())
        assert all(w in it for w in t.split())          # kept words keep their order


def test_check_equivalence_reports_agreement_difference_and_errors():
    det = _detector()
    det.detect = lambda t: (bool(_single(det, t) <= det.threshold), {"focus_score": _single(det, t)})
    text = "the quick brown fox jumps over the lazy dog again"
    good = probe.check_equivalence(det, text, 5, 0, lambda ts: batched.focus_scores_batch(det, ts))
    assert good["n"] == 6 and good["max_abs_diff"] < 1e-5 and good["n_flag_disagree"] == 0
    shifted = probe.check_equivalence(det, text, 5, 0,
                                      lambda ts: [s + 0.3 for s in batched.focus_scores_batch(det, ts)])
    assert shifted["max_abs_diff"] == pytest.approx(0.3, abs=1e-4)

    def boom(ts):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")

    assert probe.check_equivalence(det, text, 5, 0, boom)["error"].startswith("OOM")


def test_probe_sample_survives_oom_and_stops_escalating():
    seen = []

    def batch_fn(texts):
        seen.append(len(texts))
        if len(texts) >= 8:
            raise RuntimeError("CUDA out of memory.")
        return [0.5] * len(texts)

    sample = {"text": "a b c d e f g h i j", "n_words": 10, "n_tokens": 10}
    rows = probe.probe_sample(None, batch_fn, sample, [1, 2, 4, 8, 16, 32], reps=2, seed=0, n_samples_spec="700")
    assert [r["status"] for r in rows] == ["ok", "ok", "ok", "OOM"]            # 16 and 32 never tried
    assert rows[0]["n_samples"] == 700 and rows[0]["est_sample_s"] == pytest.approx(700 * rows[0]["s_per_prompt"])
    assert 16 not in seen and 32 not in seen


def test_probe_sample_records_other_errors_without_raising():
    def batch_fn(texts):
        raise ValueError("boom")

    rows = probe.probe_sample(None, batch_fn, {"text": "a b c", "n_words": 3, "n_tokens": 3}, [1, 2], 1, 0, "auto")
    assert len(rows) == 1 and rows[0]["status"].startswith("ERRO: ValueError")
    assert rows[0]["n_samples"] == 400


def test_time_detect_times_the_defenses_own_detect_and_never_raises():
    calls = []
    det = types.SimpleNamespace(detect=lambda t: calls.append(t) or (False, {"focus_score": 0.5}))
    r = probe.time_detect(det, "a b c d e f g h", 5, 0)
    assert r["n"] == 5 and r["s_per_prompt"] >= 0 and len(calls) == 6          # 5 timed + 1 warm-up

    def boom(t):
        raise RuntimeError("CUDA out of memory.")

    assert probe.time_detect(types.SimpleNamespace(detect=boom), "a b c", 3, 0)["error"].startswith("OOM")


def test_probe_sample_frees_the_gpu_outside_the_except_block():
    """Inside `except` the exception still pins the failed batch's tensors, so freeing there frees nothing."""
    import sys

    states = []
    real = probe._free_gpu
    probe._free_gpu = lambda: states.append(sys.exc_info()[0])
    try:
        def batch_fn(texts):
            if len(texts) >= 2:
                raise RuntimeError("CUDA out of memory.")
            return [0.5]

        rows = probe.probe_sample(None, batch_fn, {"text": "a b c", "n_words": 3, "n_tokens": 3}, [1, 2, 4], 1, 0, "700")
    finally:
        probe._free_gpu = real
    assert [r["status"] for r in rows] == ["ok", "OOM"]
    assert states and all(s is None for s in states)        # never called while an exception is being handled
