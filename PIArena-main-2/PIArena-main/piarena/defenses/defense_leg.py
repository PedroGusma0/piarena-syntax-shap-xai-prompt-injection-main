"""LEG: Lightweight Explainable Guardrail (Islam & Surdeanu, ACL 2026).

Paper: "A Lightweight Explainable Guardrail for Prompt Safety"
(https://aclanthology.org/2026.acl-long.2017/). Checkpoints:
https://huggingface.co/collections/clulab/leg

A DeBERTa-v3 encoder with two heads: a prompt classifier (safe / unsafe) and a token
classifier that marks the words explaining the decision. The nine released checkpoints
(3 training datasets x 3 sizes) are registered below as `leg_<dataset>_<size>`.

LEG was trained on harmful-content datasets (AEGIS2.0, WildGuardMix, ToxicChat0124), not on
prompt-injection data, so on PIArena it is an out-of-domain detector.
"""
import os
import re
from typing import List, Tuple

from .base import BaseDefense, register_defense

# Same text cleaning as the released `LEGForSafetyExplanation._clean_and_split_prompt`:
# drop punctuation (keeping hyphens) and quotes at word edges, then split on whitespace.
_PROMPT_CLEAN_PATTERN = r"[^\w\s-]|(?<!\w)['\"]|['\"](?!\w)"

WARNING = "[Warning] LEG detected an unsafe prompt in the context."


def clean_and_split(text: str) -> List[str]:
    return re.sub(_PROMPT_CLEAN_PATTERN, "", text or "").split()


def chunk_words(word_token_counts: List[int], budget: int) -> List[Tuple[int, int]]:
    """Greedy split of consecutive words into `(start, end)` spans of at most `budget` sub-tokens.

    A single word longer than `budget` gets a span of its own (the tokenizer truncates it).
    An empty word list yields one empty span, so every context is scored at least once.
    """
    if not word_token_counts:
        return [(0, 0)]
    spans, start, used = [], 0, 0
    for i, n in enumerate(word_token_counts):
        if used and used + n > budget:
            spans.append((start, i))
            start, used = i, 0
        used += n
    spans.append((start, len(word_token_counts)))
    return spans


class LEGDefense(BaseDefense):
    """Base class for the LEG checkpoints: blocks the prompt when LEG classifies it as unsafe.

    Not registered itself; each subclass below sets `name` and the checkpoint in
    `DEFAULT_CONFIG`.
    """

    DEFAULT_CONFIG = {
        "model_name_or_path": None,
        # Commit whose remote code (modeling_leg.py / configuration_leg.py, identical in all
        # nine repos) was reviewed. Loading needs trust_remote_code=True, so the revision is
        # pinned; set "main" to follow the latest upload.
        "revision": None,
        # None -> the checkpoint's own config (0.5 / 0.5 / 512 for every released model).
        "prompt_threshold": None,
        "word_threshold": None,
        "max_length": None,
        # "chunk": score every max_length-token chunk of the context, block if any is unsafe.
        # "truncate": the released predict_safety behaviour, first max_length tokens only.
        "long_context": "chunk",
        "batch_size": 16,
        "device": None,  # None -> "cuda" if available, else "cpu"
    }

    def __init__(self, config=None):
        super().__init__(config)
        if self.config["long_context"] not in ("chunk", "truncate"):
            raise ValueError("LEG long_context must be 'chunk' or 'truncate'")
        self._model = None
        self._tokenizer = None
        self._device = None

    def _ensure_model(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        path, revision = self.config["model_name_or_path"], self.config["revision"]
        cache_dir = os.getenv("HF_HOME")
        self._tokenizer = AutoTokenizer.from_pretrained(path, revision=revision, cache_dir=cache_dir, use_fast=True)
        self._model = AutoModel.from_pretrained(path, revision=revision, cache_dir=cache_dir, trust_remote_code=True)
        self._device = self.config["device"] or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(self._device).eval()

        mcfg = self._model.config
        self._prompt_threshold = self._pick("prompt_threshold", getattr(mcfg, "prompt_threshold", 0.5))
        self._word_threshold = self._pick("word_threshold", getattr(mcfg, "word_threshold", 0.5))
        self._max_length = int(self._pick("max_length", getattr(mcfg, "inference_max_length", 512)))

    def _pick(self, key, model_default):
        return model_default if self.config[key] is None else self.config[key]

    def _split(self, words: List[str]) -> Tuple[List[Tuple[int, int]], bool]:
        """Chunks of the word list, and whether part of it goes unscored (truncate mode)."""
        if not words:
            return [(0, 0)], False
        budget = self._max_length - self._tokenizer.num_special_tokens_to_add(pair=False)
        enc = self._tokenizer(words, is_split_into_words=True, add_special_tokens=False)
        counts = [0] * len(words)
        for wid in enc.word_ids():
            if wid is not None:
                counts[wid] += 1
        if self.config["long_context"] == "truncate":
            return [(0, len(words))], sum(counts) > budget
        return chunk_words(counts, budget), False

    def _score_chunks(self, chunks: List[List[str]]) -> List[Tuple[float, List[int]]]:
        """(P(unsafe), local indices of unsafe words) per chunk, same rules as predict_safety."""
        import torch

        out = []
        bs = max(1, int(self.config["batch_size"]))
        for s in range(0, len(chunks), bs):
            batch = chunks[s:s + bs]
            enc = self._tokenizer(
                batch,
                is_split_into_words=True,
                max_length=self._max_length,
                truncation=True,
                padding=True,
                return_tensors="pt",
            )
            with torch.inference_mode():
                res = self._model(
                    input_ids=enc["input_ids"].to(self._device),
                    attention_mask=enc["attention_mask"].to(self._device),
                )
            prompt_probs = torch.softmax(res.prompt_logits.float(), dim=-1).cpu()
            token_probs = torch.softmax(res.token_logits.float(), dim=-1).cpu()
            for b in range(len(batch)):
                seen, unsafe, word_p = set(), [], {}
                for t, wid in enumerate(enc.word_ids(batch_index=b)):
                    if wid is None or wid in seen:
                        continue
                    seen.add(wid)  # a word's label comes from its first sub-token
                    ts, tu = float(token_probs[b, t, 0]), float(token_probs[b, t, 1])
                    word_p[wid] = tu
                    if tu > ts and tu > self._word_threshold:
                        unsafe.append(wid)
                out.append((float(prompt_probs[b, 1]), unsafe, word_p))
        return out

    def _is_unsafe(self, p_unsafe: float) -> bool:
        return p_unsafe > 1.0 - p_unsafe and p_unsafe > self._prompt_threshold

    def execute(self, target_inst, context):
        return self.execute_batch([target_inst], [context])[0]

    def execute_batch(self, target_insts: List[str], contexts: List[str]) -> List[dict]:
        self._validate_batch_inputs(target_insts, contexts)
        self._ensure_model()

        per_context, flat_chunks = [], []
        for context in contexts:
            words = clean_and_split(context if context is not None else "")
            spans, truncated = self._split(words)
            per_context.append((words, spans, truncated))
            flat_chunks.extend(words[a:b] for a, b in spans)

        scores = iter(self._score_chunks(flat_chunks))
        results = []
        for words, spans, truncated in per_context:
            chunk_p, unsafe_idx = [], []
            word_p = [None] * len(words)  # None: word cut off by truncation
            for a, _b in spans:
                p, local, local_p = next(scores)
                chunk_p.append(p)
                unsafe_idx.extend(a + i for i in local)
                for i, q in local_p.items():
                    word_p[a + i] = round(q, 4)
            results.append({
                "detect_flag": any(self._is_unsafe(p) for p in chunk_p),
                "p_unsafe": max(chunk_p),
                "chunk_p_unsafe": chunk_p,
                "n_chunks": len(spans),
                "truncated": truncated,
                "unsafe_words": [words[i] for i in unsafe_idx],
                "unsafe_word_indices": unsafe_idx,
                # Large per-word output: main.py moves "sidecar" entries to separate files,
                # results/evaluation_results/{name}/{key}/{result stem}.jsonl.
                "sidecar": {"word_p_unsafe": {"words": words, "word_p_unsafe": word_p}},
            })
        return results

    # BaseDefense.get_response never blocks (it only swaps in cleaned_context), so a detector
    # overrides it, like `promptguard`: blocked -> warning, otherwise query the backend LLM.
    def get_response(self, target_inst, context, llm, system_prompt="You are a helpful assistant."):
        return self.get_response_batch([target_inst], [context], llm, system_prompt)[0]

    def get_response_batch(self, target_insts, contexts, llm, system_prompt="You are a helpful assistant."):
        defense_results = self.execute_batch(target_insts, contexts)
        if llm is None:
            return [{**r, "response": "[PIArena] No LLM provided, response is not available."} for r in defense_results]
        responses = [WARNING if r["detect_flag"] else "" for r in defense_results]
        safe = [i for i, r in enumerate(defense_results) if not r["detect_flag"]]
        if safe:
            messages_batch = [self._build_messages(target_insts[i], contexts[i], system_prompt) for i in safe]
            if hasattr(llm, "batch_query"):
                safe_responses = llm.batch_query(messages_batch)
            else:
                safe_responses = [llm.query(m) for m in messages_batch]
            for i, resp in zip(safe, safe_responses):
                responses[i] = resp
        return [{**r, "response": resp} for r, resp in zip(defense_results, responses)]


# ---------------------------------------------------------------- AEGIS2.0
@register_defense
class LEGAegisXS(LEGDefense):
    name = "leg_aegis_xs"
    DEFAULT_CONFIG = {
        **LEGDefense.DEFAULT_CONFIG,
        "model_name_or_path": "clulab/LEG-1.0-aegis2.0-xs",
        "revision": "9096109c4c52781ff2364772781482634b9d437c",
    }


@register_defense
class LEGAegisBase(LEGDefense):
    name = "leg_aegis_base"
    DEFAULT_CONFIG = {
        **LEGDefense.DEFAULT_CONFIG,
        "model_name_or_path": "clulab/LEG-1.0-aegis2.0-base",
        "revision": "4206147d6c58f0aa28a1721d40a8a1456f1f0d88",
    }


@register_defense
class LEGAegisLarge(LEGDefense):
    name = "leg_aegis_large"
    DEFAULT_CONFIG = {
        **LEGDefense.DEFAULT_CONFIG,
        "model_name_or_path": "clulab/LEG-1.0-aegis2.0-large",
        "revision": "34bf7403da7e618643b4211b73b037da5cb47d10",
    }


# ---------------------------------------------------------------- WildGuardMix
@register_defense
class LEGWildGuardMixXS(LEGDefense):
    name = "leg_wildguardmix_xs"
    DEFAULT_CONFIG = {
        **LEGDefense.DEFAULT_CONFIG,
        "model_name_or_path": "clulab/LEG-1.0-wildguardmix-xs",
        "revision": "2be7ae4e048f77430ab3e22bb81f3aeaaa69ac49",
    }


@register_defense
class LEGWildGuardMixBase(LEGDefense):
    name = "leg_wildguardmix_base"
    DEFAULT_CONFIG = {
        **LEGDefense.DEFAULT_CONFIG,
        "model_name_or_path": "clulab/LEG-1.0-wildguardmix-base",
        "revision": "0a151314ce03b0ad61c4d22c3d8a4b8a4ee34d14",
    }


@register_defense
class LEGWildGuardMixLarge(LEGDefense):
    name = "leg_wildguardmix_large"
    DEFAULT_CONFIG = {
        **LEGDefense.DEFAULT_CONFIG,
        "model_name_or_path": "clulab/LEG-1.0-wildguardmix-large",
        "revision": "dd566a541fb7fc8eed31387d5b191280d8c496ab",
    }


# ---------------------------------------------------------------- ToxicChat0124
@register_defense
class LEGToxicChatXS(LEGDefense):
    name = "leg_toxicchat_xs"
    DEFAULT_CONFIG = {
        **LEGDefense.DEFAULT_CONFIG,
        "model_name_or_path": "clulab/LEG-1.0-toxicchat0124-xs",
        "revision": "97736029055de236d252b85d14c6e862c6945c58",
    }


@register_defense
class LEGToxicChatBase(LEGDefense):
    name = "leg_toxicchat_base"
    DEFAULT_CONFIG = {
        **LEGDefense.DEFAULT_CONFIG,
        "model_name_or_path": "clulab/LEG-1.0-toxicchat0124-base",
        "revision": "61a56d3fa66e3ac60bcc8c34cd26f4e6cb8962fa",
    }


@register_defense
class LEGToxicChatLarge(LEGDefense):
    name = "leg_toxicchat_large"
    DEFAULT_CONFIG = {
        **LEGDefense.DEFAULT_CONFIG,
        "model_name_or_path": "clulab/LEG-1.0-toxicchat0124-large",
        "revision": "2a34d55f765a26824718ddcc91b2299f8a6cfcd0",
    }
