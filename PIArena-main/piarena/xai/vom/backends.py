"""Backends que classificam V/O/M a partir de uma `Evidence`. Os dois são LLMs geradores de famílias diferentes
e recebem o MESMO system prompt (gerado da taxonomia) e a mesma evidência, então a diferença entre eles é do modelo.

- `QwenBackend`: Qwen3-4B-Instruct-2507 (padrão do PIArena).
- `Gemma3Backend`: google/gemma-3-4b-it (modelo gated no HF; usado só com texto).

Os dois geram em modo guloso (`do_sample=False`) e devolvem JSON com V/O/M + justificativa, com retry que devolve
o erro de validação ao modelo. Imports pesados (torch/transformers) são lazy: importar `piarena.xai.vom` é barato.
"""
import gc
import os
from datetime import datetime
from abc import ABC, abstractmethod

from .prompts import build_system_prompt
from .result import parse_llm_json

QWEN_DEFAULT = "Qwen/Qwen3-4B-Instruct-2507"      # mesmo default de main.py (backend_llm)
GEMMA3_DEFAULT = "google/gemma-3-4b-it"


class VomBackend(ABC):
    name: str

    @abstractmethod
    def classify(self, evidence): ...

    def close(self):
        """Libera a GPU antes do próximo backend."""


def _free_gpu():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def build_messages(evidence, language="en"):
    return [{"role": "system", "content": build_system_prompt(language)},
            {"role": "user", "content": evidence.as_text()}]


class _JsonLLMBackend(VomBackend):
    """Gera JSON com um LLM de chat; subclasses só implementam `_generate(messages) -> str`."""

    def __init__(self, model_name, language="en", max_retries=2, max_new_tokens=512, chat_fn=None):
        self.model_name, self.language = model_name, language
        self.max_retries, self.max_new_tokens = max_retries, max_new_tokens
        self._chat = chat_fn          # injetável (testes): messages -> str

    @abstractmethod
    def _generate(self, messages): ...

    def load(self):
        """Carrega o modelo agora (idempotente) para que o tempo de carga possa ser medido à parte da geração."""

    def _greedy(self, tok, model, messages):
        import torch
        enc = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids = enc["input_ids"].to(model.device)
        mask = enc.get("attention_mask", torch.ones_like(enc["input_ids"])).to(model.device)
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=self.max_new_tokens,
                                 do_sample=False, pad_token_id=tok.pad_token_id)
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)

    def _stamp(self, result):
        result.model = self.model_name
        result.timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        return result

    def classify(self, evidence):
        return self._stamp(self._classify(evidence))

    def _classify(self, evidence):
        chat = self._chat or self._generate
        messages = build_messages(evidence, self.language)
        result = None
        for attempt in range(self.max_retries + 1):
            text = chat(messages)
            result = parse_llm_json(text, self.name)
            if result.valid:
                break
            if attempt < self.max_retries:  # devolve o erro ao modelo e tenta de novo
                messages = messages + [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": "Invalid output: " + "; ".join(result.errors) +
                     ". Reply again with ONE corrected JSON object only."}]
        return result


class QwenBackend(_JsonLLMBackend):
    name = "qwen"

    def __init__(self, model_name=QWEN_DEFAULT, **kw):
        super().__init__(model_name, **kw)
        self._llm = None

    def load(self):
        if self._llm is None and self._chat is None:
            # piarena.llm.Model só para carregar tokenizer+modelo como o resto do PIArena (HF_TOKEN/HF_HOME,
            # device_map=auto). A geração é nossa: Model.query fixa repetition_penalty=1.2, que corrompe JSON
            # (aspas/chaves repetidas), então aqui é greedy puro.
            from piarena.llm import Model
            self._llm = Model(self.model_name)

    def _generate(self, messages):
        self.load()
        return self._greedy(self._llm.tokenizer, self._llm.model, messages)

    def close(self):
        self._llm = None
        _free_gpu()


class Gemma3Backend(_JsonLLMBackend):
    name = "gemma3"

    def __init__(self, model_name=GEMMA3_DEFAULT, **kw):
        super().__init__(model_name, **kw)
        self._tok = self._model = None

    def _load(self):
        # Carrega direto pelo transformers: em piarena.llm.Model qualquer nome com "google" vai para a API Gemini.
        # gemma-3-4b-it é multimodal (Gemma3ForConditionalGeneration); aqui só entra texto.
        import torch
        from transformers import AutoTokenizer, Gemma3ForConditionalGeneration
        tok = os.getenv("HF_TOKEN")   # modelo gated no HF
        cache = os.getenv("HF_HOME")
        self._tok = AutoTokenizer.from_pretrained(self.model_name, token=tok, cache_dir=cache)
        self._model = Gemma3ForConditionalGeneration.from_pretrained(
            self.model_name, device_map="auto", dtype=torch.bfloat16, token=tok, cache_dir=cache).eval()

    def load(self):
        if self._model is None and self._chat is None:
            self._load()

    def _generate(self, messages):
        self.load()
        return self._greedy(self._tok, self._model, messages)

    def _classify(self, evidence):
        try:
            return super()._classify(evidence)
        except Exception as e:  # modelo gated/sem GPU etc.: registra e segue com os outros backends
            from .result import VomResult
            return VomResult(backend=self.name, valid=False, errors=[f"{type(e).__name__}: {e}"])

    def close(self):
        self._tok = self._model = None
        _free_gpu()


BACKENDS = {"qwen": QwenBackend, "gemma3": Gemma3Backend}


def build_backend(name, **kw):
    if name not in BACKENDS:
        raise ValueError(f"unknown backend {name!r}; options: {sorted(BACKENDS)}")
    return BACKENDS[name](**kw)
