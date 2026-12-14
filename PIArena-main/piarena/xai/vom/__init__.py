"""Geração de V/O/M (Vetor, Objetivo, Mecânica) por LLMs a partir da evidência do XAI.

Importar este pacote é barato (sem torch/transformers/PIL); os backends carregam isso sob demanda.
"""
from .backends import BACKENDS, QwenBackend, Gemma3Backend, build_backend  # noqa: F401
from .evidence import Evidence, build_evidence  # noqa: F401
from .result import VomResult, compare, parse_llm_json  # noqa: F401
from .kappa import agreement_report, cohen_kappa  # noqa: F401
