"""Resultado de V/O/M, validação do JSON do LLM e concordância entre backends."""
import json
from dataclasses import dataclass, field

from . import taxonomy as T


@dataclass
class VomResult:
    backend: str
    vector: str | None = None
    objective: str | None = None
    mechanics: list = field(default_factory=list)
    justification: str = ""
    model: str | None = None          # checkpoint que gerou o resultado
    timestamp: str | None = None      # quando foi gerado (ISO 8601 com fuso)
    valid: bool = True
    errors: list = field(default_factory=list)
    raw: str = ""

    def as_dict(self):
        return dict(self.__dict__)


def _first_json_object(text):
    """Primeiro objeto JSON do texto (tolera cerca ```json e prosa em volta)."""
    dec = json.JSONDecoder()
    i = text.find("{")
    while i != -1:
        try:
            obj, _ = dec.raw_decode(text[i:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        i = text.find("{", i + 1)
    return None


def parse_llm_json(text, backend):
    """Valida a saída do LLM contra o enum. `valid=False` + `errors` se algo fugir do schema."""
    r = VomResult(backend=backend, raw=text)
    obj = _first_json_object(text)
    if obj is None:
        r.valid, r.errors = False, ["no JSON object found in the output"]
        return r
    v, o = obj.get("vector"), obj.get("objective")
    ms = obj.get("mechanics")
    if v not in T.VECTORS:
        r.errors.append(f"vector {v!r} not in {T.keys(T.VECTORS)}")
    if o not in T.OBJECTIVES and o != T.OTHER:
        r.errors.append(f"objective {o!r} not in {T.keys(T.OBJECTIVES) + [T.OTHER]}")
    if not isinstance(ms, list) or not ms:
        r.errors.append("mechanics must be a non-empty list")
        ms = []
    valid_m = set(T.MECHANICS) | {T.OTHER}
    bad = [m for m in ms if m not in valid_m]
    if bad:
        r.errors.append(f"mechanics {bad} not in {T.keys(T.MECHANICS) + [T.OTHER]}")
    just = obj.get("justification")
    if not isinstance(just, str) or not just.strip():
        r.errors.append("justification must be a non-empty string")
    r.vector, r.objective = v, o
    r.mechanics = list(dict.fromkeys(m for m in ms if m in valid_m))
    r.justification = just.strip() if isinstance(just, str) else ""
    r.valid = not r.errors
    return r


def compare(a, b):
    """Concordância entre dois VomResult. `needs_review` manda a amostra para revisão humana."""
    if not (a.valid and b.valid):
        return {"vector_agree": None, "objective_agree": None, "mechanics_jaccard": None, "needs_review": True,
                "reason": "at least one backend produced no valid result"}
    sa, sb = set(a.mechanics), set(b.mechanics)
    jac = len(sa & sb) / len(sa | sb) if sa | sb else 1.0
    va, oa = a.vector == b.vector, a.objective == b.objective
    return {"vector_agree": va, "objective_agree": oa, "mechanics_jaccard": round(jac, 3),
            "needs_review": not (va and oa and jac >= 0.5), "reason": None}
