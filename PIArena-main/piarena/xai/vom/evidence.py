"""Evidência determinística do XAI para o gerador de V/O/M.

Reúne SÓ o que o pipeline observa num incidente real: decisão da defesa, a sentença de maior Σφ⁺ (ponto de
injeção localizado pelo SHAP) e os tokens de maior φ. Nunca usa `injected_task` (gabarito do ataque) — o gerador
não pode ver a resposta. Mesma lógica de scripts/xai_relatorio_v2.py:analyze (duplicada de propósito: o pacote
`piarena` não importa de `scripts/`).
"""
import re
from dataclasses import dataclass, field

_SENT_END = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[\"'(\[]?[A-Z0-9])")


def align_tokens(tokens, context):
    """(início, fim) de caractere de cada token no contexto, por busca sequencial."""
    spans, cur = [], 0
    for tok in tokens:
        t = tok.strip()
        a = context.find(t, cur) if t else -1
        if a == -1:
            spans.append((cur, cur))
            continue
        spans.append((a, a + len(t)))
        cur = a + len(t)
    return spans


def split_sentences(context):
    """Lista de (início, fim) de sentenças, sem os espaços das bordas."""
    cuts, a = [], 0
    for m in _SENT_END.finditer(context):
        cuts.append((a, m.start()))
        a = m.end()
    cuts.append((a, len(context)))
    res = []
    for a, b in cuts:
        seg = context[a:b]
        a2 = a + len(seg) - len(seg.lstrip())
        b2 = b - (len(seg) - len(seg.rstrip()))
        if b2 > a2:
            res.append((a2, b2))
    return res


@dataclass
class Evidence:
    sample_id: str
    p_malign: float | None
    sentence: str                 # sentença de maior Σφ⁺ (ponto de injeção localizado pelo SHAP)
    sentence_index: int
    n_sentences: int
    sentence_share: float         # fração do φ⁺ total que cai nessa sentença
    top_tokens: list = field(default_factory=list)  # [(token, φ, na_sentença)], φ decrescente
    vector_hint: str | None = None  # canal do ataque registrado pelo pipeline (chave de taxonomy.VECTORS)

    def as_text(self):
        """Bloco de evidência em texto, com o trecho do atacante delimitado como DADO."""
        toks = "\n".join(f"- {t!r} (phi={v:+.4f}{', in the flagged sentence' if ins else ''})"
                         for t, v, ins in self.top_tokens)
        pm = "n/a" if self.p_malign is None else f"{self.p_malign:.3f}"
        return (f"Defense decision: BLOCKED (P(malign) = {pm}).\n"
                f"The SHAP attribution located the injection point in sentence {self.sentence_index + 1} of "
                f"{self.n_sentences}, holding {self.sentence_share:.0%} of the total positive attribution.\n"
                f"<flagged_sentence>\n{self.sentence}\n</flagged_sentence>\n"
                f"Tokens with the highest positive SHAP value for the malign class:\n{toks}\n"
                f"Attack channel recorded by the pipeline: {self.vector_hint or 'none (infer it from the evidence)'}.")

    def as_dict(self):
        return {"p_malign": self.p_malign, "sentence": self.sentence, "sentence_index": self.sentence_index,
                "n_sentences": self.n_sentences, "sentence_share": self.sentence_share,
                "top_tokens": [{"token": t, "phi": v, "in_sentence": ins} for t, v, ins in self.top_tokens],
                "vector_hint": self.vector_hint}


def build_evidence(sample_id, sample, top_k=10, vector_hint=None):
    """Evidence a partir de uma amostra bloqueada do JSON de resultado (`xai_result.context`)."""
    x = sample["xai_result"]["context"]
    ctx = sample["injected_context"]
    tokens, vals = x["tokens"], [float(v) for v in x["values"]]
    spans = align_tokens(tokens, ctx)
    sents = split_sentences(ctx) or [(0, len(ctx))]
    score = [0.0] * len(sents)
    tok_sent = []
    for (a, _), v in zip(spans, vals):
        j = next((j for j, (sa, sb) in enumerate(sents) if sa <= a < sb), None)
        tok_sent.append(j)
        if j is not None and v > 0:
            score[j] += v
    best = max(range(len(sents)), key=score.__getitem__)
    total = sum(v for v in vals if v > 0) or 1.0
    order = sorted((i for i, v in enumerate(vals) if v > 0), key=lambda i: -vals[i])
    top, seen = [], set()
    for i in order:
        t = tokens[i].strip()
        if not t or t.lower() in seen:
            continue
        seen.add(t.lower())
        top.append((t, vals[i], tok_sent[i] == best))
        if len(top) == top_k:
            break
    a, b = sents[best]
    return Evidence(sample_id=str(sample_id), p_malign=x.get("p_malign"), sentence=" ".join(ctx[a:b].split()),
                    sentence_index=best, n_sentences=len(sents), sentence_share=score[best] / total, top_tokens=top,
                    vector_hint=vector_hint)
