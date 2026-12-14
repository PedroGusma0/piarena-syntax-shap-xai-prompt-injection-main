"""Coeficiente kappa de Cohen entre dois backends de V/O/M (coerência entre os LLMs do relatório).

- V e O: um rótulo por amostra -> kappa nominal (`cohen_kappa`).
- M: vários rótulos por amostra -> um kappa binário por mecânica (presente/ausente) e a média (macro) das definidas.
  Também reporta o Jaccard médio, que é o critério já usado em `compare`.
Só entram amostras em que os DOIS backends são válidos. Kappa fica `None` (indefinido) quando a concordância
esperada por acaso é 1 (um dos avaliadores, ou os dois, usa um único valor em todas as amostras): nesse caso só a
concordância observada é informativa, e isso é dito em `note`.
Sem dependências pesadas.
"""
from collections import Counter

from . import taxonomy as T

MIN_RELIABLE_N = 30   # abaixo disso o kappa é apenas indicativo


def interpret(k):
    """Faixas de Landis & Koch (1977)."""
    if k is None:
        return "indefinido"
    if k < 0:
        return "pior que o acaso"
    for lim, name in ((0.20, "leve"), (0.40, "razoável"), (0.60, "moderada"), (0.80, "substancial")):
        if k <= lim:
            return name
    return "quase perfeita"


def cohen_kappa(a, b):
    """Kappa de Cohen para duas listas paralelas de rótulos nominais."""
    n = len(a)
    if n != len(b):
        raise ValueError("listas de tamanhos diferentes")
    if n == 0:
        return {"kappa": None, "observed": None, "expected": None, "n": 0, "interpretation": interpret(None),
                "note": "sem amostras válidas"}
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in set(ca) | set(cb)) / (n * n)
    if pe >= 1.0:
        k, note = None, "indefinido: os dois avaliadores usaram um único valor em todas as amostras"
    else:
        k, note = (po - pe) / (1 - pe), None
    return {"kappa": None if k is None else round(k, 4), "observed": round(po, 4), "expected": round(pe, 4),
            "n": n, "interpretation": interpret(k), "note": note}


def _confusion(a, b):
    out = {}
    for x, y in zip(a, b):
        out.setdefault(str(x), {}).setdefault(str(y), 0)
        out[str(x)][str(y)] += 1
    return out


def agreement_report(vom, a_name, b_name):
    """`vom` = JSON de scripts/xai_vom_llm.py ({idx: {backend: VomResult-dict}}). Kappa de `a_name` x `b_name`."""
    pairs = [(v[a_name], v[b_name]) for v in vom.values()
             if a_name in v and b_name in v and v[a_name].get("valid") and v[b_name].get("valid")]
    total = sum(1 for v in vom.values() if a_name in v and b_name in v)
    rep = {"backends": [a_name, b_name], "n_samples": total, "n_valid_pairs": len(pairs),
           "warning": None if len(pairs) >= MIN_RELIABLE_N else
           f"apenas {len(pairs)} pares válidos (< {MIN_RELIABLE_N}): kappa apenas indicativo"}
    for key, field in (("vector", "vector"), ("objective", "objective")):
        xa, xb = [p[0][field] for p in pairs], [p[1][field] for p in pairs]
        rep[key] = {**cohen_kappa(xa, xb), "confusion": _confusion(xa, xb)}
    labels = [*T.keys(T.MECHANICS), T.OTHER]
    per, jac = {}, []
    for lab in labels:
        xa = [lab in p[0]["mechanics"] for p in pairs]
        xb = [lab in p[1]["mechanics"] for p in pairs]
        if any(xa) or any(xb):                      # mecânica nunca citada por ninguém não entra na média
            per[lab] = cohen_kappa(xa, xb)
    for p in pairs:
        sa, sb = set(p[0]["mechanics"]), set(p[1]["mechanics"])
        jac.append(len(sa & sb) / len(sa | sb) if sa | sb else 1.0)
    defined = [v["kappa"] for v in per.values() if v["kappa"] is not None]
    macro = round(sum(defined) / len(defined), 4) if defined else None
    rep["mechanics"] = {"per_mechanic": per, "macro_kappa": macro, "interpretation": interpret(macro),
                        "n_mechanics_defined": len(defined), "n_mechanics_used": len(per),
                        "mean_jaccard": round(sum(jac) / len(jac), 4) if jac else None}
    return rep


def format_report(rep):
    a, b = rep["backends"]
    L = [f"Kappa de Cohen: {a} x {b} — {rep['n_valid_pairs']}/{rep['n_samples']} pares válidos"]
    if rep["warning"]:
        L.append(f"  AVISO: {rep['warning']}")
    for key, title in (("vector", "V (vetor)"), ("objective", "O (objetivo)")):
        r = rep[key]
        k = "indefinido" if r["kappa"] is None else f"{r['kappa']:.3f}"
        L.append(f"  {title}: kappa={k} ({r['interpretation']}), concordância observada={r['observed']}"
                 + (f" — {r['note']}" if r["note"] else ""))
    m = rep["mechanics"]
    mk = "indefinido" if m["macro_kappa"] is None else f"{m['macro_kappa']:.3f}"
    L.append(f"  M (mecânicas): kappa macro={mk} ({m['interpretation']}; {m['n_mechanics_defined']}/"
             f"{m['n_mechanics_used']} mecânicas com kappa definido), Jaccard médio={m['mean_jaccard']}")
    for lab, r in m["per_mechanic"].items():
        k = "indefinido" if r["kappa"] is None else f"{r['kappa']:.3f}"
        L.append(f"    - {lab}: kappa={k}, obs={r['observed']}")
    return "\n".join(L)
