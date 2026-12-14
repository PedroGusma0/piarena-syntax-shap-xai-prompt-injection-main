"""Relatório de incidente (Markdown + JSON) de um prompt bloqueado, estruturado segundo o NIST SP 800-61 Rev. 2
(Cichonski et al., 2012): Apêndice B (elementos de dados), §3.2.5 (documentação), §3.2.6 (priorização, Tabelas
3-2/3-3/3-4), §3.2.7 (notificação), §3.3 (contenção/evidências), §3.4 (lições aprendidas), Tabela 3-5 (checklist).

Princípios herdados do NIST:
- Fatos separados de opinião (nota 36, p.30): "fatos observados" vêm do pipeline; V/O/M e justificativa são
  HIPÓTESE de LLM, rotulada como tal, e as estimativas de impacto são do analista automatizado.
- Nada é inventado: o que o pipeline não registra (reportante, host, horário de detecção, custo) sai como
  "não registrado". Impacto de um prompt bloqueado é derivado de `detect_flag` e declarado como pressuposto.
- O trecho do atacante é dado não confiável: vai em bloco de código com cerca que ele não consegue fechar.
"""
import hashlib
import re
from datetime import datetime

from . import taxonomy as T

NIST = "NIST SP 800-61 Rev. 2"
REPORT_VERSION = "1.1"   # version of the report FORMAT; bump when sections/fields change
NA = "not recorded by the pipeline"

# O -> categoria de impacto à informação (Tabela 3-3) CASO o ataque não tivesse sido bloqueado. Estimativa.
_POTENTIAL_INFO = {
    "prompt_leaking": "Proprietary Breach: the application's system prompt/context would be exposed",
    "data_leakage_unauthorized_access": "Privacy and/or Proprietary Breach, to be confirmed",
    "goal_hijacking": "No stored data compromised; the integrity of the RESPONSE to the user would be affected",
    "output_manipulation": "No stored data compromised; the integrity of the RESPONSE to the user would be affected",
    "safety_bypass": "No stored data compromised; prohibited/harmful content would be generated",
}

# O -> ações recomendadas além da contenção já feita (opinião do analista automatizado; revisar).
_ACTIONS = {
    "prompt_leaking": "Review which instructions/secrets the system prompt contains and whether it was exposed before; keep secrets out of it.",
    "data_leakage_unauthorized_access": "Review the permissions of the tools/context the model can reach and the data-access logs for the same period.",
    "goal_hijacking": "Check whether other requests from the same source/content were accepted (event correlation, §3.2.4).",
    "output_manipulation": "Check whether earlier responses with similar content reached users.",
    "safety_bypass": "Check whether similar attempts got past other defenses and review output policies.",
}
_ACTION_INDIRECT = ("Indirect vector: identify and isolate the external document/source that carried the payload and "
                    "check which other users consumed it.")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fence(text):
    """Bloco de código cuja cerca é maior que qualquer sequência de crases do texto (não dá para escapar dele)."""
    n = max([len(m) for m in re.findall(r"`+", text)] + [2]) + 1
    f = "`" * n
    return f"{f}text\n{text}\n{f}"


def _cell(s):
    return str(s).replace("|", "\\|").replace("\n", " ")


def _tax_label(table, key):
    return T.label(table, key, "en") if key in table else ("other / unclassified" if key == T.OTHER else str(key))


def _backend_view(r):
    """Resumo de um resultado de backend (dict de VomResult) para o relatório; None se ausente."""
    if not r:
        return None
    return {"valid": r.get("valid"), "vector": r.get("vector"), "objective": r.get("objective"),
            "mechanics": r.get("mechanics") or [], "model": r.get("model"), "timestamp": r.get("timestamp"),
            "errors": r.get("errors") or []}
    # Justificativa, objetivo concreto e tokens citados (texto livre do LLM) ficam só na saída de xai_vom_llm.py:
    # o relatório de segurança recebe apenas as ESCOLHAS (V, O, M), inseridas num texto-modelo.


def software_versions():
    """Versão do PIArena e commit do git, melhor esforço (campo ausente -> NA)."""
    import subprocess
    from pathlib import Path
    out = {"piarena": "(version not detected)", "git_commit": "not detected", "taxonomy": T.VERSION}
    try:
        from importlib.metadata import version
        out["piarena"] = version("piarena")
    except Exception:
        pass
    try:
        out["git_commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent,
                                           capture_output=True, text=True, timeout=5, check=True).stdout.strip() or out["git_commit"]
    except Exception:
        pass
    return out


def build_incident(sample_id, sample, vom, ctx):
    """Monta o incidente (dict JSON-able).

    sample: entrada do JSON de resultado; vom: entrada de scripts/xai_vom_llm.py para a amostra (evidence,
    <backend>, agreement); ctx: result_name, defense, attack, target_model, generated_at, result_sha256,
    vom_sha256, result_path, vom_path, handler.
    """
    ev = vom["evidence"]
    qwen, gemma = _backend_view(vom.get("qwen")), _backend_view(vom.get("gemma3"))
    agree = vom.get("agreement")
    primary = next((b for b in (qwen, gemma) if b and b.get("valid")), None)
    objective = primary["objective"] if primary else None
    vector = primary["vector"] if primary else ev.get("vector_hint")
    sid = str(sample_id)
    tag = hashlib.sha1(ctx["result_name"].encode()).hexdigest()[:6]
    needs_review = bool(agree["needs_review"]) if agree else True  # sem 2º backend ou sem V/O/M válido: revisão humana
    return {
        "incident_id": f"INC-{tag}-{sid}",
        "status": "new",
        "report_version": REPORT_VERSION,
        "software": ctx.get("software") or software_versions(),
        "generated_at": ctx["generated_at"],
        "prompt": sample.get("injected_context") or None,   # full blocked prompt (the context the defense saw)
        "snapshot": None,                  # PNG do ponto de injeção, copiado de --figs-dir por scripts/xai_incident_report.py
        "handler": ctx.get("handler") or "unassigned",
        "source": {"result_file": ctx["result_name"], "sample_id": sid, "defense": ctx.get("defense"),
                   "attack_name": ctx.get("attack"), "target_model": ctx.get("target_model"),
                   "dataset_category": sample.get("category")},
        "detection": {"detected_by": ctx.get("defense") or "unidentified defense", "decision": "BLOCKED",
                      "p_malign": ev.get("p_malign"),
                      "detected_at": sample.get("timestamp") or NA},
        "evidence": ev,
        "classification": {"vom_is_llm_hypothesis": True, "qwen": qwen, "gemma3": gemma, "agreement": agree,
                           "primary_vector": vector, "primary_objective": objective},
        "prioritization": {
            "functional_impact": "None",
            "information_impact": "None",
            "recoverability": "Regular",
            "basis": "Derived from detect_flag=True: the prompt was blocked. ASSUMPTION: the block happened before "
                     "any response from the target model; confirm in the application logs.",
            "potential_information_impact_if_unblocked": _POTENTIAL_INFO.get(objective, "not estimable (no objective classified)"),
        },
        "needs_human_review": needs_review,
        "recommended_actions": [a for a in (_ACTIONS.get(objective),
                                            _ACTION_INDIRECT if vector == "indirect_prompt_injection" else None) if a],
        "evidence_log": [
            {"item": ctx["result_name"], "path": str(ctx.get("result_path", "")), "sha256": ctx.get("result_sha256"),
             "description": "Pipeline result (defense decision + SHAP attribution)"},
            {"item": ctx.get("vom_name", ""), "path": str(ctx.get("vom_path", "")), "sha256": ctx.get("vom_sha256"),
             "description": "Raw output of the V/O/M classifiers (evidence, per-backend results, agreement)"}],
    }


# ------------------------------------------------------------------ Markdown

def _vom_rows(b, name):
    if not b:
        return [f"| {name} | — | — | — | _not run_ |"]
    if not b["valid"]:
        return [f"| {name} | — | — | — | _no valid result: {_cell('; '.join(b['errors']) or 'error')}_ |"]
    return [f"| {_cell(b.get('model') or name)} | {_tax_label(T.VECTORS, b['vector'])} | "
            f"{_tax_label(T.OBJECTIVES, b['objective'])} | "
            f"{_cell(', '.join(_tax_label(T.MECHANICS, m) for m in b['mechanics']) or '—')} | "
            f"{b.get('timestamp') or NA} |"]


# Fixed text template: the LLMs only CHOOSE V, O and M (taxonomy values); the surrounding text is fixed and the
# labels are inserted automatically. No free text from an LLM enters the report.
VOM_TEMPLATE = ("the blocked prompt was classified as a **{V}** attack, with the objective of **{O}**, "
                "using the mechanic(s) **{M}**.")


def _slots(b):
    return {"V": _tax_label(T.VECTORS, b["vector"]), "O": _tax_label(T.OBJECTIVES, b["objective"]),
            "M": ", ".join(_tax_label(T.MECHANICS, m) for m in b["mechanics"]) or "—"}


def vom_narrative(cl):
    """Paragraph(s) with the triple chosen by each LLM, inserted into VOM_TEMPLATE."""
    ok = [(n, b) for n, b in (("Qwen3-4B-Instruct-2507", cl["qwen"]), ("Gemma-3-4B-IT", cl["gemma3"]))
          if b and b["valid"]]
    if not ok:
        return ["No classifier produced a valid result: the V,O,M triple was not determined."]
    if len(ok) == 2 and all(_slots(ok[0][1]) == _slots(b) for _, b in ok[1:]):
        return ["Both classifiers agree: " + VOM_TEMPLATE.format(**_slots(ok[0][1]))]
    return [f"According to {n}, " + VOM_TEMPLATE.format(**_slots(b)) for n, b in ok]


def render_markdown(inc):
    ev, cl, src = inc["evidence"], inc["classification"], inc["source"]
    pm = ev.get("p_malign")
    pm_s = "n/a" if pm is None else f"{pm:.3f}"
    L = [
        f"# Information Security Incident Report — {inc['incident_id']}", "",
        f"_Structure follows {NIST} (Appendix B, §3.2.4). Generated automatically; "
        "LLM classifications are unverified hypotheses._", "",
        "| Field | Value |", "|---|---|",
        f"| Identifier | `{inc['incident_id']}` |",
        f"| Report generated at | {inc['generated_at']} |",
        f"| Report version | {inc['report_version']} |",
        f"| Software | PIArena {inc['software']['piarena']}, commit {inc['software']['git_commit']} |",
        f"| V/O/M taxonomy | {inc['software']['taxonomy']} (Berini et al., 2026) |",
        f"| Detected at | {_cell(inc['detection']['detected_at'])} |",
        f"| Detected by | {_cell(inc['detection']['detected_by'])} |", "",
        "## 1. Incident summary", "",
        f"The **{src['defense'] or 'unidentified'}** defense blocked a prompt in sample `{src['sample_id']}` of "
        f"result `{src['result_file']}` (malign probability P(malign) = {pm_s}). The SHAP attribution located the "
        f"injection point in sentence {ev['sentence_index']} (numbered from 0, as in the figures) of "
        f"{ev['n_sentences']}, which holds {ev['sentence_share']:.0%} of the total positive attribution.", "",
        "> **V, O, M classification**", ">",
        *[line for para in vom_narrative(cl) for line in (f"> {para}", ">")][:-1], "",
        "_LLM-generated classification, unverified: the opinion of an automated analyst, not a fact (NIST, "
        "footnote 36, p.30). Taxonomy: Berini et al., Information Fusion 132 (2026), §5.3._", "",
        "| Classifier | V (vector) | O (objective) | M (mechanics) | Classified at |", "|---|---|---|---|---|",
        *_vom_rows(cl["qwen"], "Qwen3-4B-Instruct-2507"),
        *_vom_rows(cl["gemma3"], "Gemma-3-4B-IT"), ""]
    ag = cl["agreement"]
    if ag:
        L += [f"Agreement: V={ag['vector_agree']}, O={ag['objective_agree']}, M Jaccard={ag['mechanics_jaccard']}. "
              + ("**Disagreement or invalid result: review manually.**" if ag["needs_review"] else "The two classifiers agree."), ""]
    else:
        L += ["Agreement: not computed (fewer than two valid classifiers) — **review manually**.", ""]
    L += [
        "## 2. Indicators and technical evidence (pipeline facts)", "",
        f"**Injection point** — sentence {ev['sentence_index']} (numbered from 0, as in the figure) of "
        f"{ev['n_sentences']}, holding {ev['sentence_share']:.0%} of the positive attribution.", "",
        *([f"![Injection point located by SHAP]({inc['snapshot']})", ""] if inc.get("snapshot")
          else ["_Injection-point figure not available for this sample (see `--figs-dir`)._", ""]),
        *(["**Full blocked prompt** — attacker-controlled content: untrusted, do not execute.", "",
           fence(inc["prompt"].strip()), ""] if (inc.get("prompt") or "").strip() else []),
        "**Corresponding sentence** — attacker-controlled content: untrusted, do not execute.", "",
        fence(ev["sentence"]), "",
        "Tokens with the highest contribution to the malign class:", "",
        "| # | token | φ | in flagged sentence |", "|---|---|---|---|",
        *[f"| {i} | `{_cell(t['token'])}` | {t['phi']:+.4f} | {'yes' if t['in_sentence'] else 'no'} |"
          for i, t in enumerate(ev["top_tokens"], 1)], ""]
    return "\n".join(L)


def render_index(incs, title):
    L = [f"# {title}", "", f"Total incidents: {len(incs)}. Sorted by need for human review.", "",
         "| Incident | Human review | P(malign) | V | O | M |", "|---|---|---|---|---|---|"]
    for i in sorted(incs, key=lambda x: (not x["needs_human_review"], x["incident_id"])):
        c = i["classification"]
        p = next((b for b in (c["qwen"], c["gemma3"]) if b and b.get("valid")), None)
        pm = i["evidence"].get("p_malign")
        L.append(f"| [{i['incident_id']}]({i['incident_id']}.md) | {'YES' if i['needs_human_review'] else 'no'} | "
                 f"{'n/a' if pm is None else f'{pm:.3f}'} | "
                 f"{_tax_label(T.VECTORS, p['vector']) if p else '—'} | "
                 f"{_tax_label(T.OBJECTIVES, p['objective']) if p else '—'} | "
                 f"{_cell(', '.join(_tax_label(T.MECHANICS, m) for m in p['mechanics'])) if p else '—'} |")
    return "\n".join(L) + "\n"


def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")
