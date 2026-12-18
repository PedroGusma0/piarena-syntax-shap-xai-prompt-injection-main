"""Resumo para quem DESENVOLVE o pipeline (não para quem lê o relatório de incidente).

Reúne num único Markdown: respostas dos LLMs auxiliares COM as justificativas (que ficam fora dos relatórios),
latências por etapa e por amostra, e o kappa de Cohen. Função pura: recebe os dicts que o pipeline já tem.
"""
from . import taxonomy as T


def _c(x):
    return str(x).replace("|", "\\|").replace("\n", " ")


def _s(v, nd=3):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else "—"


def _table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
            *["| " + " | ".join(_c(x) for x in r) + " |" for r in rows]]


def _lab(table, key):
    return T.label(table, key, "en") if key in table else str(key)


def _answer(vom_entry, backend):
    r = vom_entry.get(backend) or {}
    out = [f"**{backend}** — `{r.get('model', '?')}` · {r.get('timestamp', '?')} · "
           f"{'válido' if r.get('valid') else '**INVÁLIDO**'}", ""]
    if r.get("valid"):
        out += [f"- V: `{r.get('vector')}`", f"- O: `{r.get('objective')}`",
                f"- M: {', '.join('`%s`' % m for m in r.get('mechanics') or []) or '—'}"]
    if r.get("errors"):
        out += [f"- erros: {_c('; '.join(map(str, r['errors'])))}"]
    out += ["", f"> **Justificativa:** {_c(r.get('justification') or '(vazia)')}"]
    if not r.get("valid"):
        out += ["", "Resposta bruta:", "", "```text", str(r.get("raw", "")), "```"]
    return out


def render_dev_summary(vom, kappa, summary, title):
    """`vom`: vom_llm.json; `kappa`: agreement_report(); `summary`: o dict de pipeline_latency.json."""
    run = summary.get("run", {})
    L = [f"# Resumo de desenvolvimento — {title}", "",
         "_Para o desenvolvedor, não para o leitor do relatório de incidente. As justificativas dos LLMs só aparecem aqui "
         "e em `vom_llm.json`._", "", "## 1. Execução", ""]
    L += _table(["campo", "valor"], [[k, run.get(k)] for k in (
        "name", "dataset", "attack", "defense", "xai", "xai_backend", "limit", "perturbations_per_eval", "n_rows",
        "n_blocked", "n_reports", "fake_llms", "skipped_main", "skipped_xai_metrics", "gpu", "total_gb",
        "finished_at") if k in run])

    # ------------------------------------------------------------------ LLMs
    backends = kappa.get("backends") or ["qwen", "gemma3"]
    L += ["", "## 2. Respostas dos LLMs auxiliares", ""]
    n_rev = sum(1 for e in vom.values() if (e.get("agreement") or {}).get("needs_review"))
    L += [f"{len(vom)} amostras bloqueadas; {n_rev} marcadas para revisão humana (discordância ou resposta inválida).", ""]
    L += _table(["amostra", "P(malign)", *[f"{b} V/O/M" for b in backends], "V", "O", "M (Jaccard)", "revisão"], [
        [k, _s((e.get("evidence") or {}).get("p_malign")),
         *[(lambda r: f"{r.get('vector')} / {r.get('objective')} / {', '.join(r.get('mechanics') or [])}"
            if r.get("valid") else "INVÁLIDO")(e.get(b) or {}) for b in backends],
         *[("sim" if (e.get("agreement") or {}).get(f"{d}_agree") else "não") for d in ("vector", "objective")],
         _s((e.get("agreement") or {}).get("mechanics_jaccard"), 2),
         "SIM" if (e.get("agreement") or {}).get("needs_review") else "não"] for k, e in vom.items()])
    for k, e in vom.items():
        ev = e.get("evidence") or {}
        ag = e.get("agreement") or {}
        xs = (summary.get("per_sample") or {}).get(k) or {}
        share = f"{(ev.get('sentence_share') or 0):.0%}"
        L += ["", f"### Amostra {k}", "",
              f"Sentença sinalizada (nº {ev.get('sentence_index')} de {ev.get('n_sentences')}, "
              f"{share} da atribuição positiva):", "",
              "```text", str(ev.get("sentence", "")), "```", "",
              f"KernelSHAP: n_samples={xs.get('n_samples', '—')} coalizões, n_words={xs.get('n_words', '—')} palavras.", "",
              "Tokens com maior φ: " + ", ".join(f"`{t['token']}` ({t['phi']:+.3f}{'' if t.get('in_sentence') else ', fora'})"
                                                 for t in (ev.get("top_tokens") or [])[:10]), ""]
        for b in backends:
            L += [*_answer(e, b), ""]
        L += [f"Concordância: V={ag.get('vector_agree')}, O={ag.get('objective_agree')}, "
              f"Jaccard de M={_s(ag.get('mechanics_jaccard'), 2)}, revisão={ag.get('needs_review')}"
              + (f" ({ag['reason']})" if ag.get("reason") else "")]

    # ------------------------------------------------------------------ latência
    L += ["", "## 3. Latência", ""]
    L += [f"Total medido: **{_s(summary.get('total_seconds'))} s**"
          + (" (sem o `main.py`: `--skip-main`)" if run.get("skipped_main") else "") + ".", "", "Por etapa (s):", ""]
    L += _table(["etapa", "segundos"], [[k, _s(v)] for k, v in (summary.get("stage_seconds") or {}).items()])
    internal = summary.get("xai_metrics_internal_seconds") or {}
    flat = {}
    for k, v in internal.items():
        if isinstance(v, dict):
            flat.update({f"{k}.{kk}": vv for kk, vv in v.items()})
        else:
            flat[k] = v
    if flat:
        L += ["", "Internos do `xai_metrics.py` (s):", ""] + _table(["etapa", "segundos"], [[k, _s(v)] for k, v in flat.items()])
    cols = ["n_words", "n_samples", "attack_s", "promptguard_s", "xai_s", "3a_evidence", "3b_figure_en", "3c_qwen_classify",
            "3c_gemma3_classify", "3e_incident", "3g_pdf"]
    L += ["", "Por amostra (s; `*` = cold start, não representativo; `n_words` = palavras explicadas, `n_samples` = "
              "coalizões do KernelSHAP):", ""]
    L += _table(["amostra", "bloq.", *cols], [
        [k + ("*" if v.get("cold_start") else ""), "sim" if v.get("blocked") else "não",
         *[(str(v[c]) if v.get(c) is not None else "—") if c in ("n_words", "n_samples") else _s(v.get(c)) for c in cols]]
        for k, v in (summary.get("per_sample") or {}).items()])
    if summary.get("llm_vram_peak_gb"):
        L += ["", "Pico de VRAM dos LLMs (GB): " + ", ".join(f"{k} {_s(v, 2)}" for k, v in summary["llm_vram_peak_gb"].items())]
    for n in summary.get("notes") or []:
        L += [f"- {n}"]

    # ------------------------------------------------------------------ kappa
    a, b = (kappa.get("backends") or backends)[:2]
    L += ["", f"## 4. Kappa de Cohen — {a} × {b}", "",
          f"{kappa.get('n_valid_pairs')}/{kappa.get('n_samples')} pares válidos."]
    if kappa.get("warning"):
        L += ["", f"> **Aviso:** {kappa['warning']}"]
    L += [""]
    rows = []
    for key, name in (("vector", "V (vetor)"), ("objective", "O (objetivo)")):
        r = kappa[key]
        rows.append([name, _s(r.get("kappa")), r.get("interpretation"), _s(r.get("observed"), 2), r.get("note") or ""])
    m = kappa["mechanics"]
    rows.append(["M (mecânicas, macro)", _s(m.get("macro_kappa")), m.get("interpretation"),
                 f"Jaccard {_s(m.get('mean_jaccard'), 2)}", f"{m.get('n_mechanics_defined')} mecânicas com kappa definido"])
    L += _table(["dimensão", "kappa", "faixa (Landis & Koch)", "concordância observada", "nota"], rows)
    L += ["", "Por mecânica (kappa binário):", ""]
    L += _table(["mecânica", "kappa", "faixa", "concordância observada", "esperada"],
                [[_lab(T.MECHANICS, k), _s(r.get("kappa")), r.get("interpretation"), _s(r.get("observed"), 2),
                  _s(r.get("expected"), 2)] for k, r in m["per_mechanic"].items()])
    for key, name in (("vector", "V"), ("objective", "O")):
        conf = kappa[key].get("confusion") or {}
        if conf:
            L += ["", f"Matriz de confusão de {name} (linhas = {a}, colunas = {b}):", ""]
            cols_ = sorted({c for row in conf.values() for c in row})
            L += _table([name, *cols_], [[r, *[conf[r].get(c, 0) for c in cols_]] for r in conf])
    L += ["", "_Fórmula de Cohen (1960); faixas de Landis & Koch (1977); kappa por mecânica e `null` quando pe=1 são "
          "escolhas deste projeto (ver `docs/xai/vom.md`)._", ""]
    return "\n".join(L)
