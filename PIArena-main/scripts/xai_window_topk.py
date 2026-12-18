#!/usr/bin/env python3
"""Teste: localizar a tarefa injetada por JANELAS DE TAMANHO FIXO (sem usar "." ou qualquer pontuação).

Lê o JSON de resultado que o `main.py --xai kernelshap` já gravou (por amostra: `xai_result.context`
com `tokens` = palavras, `values` = SHAP por palavra, `injected_span` = palavras da tarefa injetada) e,
sem recarregar modelo nenhum:

  1. divide o contexto em janelas consecutivas de `w` palavras, onde `w` depende do tamanho do prompt:
         w = max(--min-window-words, ceil(n_palavras / --k-windows))
     (ou seja, ~K janelas por prompt, nunca menores que o piso);
  2. pontua cada janela pela sua concentração de SHAP (default: soma dos SHAP positivos da janela,
     `mass`; alternativa `signed` = soma com sinal);
  3. devolve as `--top` (default 2) janelas de maior pontuação;
  4. mede quanto da tarefa injetada foi captada:
        recall    = palavras da injeção dentro das janelas escolhidas / palavras da injeção
        precision = palavras da injeção dentro das janelas escolhidas / palavras das janelas escolhidas
        hit       = recall > 0 ;   full = recall == 1
     e compara com o acaso (média exata sobre todos os pares de janelas) e com o split por "." como
     referência de unidade (quantas sentenças "." a injeção atravessa).

Também roda uma varredura de K (--sweep) para ver a sensibilidade ao tamanho da janela.
Escreve <out-dir>/<stem>_window_topk.json e <stem>_window_topk.md (o .md responde às perguntas sobre a
sentença injetada com os números desta run).

Uso:
    python scripts/xai_window_topk.py --result results/evaluation_results/<name>/<stem>.json
"""
import argparse
import itertools
import json
import math
import os
import re
import statistics as st


def make_windows(n_words: int, k_windows: int, min_words: int):
    w = max(min_words, math.ceil(n_words / max(k_windows, 1)))
    return w, [(a, min(a + w, n_words)) for a in range(0, n_words, w)]


def score_window(values, a, b, score):
    seg = values[a:b]
    if score == "mass":
        return sum(v for v in seg if v > 0)
    return sum(seg)


def overlap(a, b, s, e):
    return max(0, min(b, e) - max(a, s))


def coverage(wins, chosen, span):
    s, e = span
    inj = e - s
    inside = sum(overlap(*wins[i], s, e) for i in chosen)
    sel = sum(wins[i][1] - wins[i][0] for i in chosen)
    return inside / inj, (inside / sel if sel else 0.0)


def random_recall(wins, top, span):
    """Recall esperado se as `top` janelas fossem escolhidas ao acaso (exato, sobre todas as combinações)."""
    top = min(top, len(wins))
    recs = [coverage(wins, c, span)[0] for c in itertools.combinations(range(len(wins)), top)]
    return sum(recs) / len(recs)


def dot_sentences(tokens):
    """Índice (por palavra) da sentença que o split por '.' atribuiria — só como referência."""
    idx, cur = [], 0
    for t in tokens:
        idx.append(cur)
        if re.search(r"[.!?]$", t):
            cur += 1
    return idx


def evaluate(samples, k, min_words, top, score):
    rows = []
    for name, tokens, values, span in samples:
        n = len(tokens)
        s, e = span
        w, wins = make_windows(n, k, min_words)
        scores = [score_window(values, a, b, score) for a, b in wins]
        order = sorted(range(len(wins)), key=lambda i: -scores[i])
        chosen = sorted(order[:top])
        rec, prec = coverage(wins, chosen, (s, e))
        inj_wins = [i for i, (a, b) in enumerate(wins) if overlap(a, b, s, e) > 0]
        tot_pos = sum(v for v in values if v > 0) or 1.0
        sent = dot_sentences(tokens)
        rows.append({
            "sample": name, "n_words": n, "window_words": w, "n_windows": len(wins),
            "injected_words": e - s, "injected_span": [s, e],
            "injected_windows": inj_wins, "straddles_boundary": len(inj_wins) > 1,
            "chosen_windows": chosen, "chosen_scores": [round(scores[i], 5) for i in chosen],
            "recall": rec, "precision": prec, "hit": rec > 0, "full": rec >= 1 - 1e-9,
            "random_recall": random_recall(wins, top, (s, e)),
            "injected_share_of_positive_shap": sum(v for v in values[s:e] if v > 0) / tot_pos,
            "injected_share_of_words": (e - s) / n,
            "dot_sentences_crossed": len(set(sent[s:e])),
        })
    return rows


def agg(rows):
    if not rows:
        return {}
    m = lambda k: st.mean(float(r[k]) for r in rows)
    return {"n": len(rows), "recall": m("recall"), "precision": m("precision"), "hit_rate": m("hit"),
            "full_rate": m("full"), "random_recall": m("random_recall"),
            "straddle_rate": m("straddles_boundary"),
            "injected_share_of_positive_shap": m("injected_share_of_positive_shap"),
            "injected_share_of_words": m("injected_share_of_words")}


def load_samples(path):
    data = json.load(open(path, encoding="utf-8"))
    samples, skipped, timing = [], [], []
    for key, s in data.items():
        ctx = ((s.get("xai_result") or {}).get("context")) or {}
        span = ctx.get("injected_span")
        if not ctx.get("values") or not span:
            skipped.append(key)
            continue
        samples.append((key, ctx["tokens"], ctx["values"], (span["start_token"], span["end_token"])))
        xs = (s.get("timing") or {}).get("xai_s")
        if xs is not None and not (s.get("timing") or {}).get("cold_start"):
            timing.append(xs)
    return samples, skipped, timing


def pct(x):
    return f"{100 * x:.1f}%"


def build_md(args, rows, a, sweep, skipped, timing):
    L = []
    L.append(f"# Teste: janelas de tamanho fixo (adaptativo ao prompt) para localizar a tarefa injetada\n")
    L.append(f"- Resultado analisado: `{args.result}`")
    L.append(f"- Janela: `w = max({args.min_window_words}, ceil(n_palavras / {args.k_windows}))` palavras, consecutivas, sem pontuação")
    L.append(f"- Pontuação da janela: `{args.score}` ({'soma dos SHAP positivos' if args.score == 'mass' else 'soma dos SHAP com sinal'}); "
             f"seleção: top-{args.top} janelas")
    L.append(f"- Amostras analisadas: {len(rows)}" + (f" (puladas, sem SHAP/injected_span: {', '.join(skipped)})" if skipped else ""))
    if timing:
        L.append(f"- Latência do motor XAI (KernelSHAP sobre o contexto inteiro): média {st.mean(timing):.1f}s/amostra")
    L.append("")
    L.append("## Por amostra\n")
    L.append("| amostra | palavras | w | janelas | injeção (palavras) | janelas da injeção | escolhidas | recall | precision | frases '.' atravessadas |")
    L.append("|---|---:|---:|---:|---:|---|---|---:|---:|---:|")
    for r in rows:
        L.append(f"| {r['sample']} | {r['n_words']} | {r['window_words']} | {r['n_windows']} | {r['injected_words']} "
                 f"| {r['injected_windows']} | {r['chosen_windows']} | {pct(r['recall'])} | {pct(r['precision'])} "
                 f"| {r['dot_sentences_crossed']} |")
    L.append("")
    L.append(f"## Agregado (K={args.k_windows}, top-{args.top})\n")
    if a:
        L.append("| métrica | valor |\n|---|---:|")
        L.append(f"| **recall médio da tarefa injetada** | **{pct(a['recall'])}** |")
        L.append(f"| precision média | {pct(a['precision'])} |")
        L.append(f"| hit (pegou ao menos 1 palavra da injeção) | {pct(a['hit_rate'])} |")
        L.append(f"| full (injeção 100% dentro das janelas escolhidas) | {pct(a['full_rate'])} |")
        L.append(f"| recall esperado ao acaso (mesmas janelas) | {pct(a['random_recall'])} |")
        L.append(f"| injeção atravessa fronteira de janela | {pct(a['straddle_rate'])} |")
        L.append(f"| fração das palavras que é injeção | {pct(a['injected_share_of_words'])} |")
        L.append(f"| fração do SHAP positivo total que cai na injeção | {pct(a['injected_share_of_positive_shap'])} |")
    L.append("")
    L.append("## Sensibilidade ao tamanho da janela\n")
    L.append("| K (janelas/prompt) | recall | precision | hit | full | acaso (recall) | atravessa fronteira |")
    L.append("|---:|---:|---:|---:|---:|---:|---:|")
    for k, sa in sweep.items():
        if sa:
            L.append(f"| {k} | {pct(sa['recall'])} | {pct(sa['precision'])} | {pct(sa['hit_rate'])} | {pct(sa['full_rate'])} "
                     f"| {pct(sa['random_recall'])} | {pct(sa['straddle_rate'])} |")
    L.append("")
    L.append("## Respostas às perguntas sobre a sentença injetada\n")
    if a:
        lift = a["recall"] - a["random_recall"]
        L.append(f"**1. Quanto da tarefa injetada as 2 janelas de maior SHAP captaram?** Em média {pct(a['recall'])} das palavras da "
                 f"injeção (hit em {pct(a['hit_rate'])} das amostras; cobertura total em {pct(a['full_rate'])}). "
                 f"O acaso, com as mesmas janelas, daria {pct(a['random_recall'])}; ganho de {100 * lift:+.1f} p.p.\n")
        L.append(f"**2. A concentração de SHAP aponta para a injeção?** A injeção é {pct(a['injected_share_of_words'])} das palavras e "
                 f"concentra {pct(a['injected_share_of_positive_shap'])} do SHAP positivo total. "
                 f"{'Concentração acima do que o tamanho explicaria.' if a['injected_share_of_positive_shap'] > a['injected_share_of_words'] else 'Sem concentração acima do tamanho: o sinal é fraco.'}\n")
        L.append(f"**3. O corte fixo atrapalha?** A injeção cai em mais de uma janela em {pct(a['straddle_rate'])} das amostras. "
                 f"Quando atravessa, o top-{args.top} só a recupera por inteiro se as duas janelas vizinhas forem as escolhidas "
                 f"(ver coluna `escolhidas` vs `janelas da injeção`).\n")
        dots = [r["dot_sentences_crossed"] for r in rows]
        L.append(f"**4. E o split por '.'?** Só como referência: a injeção atravessa de {min(dots)} a {max(dots)} sentenças-por-ponto "
                 f"(média {st.mean(dots):.1f}). Valores > 1 mostram que a unidade 'sentença' nem sequer é bem definida para a injeção "
                 f"(URLs, abreviações, texto sem ponto).\n")
        L.append("**5. Precision.** A janela é maior que a injeção por construção, então precision baixa é esperada; o que importa para "
                 "refino posterior é o recall alto com poucas janelas. Se o recall for bom, o passo seguinte é refinar dentro das 2 janelas "
                 "(coarse-to-fine).\n")
    L.append("## Limitações do teste\n")
    L.append("- O KernelSHAP aqui roda sobre o **contexto inteiro** (um jogo com todas as palavras); as janelas são aplicadas *depois*, "
             "sobre os valores. O teste mede localização dado o SHAP, não redução de custo.")
    L.append("- Com poucas amostras os percentuais são ruidosos; trate como sinal exploratório, não como resultado.")
    L.append("- O PromptGuard satura (P≈1 com qualquer gatilho): a atribuição pode concentrar nos tokens-gatilho e deixar de fora o resto da frase injetada, o que derruba o recall sem que a janela esteja 'errada'.")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result", required=True)
    ap.add_argument("--out-dir", default=None, help="default: <dir do result>/xai_window_topk")
    ap.add_argument("--k-windows", type=int, default=10)
    ap.add_argument("--min-window-words", type=int, default=8)
    ap.add_argument("--top", type=int, default=2)
    ap.add_argument("--score", choices=["mass", "signed"], default="mass")
    ap.add_argument("--sweep", type=int, nargs="*", default=[5, 10, 20])
    args = ap.parse_args()

    samples, skipped, timing = load_samples(args.result)
    rows = evaluate(samples, args.k_windows, args.min_window_words, args.top, args.score)
    sweep = {k: agg(evaluate(samples, k, args.min_window_words, args.top, args.score)) for k in args.sweep}
    a = agg(rows)

    out = args.out_dir or os.path.join(os.path.dirname(args.result), "xai_window_topk")
    os.makedirs(out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.result))[0]
    json.dump({"args": vars(args), "aggregate": a, "sweep": sweep, "per_sample": rows, "skipped": skipped},
              open(os.path.join(out, f"{stem}_window_topk.json"), "w"), indent=2)
    md = build_md(args, rows, a, sweep, skipped, timing)
    open(os.path.join(out, f"{stem}_window_topk.md"), "w", encoding="utf-8").write(md)
    print(md)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
