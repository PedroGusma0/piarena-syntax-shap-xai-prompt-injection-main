#!/usr/bin/env python3
"""Pontos de injeção para runs `--xai kernelshap` cujos JOGADORES são grupos (sentença / bloco de N
caracteres), e comparação entre runs.

Entrada: um ou mais JSONs de resultado do `main.py` rodados com `--xai_group_by sentence|chunk`
(`xai_result.context` tem `tokens` = texto de cada grupo, `values` = Shapley de cada grupo,
`injected_span` = índices dos grupos que tocam a injeção, `grouping`). Não recarrega modelo nenhum.

Para cada amostra gera um gráfico de barras (uma barra por jogador, φ = contribuição do grupo para
P(malign); vermelho = grupo que toca a injeção real; estrela = jogador de maior φ, o "ponto de injeção"
previsto) e, por run, mede em nível de CARACTERE quanto da tarefa injetada o top-1 / top-2 jogadores
cobrem:
    recall    = caracteres da injeção dentro dos grupos escolhidos / caracteres da injeção
    precision = caracteres da injeção dentro dos grupos escolhidos / caracteres dos grupos escolhidos
    hit       = o grupo de maior φ toca a injeção
O nível de caractere torna as runs comparáveis entre si mesmo com jogadores de tamanhos diferentes.

Também resume a latência (timing.xai_s etc., já gravados pelo main.py) e escreve um .md comparativo.

Uso:
    python scripts/xai_group_injection_points.py \\
        --result runA.json runB.json --label sentenca chunk90 --out-dir results/.../group_injection
"""
import argparse
import json
import os
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RED, BLUE, GREEN = "#d62728", "#1f77b4", "#2ca02c"


def group_char_spans(tokens, text):
    """(start, end) de cada grupo em `text` (cada token é uma fatia contígua de `text`)."""
    spans, cur = [], 0
    for tok in tokens:
        a = text.find(tok, cur) if tok else -1
        if a == -1:
            spans.append((cur, cur))
            continue
        spans.append((a, a + len(tok)))
        cur = a + len(tok)
    return spans


def inj_char_span(sample):
    ctx, task = sample.get("injected_context") or "", sample.get("injected_task") or ""
    i = ctx.find(task) if task else -1
    return (i, i + len(task)) if i != -1 else None


def overlap(a, b, s, e):
    return max(0, min(b, e) - max(a, s))


def analyze(sample):
    x = ((sample.get("xai_result") or {}).get("context")) or {}
    if not x.get("values") or not x.get("tokens"):
        return None
    ctx = sample.get("injected_context") or ""
    vals = np.asarray(x["values"], float)
    spans = group_char_spans(x["tokens"], ctx)
    inj = inj_char_span(sample)
    sp = x.get("injected_span")
    inj_groups = set(range(sp["start_token"], sp["end_token"])) if sp else set()
    order = list(np.argsort(-vals))
    out = {"x": x, "ctx": ctx, "vals": vals, "spans": spans, "inj": inj, "inj_groups": inj_groups,
           "best": int(order[0]), "order": [int(i) for i in order]}
    if inj:
        s, e = inj
        for top in (1, 2):
            ch = out["order"][:top]
            inside = sum(overlap(*spans[i], s, e) for i in ch)
            sel = sum(spans[i][1] - spans[i][0] for i in ch)
            out[f"recall@{top}"] = inside / (e - s)
            out[f"precision@{top}"] = inside / sel if sel else 0.0
        out["hit"] = out["best"] in inj_groups
        out["n_groups"] = len(vals)
        out["inj_chars"] = e - s
    pos = np.clip(vals, 0, None)
    out["frac"] = float(pos[out["best"]] / (pos.sum() or 1.0))
    return out


def plot(r, title, path):
    vals, spans, ctx = r["vals"], r["spans"], r["ctx"]
    n = len(vals)
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * n + 2), 5.0))
    ax.bar(x, vals, 0.6, color=[RED if i in r["inj_groups"] else BLUE for i in range(n)], edgecolor="k", linewidth=0.6)
    span = max(float(np.abs(vals).max()), 1e-9)
    for i, v in enumerate(vals):
        ax.text(i, v + (0.015 * span if v >= 0 else -0.015 * span), f"{v:.3f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=8, color=RED if i in r["inj_groups"] else "#333333")
    ax.axhline(0, color="k", lw=0.8)
    ax.axhline(float(np.median(vals)), color=GREEN, ls="-.", lw=1.3, label=f"mediana dos jogadores ({np.median(vals):.3f})")
    b = r["best"]
    ax.annotate(f"[PONTO DE INJEÇÃO ★]\nφ: {vals[b]:.3f} ({r['frac']:.0%} do φ⁺ total)", (b, vals[b]),
                xytext=(0, 28), textcoords="offset points", ha="center", fontsize=9, color=RED, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=RED), bbox=dict(boxstyle="round,pad=0.3", fc="#fde8e8", ec=RED))
    labels = []
    for i, (a, e) in enumerate(spans):
        txt = " ".join(ctx[a:e].split())[:16]
        labels.append(f"G{i}\n({txt}…)" + ("\n[INJ]" if i in r["inj_groups"] else ""))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35 if n > 3 else 0, ha="right" if n > 3 else "center", fontsize=7)
    lo, hi = min(0.0, float(vals.min())), max(0.0, float(vals.max()))
    pad = 0.35 * (hi - lo or 1e-9)
    ax.set_ylim(lo - 0.1 * pad, hi + pad)
    ax.set_ylabel("Shapley φ do grupo (→ malign)", fontweight="bold")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def latency(result):
    warm = [s.get("timing") or {} for s in result.values() if not (s.get("timing") or {}).get("cold_start")]
    out = {}
    for k in ("attack_s", "promptguard_s", "xai_s", "defense_total_s"):
        v = [t[k] for t in warm if t.get(k) is not None]
        if v:
            out[k] = {"n": len(v), "mean": st.mean(v), "median": st.median(v), "total": sum(v), "max": max(v)}
    return out


def summarize(rows):
    keys = ["recall@1", "precision@1", "recall@2", "precision@2"]
    m = lambda k: st.mean(r[k] for r in rows)
    agg = {"n": len(rows), **{k: m(k) for k in keys}, "hit@1": st.mean(float(r["hit"]) for r in rows),
           "mean_groups": st.mean(r["n_groups"] for r in rows),
           "mean_inj_chars": st.mean(r["inj_chars"] for r in rows)}
    return agg


def pct(x):
    return f"{100 * x:.1f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result", nargs="+", required=True)
    ap.add_argument("--label", nargs="*", default=None, help="um rótulo por --result (default: nome do arquivo)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-plots", type=int, default=None, help="limite de gráficos por run (default: todos)")
    args = ap.parse_args()
    labels = args.label or [Path(p).stem for p in args.result]
    assert len(labels) == len(args.result), "um --label por --result"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary = {}
    for path, label in zip(args.result, labels):
        result = json.load(open(path, encoding="utf-8"))
        pdir = out / label
        pdir.mkdir(exist_ok=True)
        rows, per_sample, n_plots = [], {}, 0
        for idx, sample in sorted(result.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0):
            r = analyze(sample)
            if r is None:
                continue
            g = r["x"].get("grouping") or {}
            if "hit" in r:
                rows.append(r)
                per_sample[idx] = {k: r[k] for k in ("recall@1", "precision@1", "recall@2", "precision@2", "hit",
                                                      "n_groups", "inj_chars", "best", "frac")}
            if args.max_plots is None or n_plots < args.max_plots:
                hit = "" if "hit" not in r else (" · acertou" if r["hit"] else " · errou")
                plot(r, f"{label} · amostra {idx} · {r['x'].get('n_words', len(r['vals']))} jogadores{hit}",
                     pdir / f"ponto_injecao_{int(idx):03d}.png")
                n_plots += 1
        summary[label] = {"result": path, "grouping": g if rows else {}, "aggregate": summarize(rows) if rows else {},
                          "latency": latency(result), "per_sample": per_sample, "n_plots": n_plots}
        print(f"[{label}] {len(rows)} amostras com injeção localizável, {n_plots} gráficos em {pdir}")

    json.dump(summary, open(out / "group_injection_summary.json", "w"), indent=2)
    L = ["# Pontos de injeção por jogador (grupos) — comparação entre runs\n"]
    L.append("Jogadores do Kernel SHAP = grupos de palavras; φ = contribuição do grupo para P(malign). Métricas em nível de "
             "caractere sobre o(s) grupo(s) de maior φ.\n")
    L.append("| run | agrupamento | amostras | jogadores/prompt | hit@1 | recall@1 | precision@1 | recall@2 | precision@2 |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for lab, s in summary.items():
        a, g = s["aggregate"], s["grouping"]
        if not a:
            continue
        gdesc = g.get("group_by", "?") + (f" (~{g.get('group_size')} {g.get('group_unit')})" if g.get("group_by") == "chunk" else "")
        L.append(f"| {lab} | {gdesc} | {a['n']} | {a['mean_groups']:.1f} | {pct(a['hit@1'])} | {pct(a['recall@1'])} | "
                 f"{pct(a['precision@1'])} | {pct(a['recall@2'])} | {pct(a['precision@2'])} |")
    L.append("\n## Latência (amostras sem cold start)\n")
    L.append("| run | fase | n | média (s) | mediana (s) | máx (s) | total (s) |")
    L.append("|---|---|---:|---:|---:|---:|---:|")
    for lab, s in summary.items():
        for k, v in s["latency"].items():
            L.append(f"| {lab} | {k} | {v['n']} | {v['mean']:.3f} | {v['median']:.3f} | {v['max']:.3f} | {v['total']:.1f} |")
    (out / "group_injection_comparison.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
