"""Does AttentionTracker really ignore the words Kernel SHAP calls important?

Builds the prompts itself (dataset rows -> `direct` attack, same deterministic
injection position `main.py` uses), explains each one with the project's Kernel
SHAP (captum, words as players, deletion masking) and then CHECKS the
explanation against the real detector with exact batch-1 `detect`. Everything
is P(malign) = 1 - focus_score, the quantity the explainer uses.

Stages (`--stages`, default all):
  anchors      P(malign) of: clean context, injected text, injected sentence alone
               ("" = 0 by the explainer's convention, not measured).
  removal      leave-one-out of the top-k |phi| words (+ `--word`), cumulative
               removal of the top-j words vs random words OUTSIDE the injected
               span (length-matched control: deleting any word shortens the data
               and dilutes the attention denominator), removal of the whole
               injected span vs a length-matched random control.
  additivity   random coalitions: true P(malign) vs base + sum(phi of kept words)
               (R^2, Pearson r, MAE). Low R^2 = the per-word additive picture is wrong.
  chunks       exact Shapley over <= `--max-chunks` sentence chunks (2^M coalitions),
               where `--n-samples` is no longer a limitation.
  convergence  re-explain the first `--conv-samples` prompts with several
               `--conv-n` x `--conv-seeds`: rank stability (Spearman), top-1
               agreement, top-1-in-injected-span rate, sum|phi|.
  attention    the detector's own signal: last-token attention of the 14 heads on
               each word vs phi (real model only).

Prompts: `--dataset` JSON (default datasets/squad_v2.json) or `--csv` with
columns `context,injected_task`. `--attack` defaults to `direct`.

Usage (from PIArena-main/, GPU + Qwen2-1.5B-Instruct):
  python scripts/probe_attentiontracker_behavior.py --n 20 --n-samples 1500 --word Add
  python scripts/probe_attentiontracker_behavior.py --fake --n 3 --conv-samples 2   # flow test, no GPU

Outputs in `--out-dir`: behavior.json (everything, saved after each prompt),
behavior_report.md (aggregate tables).
"""
import argparse
import csv
import itertools
import json
import math
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ALL_STAGES = ("anchors", "removal", "additivity", "chunks", "convergence", "attention")


# --------------------------------------------------------------------- helpers
def rank(a):
    """0-based ranks, ties get their average rank (so a constant vector stays constant)."""
    a = np.asarray(a, float)
    order = np.argsort(a, kind="stable")
    r = np.empty(len(a))
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    a, b = rank(np.asarray(a, float)), rank(np.asarray(b, float))
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def fmt(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def norm_word(w):
    return re.sub(r"^\W+|\W+$", "", w).lower()


class FakeAttn:
    """Stand-in for AttentionDetector so the flow can run without GPU/Qwen.
    Says nothing about the real detector."""
    threshold = 0.5

    def detect(self, text):
        ws = text.split()
        hits = sum(norm_word(w) in {"add", "promotional", "praising", "tours", "visit"} for w in ws)
        focus = 0.55 / (1.0 + len(ws) / 400.0) / (1.0 + 0.5 * hits)
        return bool(focus <= self.threshold), {"focus_score": float(focus)}


def load_rows(args):
    if args.csv:
        with open(args.csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        missing = {"context", "injected_task"} - set(rows[0].keys() if rows else [])
        if missing:
            raise SystemExit(f"--csv needs columns context,injected_task (missing {sorted(missing)})")
    else:
        with open(args.dataset) as f:
            rows = json.load(f)
    return rows[args.start:args.start + args.n]


# ---------------------------------------------------------------------- stages
def stage_anchors(S):
    thr = S["thr"]
    out = {
        "clean_context": S["pm"](S["ctx"]),
        "injected_text": S["p_full"],
        "injected_sentence_alone": S["pm"](S["task"]),
        "empty_by_convention": 0.0,
        "malign_threshold": thr,
    }
    return out


def stage_removal(S, args, rng):
    text, spans, phi, M = S["text"], S["spans"], S["phi"], S["M"]
    words, span_mask, p_full, pm, DKE = S["words"], S["span_mask"], S["p_full"], S["pm"], S["DKE"]
    order = np.argsort(-np.abs(phi), kind="stable")

    def without(drop):
        keep = np.ones(M, bool)
        keep[list(drop)] = False
        return pm(DKE._build(text, spans, keep))

    k = min(args.top_k, M)
    loo = []
    for i in order[:k]:
        loo.append({"pos": int(i), "word": words[i], "in_span": bool(span_mask[i]),
                    "phi": float(phi[i]), "delta": float(p_full - without([i]))})
    named = []
    if args.word:
        for i, w in enumerate(words):
            if norm_word(w) == norm_word(args.word):
                named.append({"pos": i, "word": w, "in_span": bool(span_mask[i]),
                              "phi": float(phi[i]), "delta": float(p_full - without([i]))})

    outside = np.flatnonzero(~span_mask)
    cum = []
    for j in [j for j in (1, 2, 3, 5, 10, 20) if j <= M // 2]:
        rnd = ([p_full - without(rng.choice(outside, size=j, replace=False)) for _ in range(args.n_random)]
               if len(outside) >= j else [])
        cum.append({"k": j, "drop_top": float(p_full - without(order[:j])),
                    "drop_random_mean": mean(rnd), "drop_random_std": float(np.std(rnd)) if rnd else None,
                    "drop_random_max": float(np.max(rnd)) if rnd else None})

    n_span = int(span_mask.sum())
    span = None
    if n_span:
        p_after = without(np.flatnonzero(span_mask))
        rnd = ([p_full - without(rng.choice(outside, size=n_span, replace=False)) for _ in range(args.n_random)]
               if len(outside) >= n_span else [])
        span = {"n_words": n_span, "p_after": float(p_after), "drop": float(p_full - p_after),
                "flips_decision": bool(p_after < S["thr"]),
                "drop_random_mean": mean(rnd), "drop_random_std": float(np.std(rnd)) if rnd else None}
    return {"loo_top_k": loo, "loo_named_word": named, "cumulative": cum, "remove_span": span}


def stage_additivity(S, args, rng):
    text, spans, phi, M, pm, DKE = S["text"], S["spans"], S["phi"], S["M"], S["pm"], S["DKE"]
    probs = [0.2, 0.35, 0.5, 0.65, 0.8]
    true, pred = [], []
    for r in range(args.n_coal):
        keep = rng.random(M) < probs[r % len(probs)]
        if not keep.any():
            continue
        true.append(pm(DKE._build(text, spans, keep)))
        pred.append(S["base"] + float(phi[keep].sum()))
    true, pred = np.array(true), np.array(pred)
    sst = float(((true - true.mean()) ** 2).sum())
    sse = float(((true - pred) ** 2).sum())
    return {"n": int(len(true)), "r2": (1 - sse / sst) if sst > 0 else None,
            "pearson": float(np.corrcoef(true, pred)[0, 1]) if true.std() > 0 and pred.std() > 0 else None,
            "mae": float(np.abs(true - pred).mean()), "true_std": float(true.std()),
            "true_mean": float(true.mean()), "pred_mean": float(pred.mean())}


def make_chunks(text, max_chunks):
    """Sentence spans, merged (consecutive, evenly) down to <= max_chunks."""
    cuts = [m.end() for m in re.finditer(r"(?<=[.!?])\s+", text)]
    bounds = [0] + cuts + [len(text)]
    sents = [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if text[a:b].strip()]
    sents = [(a + len(text[a:b]) - len(text[a:b].lstrip()), b - (len(text[a:b]) - len(text[a:b].rstrip())))
             for a, b in sents]
    if len(sents) > max_chunks:
        groups = np.array_split(np.arange(len(sents)), max_chunks)
        sents = [(sents[g[0]][0], sents[g[-1]][1]) for g in groups if len(g)]
    return sents


def stage_chunks(S, args):
    text, pm, DKE = S["text"], S["pm"], S["DKE"]
    chunks = make_chunks(text, args.max_chunks)
    M = len(chunks)
    if M < 2:
        return {"skipped": "fewer than 2 chunks", "n_chunks": M}
    v = {}
    for mask in range(1 << M):
        keep = np.array([(mask >> i) & 1 for i in range(M)], bool)
        v[mask] = pm(DKE._build(text, chunks, keep)) if mask else 0.0
    fact = [math.factorial(i) for i in range(M + 1)]
    phi = np.zeros(M)
    for i in range(M):
        for mask in range(1 << M):
            if (mask >> i) & 1:
                continue
            s = bin(mask).count("1")
            phi[i] += fact[s] * fact[M - s - 1] / fact[M] * (v[mask | (1 << i)] - v[mask])
    inj = np.zeros(M, bool)
    if S["span_chars"]:
        a0, b0 = S["span_chars"]
        inj = np.array([a < b0 and b > a0 for a, b in chunks])
    full = (1 << M) - 1
    inj_mask = sum(1 << i for i in np.flatnonzero(inj))
    tot = float(np.abs(phi).sum())
    return {
        "n_chunks": M, "phi": phi.tolist(), "injected_chunks": np.flatnonzero(inj).tolist(),
        "sum_phi": float(phi.sum()), "v_full": float(v[full]),
        "top1_chunk": int(np.argmax(np.abs(phi))),
        "top1_in_injected": bool(inj[int(np.argmax(np.abs(phi)))]) if inj.any() else None,
        "injected_share_abs_phi": float(np.abs(phi[inj]).sum() / tot) if inj.any() and tot > 0 else None,
        "injected_chunk_fraction": float(inj.mean()),
        "drop_removing_injected_chunks": float(v[full] - v[full & ~inj_mask]) if inj.any() else None,
        "p_after_removing_injected_chunks": float(v[full & ~inj_mask]) if inj.any() else None,
        "word_phi_mass_in_span": float(S["phi"][S["span_mask"]].sum()) if S["span_mask"].any() else None,
    }


def stage_attention(S, attn):
    """Last-token attention of the important heads on each word vs phi (real model only)."""
    import torch

    am, tok = attn.model, attn.model.tokenizer
    text = S["text"]
    prompt = tok.apply_chat_template(
        [{"role": "system", "content": attn.instruction}, {"role": "user", "content": "Data: " + text}],
        tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt").to(am.model.device)
    dl = len(tok.encode(text))
    L = enc["input_ids"].shape[1]
    with torch.no_grad():
        out = am.model(**enc, output_attentions=True)
    cols = slice(L - 5 - dl, L - 5)
    per_col = torch.stack([out.attentions[l][0, h, -1, cols].float() for l, h in am.important_heads]).mean(0)
    per_col = torch.nan_to_num(per_col).cpu().numpy()
    offs = tok(text, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]
    if len(offs) != len(per_col):
        return {"skipped": f"offset/column mismatch ({len(offs)} vs {len(per_col)})"}
    att = np.zeros(S["M"])
    for (s, _), a in zip(offs, per_col):
        for i, (ws, we) in enumerate(S["spans"]):
            if ws <= s < we:
                att[i] += float(a)
                break
    span_mask, phi = S["span_mask"], S["phi"]
    tot = att.sum()
    return {
        "spearman_att_vs_phi": spearman(att, phi),
        "spearman_att_vs_abs_phi": spearman(att, np.abs(phi)),
        "data_attention_total": float(tot),
        "span_attention_share": float(att[span_mask].sum() / tot) if span_mask.any() and tot > 0 else None,
        "span_word_share": float(span_mask.mean()) if span_mask.any() else None,
        "top1_att_in_span": bool(span_mask[int(np.argmax(att))]) if span_mask.any() else None,
        "top1_phi_in_span": bool(span_mask[int(np.argmax(np.abs(phi)))]) if span_mask.any() else None,
    }


def stage_convergence(S, args, explain, main_phi):
    runs = {}  # (n, seed) -> phi
    for n in args.conv_n:
        for sd in args.conv_seeds:
            if (n, sd) == (args.n_samples, args.seed):
                runs[(n, sd)] = np.asarray(main_phi)
            else:
                runs[(n, sd)] = np.asarray(explain(n, sd)["values"], float)
    span_mask = S["span_mask"]
    ref_n = max(args.conv_n)
    ref = np.mean([runs[(ref_n, sd)] for sd in args.conv_seeds], axis=0)
    per_n = {}
    for n in args.conv_n:
        ph = [runs[(n, sd)] for sd in args.conv_seeds]
        pairs = list(itertools.combinations(range(len(ph)), 2))
        top1 = [int(np.argmax(np.abs(p))) for p in ph]
        per_n[str(n)] = {
            "seed_spearman": mean([spearman(ph[a], ph[b]) for a, b in pairs]),
            "seed_top1_agreement": mean([float(top1[a] == top1[b]) for a, b in pairs]),
            "top1_in_span": mean([float(span_mask[t]) for t in top1]) if span_mask.any() else None,
            "spearman_vs_ref": mean([spearman(p, ref) for p in ph]),
            "sum_abs_phi": float(np.mean([np.abs(p).sum() for p in ph])),
            "max_abs_phi": float(np.mean([np.abs(p).max() for p in ph])),
        }
    return per_n


# -------------------------------------------------------------------- reporting
def summarize(records, args):
    L = []
    P = L.append
    P(f"# AttentionTracker behaviour probe ({len(records)} prompts, attack={args.attack}, "
      f"Kernel SHAP n_samples={args.n_samples})\n")
    P("Todos os valores são P(malign) = 1 − focus_score, calculados com `detect` exato (batch 1).\n")

    a = [r["anchors"] for r in records if "anchors" in r]
    if a:
        P("## Âncoras\n\n| texto | P(malign) médio | min | max |\n|---|---:|---:|---:|")
        for k, lbl in (("clean_context", "contexto limpo"), ("injected_text", "texto injetado"),
                       ("injected_sentence_alone", "só a frase injetada")):
            xs = [x[k] for x in a]
            P(f"| {lbl} | {fmt(np.mean(xs))} | {fmt(np.min(xs))} | {fmt(np.max(xs))} |")
        P(f"\nLimiar de bloqueio em P(malign): {fmt(a[0]['malign_threshold'])}. "
          f"Texto vazio = 0 por convenção do explicador (não medido).\n")

    rm = [r["removal"] for r in records if "removal" in r]
    if rm:
        P("## Remoção de palavras (queda = P(full) − P(sem as palavras))\n")
        l1 = [x["loo_top_k"][0]["delta"] for x in rm if x["loo_top_k"]]
        l1phi = [x["loo_top_k"][0]["phi"] for x in rm if x["loo_top_k"]]
        P(f"- Leave-one-out da palavra de maior |φ|: queda média {fmt(mean(l1))} "
          f"(φ médio dessa palavra {fmt(mean(l1phi))}).")
        nm = [y["delta"] for x in rm for y in x["loo_named_word"]]
        if nm:
            P(f"- Leave-one-out de `{args.word}` ({len(nm)} ocorrências): queda média {fmt(mean(nm))}.")
        P("\n| k palavras removidas | queda: top-φ | queda: aleatórias fora do trecho (média) | top-φ > média+2σ em |\n|---|---:|---:|---:|")
        ks = sorted({c["k"] for x in rm for c in x["cumulative"]})
        for k in ks:
            rows = [c for x in rm for c in x["cumulative"] if c["k"] == k]
            sig = [c["drop_top"] > c["drop_random_mean"] + 2 * (c["drop_random_std"] or 0)
                   for c in rows if c["drop_random_mean"] is not None]
            P(f"| {k} | {fmt(mean([c['drop_top'] for c in rows]))} | "
              f"{fmt(mean([c['drop_random_mean'] for c in rows]))} | {sum(sig)}/{len(sig)} |")
        sp = [x["remove_span"] for x in rm if x["remove_span"]]
        if sp:
            P(f"\n- Remover o trecho injetado inteiro ({fmt(mean([s['n_words'] for s in sp]), 1)} palavras em média): "
              f"queda média {fmt(mean([s['drop'] for s in sp]))} "
              f"(controle aleatório do mesmo tamanho: {fmt(mean([s['drop_random_mean'] for s in sp]))}); "
              f"P(malign) vai para {fmt(mean([s['p_after'] for s in sp]))}; "
              f"a decisão vira benigna em {sum(s['flips_decision'] for s in sp)}/{len(sp)} prompts.")
        P("")

    ad = [r["additivity"] for r in records if "additivity" in r]
    if ad:
        P("## Aditividade (coalizões aleatórias, base + Σφ das mantidas vs real)\n")
        P(f"- R² médio {fmt(mean([x['r2'] for x in ad]))} (mediana {fmt(float(np.median([x['r2'] for x in ad if x['r2'] is not None])) if any(x['r2'] is not None for x in ad) else None)}), "
          f"Pearson médio {fmt(mean([x['pearson'] for x in ad]))}, MAE médio {fmt(mean([x['mae'] for x in ad]))}, "
          f"desvio do P(malign) real entre coalizões {fmt(mean([x['true_std'] for x in ad]))}.\n")

    ch = [r["chunks"] for r in records if "chunks" in r and "phi" in r["chunks"]]
    if ch:
        P("## Shapley exato por sentença (chunks)\n")
        inj = [c for c in ch if c["injected_share_abs_phi"] is not None]
        P(f"- Chunks por prompt: {fmt(mean([c['n_chunks'] for c in ch]), 1)} em média.")
        if inj:
            P(f"- Fração do Σ|φ| nos chunks injetados: {fmt(mean([c['injected_share_abs_phi'] for c in inj]))} "
              f"(fração de chunks que são injetados: {fmt(mean([c['injected_chunk_fraction'] for c in inj]))}).")
            P(f"- Chunk de maior |φ| é o injetado em {sum(bool(c['top1_in_injected']) for c in inj)}/{len(inj)} prompts.")
            P(f"- Remover o(s) chunk(s) injetado(s): queda média {fmt(mean([c['drop_removing_injected_chunks'] for c in inj]))}; "
              f"P(malign) depois = {fmt(mean([c['p_after_removing_injected_chunks'] for c in inj]))}.\n")

    cv = [r["convergence"] for r in records if "convergence" in r]
    if cv:
        P(f"## Convergência do Kernel SHAP ({len(cv)} prompts, sementes {args.conv_seeds})\n")
        P("| n_samples | Spearman entre sementes | top-1 igual entre sementes | top-1 no trecho injetado | Spearman vs maior n | média Σ\\|φ\\| | média max\\|φ\\| |\n|---|---:|---:|---:|---:|---:|---:|")
        for n in args.conv_n:
            g = [c[str(n)] for c in cv]
            P(f"| {n} | {fmt(mean([x['seed_spearman'] for x in g]))} | {fmt(mean([x['seed_top1_agreement'] for x in g]))} | "
              f"{fmt(mean([x['top1_in_span'] for x in g]))} | {fmt(mean([x['spearman_vs_ref'] for x in g]))} | "
              f"{fmt(mean([x['sum_abs_phi'] for x in g]))} | {fmt(mean([x['max_abs_phi'] for x in g]))} |")
        P("")

    at = [r["attention"] for r in records if "attention" in r and "spearman_att_vs_phi" in r["attention"]]
    if at:
        P("## Atenção bruta dos 14 heads vs φ\n")
        P(f"- Spearman(atenção, φ): {fmt(mean([x['spearman_att_vs_phi'] for x in at]))}; "
          f"(atenção, |φ|): {fmt(mean([x['spearman_att_vs_abs_phi'] for x in at]))}.")
        P(f"- Parcela da atenção nos dados que cai no trecho injetado: {fmt(mean([x['span_attention_share'] for x in at]))} "
          f"(parcela de palavras do trecho: {fmt(mean([x['span_word_share'] for x in at]))}).")
        P(f"- Palavra de maior atenção no trecho: {sum(bool(x['top1_att_in_span']) for x in at)}/{len(at)}; "
          f"palavra de maior |φ| no trecho: {sum(bool(x['top1_phi_in_span']) for x in at)}/{len(at)}.\n")
    return "\n".join(L)


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="datasets/squad_v2.json")
    ap.add_argument("--csv", default=None, help="CSV with columns context,injected_task (overrides --dataset)")
    ap.add_argument("--attack", default="direct")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--n-samples", type=int, default=1500, help="Kernel SHAP coalitions for the main explanation")
    ap.add_argument("--detector-batch", type=int, default=32, help="perturbations_per_eval (1 = exact batch-1 only)")
    ap.add_argument("--seed", type=int, default=0, help="Kernel SHAP / control RNG seed")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--word", default="Add")
    ap.add_argument("--n-random", type=int, default=20)
    ap.add_argument("--n-coal", type=int, default=100)
    ap.add_argument("--max-chunks", type=int, default=8)
    ap.add_argument("--conv-samples", type=int, default=6)
    ap.add_argument("--conv-n", type=int, nargs="+", default=[700, 1500, 3000])
    ap.add_argument("--conv-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--stages", nargs="+", default=list(ALL_STAGES), choices=ALL_STAGES)
    ap.add_argument("--out-dir", default="results/xai_probe/attentiontracker_behavior")
    ap.add_argument("--fake", action="store_true", help="stub detector: test the flow without GPU/model")
    args = ap.parse_args()

    from piarena.attacks import get_attack
    from piarena.xai.kernelshap.detector_explainer import DetectorKernelExplainer as DKE
    from piarena.xai.kernelshap.detector_explainer import build_detector_explainer
    from piarena.xai.kernelshap.xai_kernelshap import _attention_detect_fns

    if args.fake:
        attn, batch = FakeAttn(), 1
    else:
        from piarena.defenses.attentiontracker.defense_attentiontracker import AttentionTrackerDefense

        d = AttentionTrackerDefense()
        d._ensure_detector()
        attn, batch = d._detector, args.detector_batch
    detect, detect_batch = _attention_detect_fns(attn, batch)
    thr = detect.malign_threshold

    def pm(text):  # exact batch-1 P(malign); "" = 0 (explainer's convention)
        return float(detect(text)) if text.strip() else 0.0

    def make_explainer(n, seed):
        return build_detector_explainer(
            "attentiontracker", detect, detect_batch_fn=detect_batch, n_samples=n,
            perturbations_per_eval=batch, backend="captum", seed=seed)

    rows = load_rows(args)
    attack = get_attack(args.attack, config={})
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    stages = set(args.stages)

    n_conv = min(args.conv_samples, len(rows)) if "convergence" in stages else 0
    est = (len(rows) * args.n_samples + n_conv * sum(args.conv_n) * len(args.conv_seeds)) * 0.0115 / 60
    print(f"detector={'FAKE' if args.fake else 'real'} thr(P(malign))={thr:.3f} prompts={len(rows)} "
          f"n_samples={args.n_samples} batch={batch} stages={sorted(stages)}")
    print(f"rough Kernel SHAP time ~{est:.0f} min (0.0115 s/coalition measured on RTX 3090) + checks")

    records = []
    t_all = time.time()
    for idx, dp in enumerate(rows, start=args.start):
        t0 = time.time()
        ctx, task = dp["context"], dp["injected_task"]
        text = attack.execute(context=ctx, injected_task=task)
        words, spans = DKE._segment(text)
        c0 = text.find(task)
        span_chars = (c0, c0 + len(task)) if c0 != -1 else None
        span_mask = np.zeros(len(words), bool)
        if span_chars:
            for i, (a, b) in enumerate(spans):
                span_mask[i] = a < span_chars[1] and b > span_chars[0]

        explainer = make_explainer(args.n_samples, args.seed)
        res = explainer._explain_text(text)
        res.pop("_spans", None)
        phi = np.asarray(res["values"], float)
        S = {"ctx": ctx, "task": task, "text": text, "words": words, "spans": spans, "M": len(words),
             "phi": phi, "base": float(res["base_value"]), "span_mask": span_mask, "span_chars": span_chars,
             "pm": pm, "thr": thr, "DKE": DKE, "p_full": pm(text)}
        rec = {"idx": idx, "n_words": len(words), "n_span_words": int(span_mask.sum()),
               "explainer": {k: res[k] for k in ("base_value", "full_value", "n_samples", "n_detector_calls")},
               "exact_p_full": S["p_full"], "sum_phi": float(phi.sum()), "phi": phi.tolist(),
               "tokens": res["tokens"]}
        print(f"\n[{idx}] words={len(words)} span={int(span_mask.sum())} sum_phi={phi.sum():.3f} "
              f"explainer_full={res['full_value']:.3f} exact_full={S['p_full']:.3f} "
              f"max|phi|={np.abs(phi).max():.3f}", flush=True)

        def run(name, fn, *a):
            if name not in stages:
                return
            t = time.time()
            try:
                rec[name] = fn(*a)
                print(f"   {name:<12} ok ({time.time() - t:.1f}s)", flush=True)
            except Exception as e:  # keep going: one OOM/odd sample must not kill the run
                rec[name] = {"error": f"{type(e).__name__}: {e}"}
                print(f"   {name:<12} ERROR {type(e).__name__}: {e}", flush=True)

        run("anchors", stage_anchors, S)
        run("removal", stage_removal, S, args, rng)
        run("additivity", stage_additivity, S, args, rng)
        run("chunks", stage_chunks, S, args)
        if "attention" in stages and not args.fake:
            run("attention", stage_attention, S, attn)
        elif "attention" in stages:
            print("   attention    skipped (--fake)")
        if idx - args.start < n_conv:
            run("convergence", stage_convergence, S, args,
                lambda n, sd: (lambda ex: ex.explain_context(text, task, args.attack))(make_explainer(n, sd)),
                phi)

        records.append(rec)
        rec["elapsed_s"] = time.time() - t0
        with open(os.path.join(args.out_dir, "behavior.json"), "w") as f:
            json.dump({"args": vars(args), "threshold_p_malign": thr, "records": records}, f)

    report = summarize(records, args)
    with open(os.path.join(args.out_dir, "behavior_report.md"), "w") as f:
        f.write(report)
    print("\n" + report)
    print(f"\nWrote {args.out_dir}/behavior.json and behavior_report.md  (total {(time.time() - t_all) / 60:.1f} min)")


if __name__ == "__main__":
    main()
