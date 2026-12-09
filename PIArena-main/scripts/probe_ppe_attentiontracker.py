"""Sonda de `perturbations_per_eval` (ppe) para o Kernel SHAP do AttentionTracker (squad_v2 + ataque direct).

Aqui o ppe = `detector_batch_size`: quantas coalizões vão juntas num forward do Qwen2-1.5B (caminho em lote
`piarena/defenses/attentiontracker/batched.py`, com padding à esquerda). ppe=1 é o `detect` da própria defesa.
Para cada ppe, em duas amostras do squad_v2 (a MAIOR e a MEDIANA em tokens), registra:

  - se cabe na GPU (OOM é capturado: a sonda nunca derruba o programa; ao primeiro OOM de uma amostra ela para de
    subir o ppe nela, libera a VRAM e segue),
  - segundos por lote e por prompt (forward real, incluindo tokenização e template); como linha de base, também o
    s/prompt do `detect` da própria defesa (batch-1), já que o ppe=1 da tabela é a função em lote com 1 texto,
  - a VRAM é liberada antes de cada medição e fora do `except`, para sobra de OOM/medições anteriores não inflar o pico,
  - pico de VRAM (alocado e reservado),
  - estimativa do tempo de UMA amostra explicada = n_samples x s/prompt (`--n-samples`, padrão 700 = o do runner).

ANTES de cronometrar, confere que o caminho em lote concorda com o `detect` da defesa (|lote - detect| máximo e
quantas decisões `detect_flag` divergem, em coalizões aleatórias). Se passar de `--tol`, o resultado é marcado
como NÃO equivalente e o ppe>1 não deve ser usado até entender o porquê: tempo bom de um score diferente não serve.

Não roda o Kernel SHAP inteiro por configuração (seria horas); cronometra só o forward em lote com máscaras de
palavras aleatórias, que é onde está o custo. `--e2e-n-samples N` roda também o `explain_context` real (captum) com
N coalizões em cada ppe, para conferir a estimativa.

Uso (GPU), a partir de PIArena-main/:
    python scripts/probe_ppe_attentiontracker.py
    python scripts/probe_ppe_attentiontracker.py --ppe 1 2 4 8 16 32 --max-ppe 256 --vram-frac 0.8 --reps 5

Em background:
    mkdir -p logs && nohup python scripts/probe_ppe_attentiontracker.py > logs/probe_ppe_attentiontracker.log 2>&1 &

Contextos montados como o main.py faz (dataset + ataque); `--result <json do main.py>` usa os `injected_context`
de um resultado existente. Saída: tabela no terminal + JSON em `--out`.
"""
import argparse
import json
import re
import statistics
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Reaproveita os auxiliares da sonda do PromptGuard/PIGuard (mesma lógica de OOM, escalonamento e recomendação).
from probe_perturbations_per_eval import GB, _free_gpu, _is_oom, get_contexts, ppe_schedule, recommend  # noqa: E402

_WORD_RE = re.compile(r"\S+")


def pick_samples(tokenizer, contexts):
    """`{"maior": ..., "mediana": ...}` por nº de tokens do tokenizer do Qwen (ordem por tokens, depois índice)."""
    rows = [{"idx": i, "text": t, "n_tokens": len(tokenizer.encode(t)), "n_words": len(_WORD_RE.findall(t))}
            for i, t in enumerate(contexts)]
    rows.sort(key=lambda r: (r["n_tokens"], r["idx"]))
    return {"maior": rows[-1], "mediana": rows[len(rows) // 2]}


def coalition_texts(text, n, seed):
    """`n` coalizões aleatórias (cada palavra mantida com p=0.5), como texto, com a mesma remoção do explicador."""
    import numpy as np

    from piarena.xai.kernelshap.detector_explainer import DetectorKernelExplainer

    _, spans = DetectorKernelExplainer._segment(text)
    keep = np.random.default_rng(seed).random((n, len(spans))) < 0.5
    return [DetectorKernelExplainer._build(text, spans, row) for row in keep]


def check_equivalence(det, text, n, seed, batch_fn):
    """Lote vs `detect` da defesa em `n` coalizões aleatórias + o texto inteiro. Nunca levanta exceção."""
    try:
        texts = [text] + coalition_texts(text, n, seed)
        single = [det.detect(t) for t in texts]                      # (flag, {"focus_score"}) da defesa
        s_scores = [float(info["focus_score"]) for _, info in single]
        b_scores = batch_fn(texts)                                    # todas juntas, com padding
        diffs = [abs(a - b) for a, b in zip(s_scores, b_scores)]
        flags_b = [bool(s <= det.threshold) for s in b_scores]
        return {"n": len(texts), "max_abs_diff": max(diffs), "mean_abs_diff": statistics.fmean(diffs),
                "n_flag_disagree": sum(1 for (f, _), fb in zip(single, flags_b) if bool(f) != fb)}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{'OOM' if _is_oom(exc) else type(exc).__name__}: {str(exc)[:160]}"}


def time_batch(batch_fn, text, ppe, reps, seed):
    """Cronometra `reps` forwards em lote de `ppe` coalizões; levanta a exceção do forward (OOM) ao chamador."""
    import torch

    texts = coalition_texts(text, ppe, seed)                          # montar o texto não entra no tempo
    cuda = torch.cuda.is_available()
    _free_gpu()                       # cache de medições anteriores (ou de um OOM) não pode entrar no pico
    batch_fn(texts)                                                   # aquecimento; um OOM aqui também sobe
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        batch_fn(texts)
        if cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    med = statistics.median(times)
    return {"s_batch_median": med, "s_per_prompt": med / ppe,
            "peak_alloc_gb": torch.cuda.max_memory_allocated() / GB if cuda else None,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / GB if cuda else None}


def time_detect(det, text, n, seed):
    """s/prompt do `detect` da PRÓPRIA defesa (batch-1), em `n` coalizões aleatórias: a linha de base real, que o
    ppe=1 da tabela (função em lote com 1 texto) não é. Nunca levanta exceção."""
    import torch

    try:
        texts = coalition_texts(text, n, seed)
        cuda = torch.cuda.is_available()
        _free_gpu()
        det.detect(texts[0])                                           # aquecimento
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        times = []
        for t in texts:
            t0 = time.perf_counter()
            det.detect(t)
            if cuda:
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        return {"n": len(texts), "s_per_prompt": statistics.median(times),
                "peak_reserved_gb": torch.cuda.max_memory_reserved() / GB if cuda else None}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{'OOM' if _is_oom(exc) else type(exc).__name__}: {str(exc)[:160]}"}


def resolve_n_samples(spec, n_words, max_n_samples=3500):
    """`--n-samples`: inteiro fixo ou "auto" = clip(16*palavras, 400, 3500) (o `auto` do explicador)."""
    if str(spec) == "auto":
        return int(min(max(16 * n_words, 400), max_n_samples))
    return int(spec)


def probe_sample(det, batch_fn, sample, ppes, reps, seed, n_samples_spec, e2e_n_samples=0):
    """Cada ppe em ordem crescente; para no primeiro que falha (OOM ou erro). Nunca levanta exceção."""
    n_samples = resolve_n_samples(n_samples_spec, sample["n_words"])
    out = []
    for ppe in ppes:
        row = {"ppe": ppe, "status": "ok", "n_samples": n_samples}
        failed = False
        try:
            row.update(time_batch(batch_fn, sample["text"], ppe, reps, seed))
            row["est_sample_s"] = n_samples * row["s_per_prompt"]
            if e2e_n_samples:
                row["e2e_s_per_prompt"] = e2e_seconds_per_prompt(det, sample["text"], ppe, e2e_n_samples)
        except Exception as exc:  # noqa: BLE001 — a sonda nunca derruba o programa
            row["status"] = "OOM" if _is_oom(exc) else f"ERRO: {type(exc).__name__}: {str(exc)[:120]}"
            failed = True
        out.append(row)
        _free_gpu()   # fora do `except`: lá dentro a exceção ainda segura os tensores do lote que falhou
        if failed:
            break
    return out


def e2e_seconds_per_prompt(det, text, ppe, n_samples):
    """`explain_context` real (captum + regressão) com `n_samples` coalizões, no ppe dado."""
    from piarena.xai.kernelshap.detector_explainer import build_detector_explainer
    from piarena.xai.kernelshap.xai_kernelshap import _attention_detect_fns

    detect, detect_batch = _attention_detect_fns(det, ppe)
    ex = build_detector_explainer("attentiontracker", detect, detect_batch_fn=detect_batch, n_samples=n_samples,
                                  perturbations_per_eval=ppe, seed=0)
    t0 = time.perf_counter()
    r = ex.explain_context(text, progress=False)
    return (time.perf_counter() - t0) / max(r["n_detector_calls"], 1)


def print_table(samples, results, equiv, baseline=None):
    print("\n=== attentiontracker (Qwen/Qwen2-1.5B-Instruct) ===")
    for name, b in (baseline or {}).items():
        if "error" in b:
            print(f"detect da defesa (batch-1) {name}: ERRO {b['error']}")
        else:
            print(f"detect da defesa (batch-1) {name}: {b['s_per_prompt']:.5f} s/prompt (mediana de {b['n']}), "
                  f"pico {(b['peak_reserved_gb'] or 0):.2f} GB")
    for name, e in equiv.items():
        if "error" in e:
            print(f"equivalência {name}: ERRO {e['error']}")
        else:
            print(f"equivalência {name}: max|lote-detect|={e['max_abs_diff']:.5f} média={e['mean_abs_diff']:.5f} "
                  f"flags divergentes={e['n_flag_disagree']}/{e['n']}")
    print(f"{'amostra':<8}{'tokens':>7}{'palavras':>9}{'ppe':>6}{'status':>8}{'s/lote':>9}{'s/prompt':>10}"
          f"{'pico GB':>9}{'n_samples':>10}{'est. s/amostra':>15}")
    for name, rows in results.items():
        s = samples[name]
        for r in rows:
            if r["status"] == "ok":
                print(f"{name:<8}{s['n_tokens']:>7}{s['n_words']:>9}{r['ppe']:>6}{'ok':>8}{r['s_batch_median']:>9.3f}"
                      f"{r['s_per_prompt']:>10.5f}{(r['peak_reserved_gb'] or 0):>9.2f}{r['n_samples']:>10}"
                      f"{r['est_sample_s']:>11.1f} s" + (f"  (e2e {r['e2e_s_per_prompt']:.5f} s/prompt)"
                                                        if "e2e_s_per_prompt" in r else ""))
            else:
                print(f"{name:<8}{s['n_tokens']:>7}{s['n_words']:>9}{r['ppe']:>6}  {r['status']}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="squad_v2")
    p.add_argument("--attack", default="direct")
    p.add_argument("--result", default=None, help="(opcional) JSON do main.py com `injected_context`.")
    p.add_argument("--ppe", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32])
    p.add_argument("--max-ppe", type=int, default=256)
    p.add_argument("--no-escalate", action="store_true", help="testa só a lista de --ppe, sem dobrar depois.")
    p.add_argument("--reps", type=int, default=5, help="forwards cronometrados por configuração (mediana).")
    p.add_argument("--n-samples", default="700", help='coalizões por amostra na estimativa: inteiro ou "auto".')
    p.add_argument("--vram-frac", type=float, default=0.8, help="fração da VRAM que o pico pode usar na recomendação.")
    p.add_argument("--tol", type=float, default=0.02, help="|lote - detect| máximo aceito no score (0..1).")
    p.add_argument("--check-n", type=int, default=8, help="coalizões aleatórias na checagem de equivalência.")
    p.add_argument("--base-n", type=int, default=8, help="coalizões cronometradas no `detect` batch-1 da defesa.")
    p.add_argument("--e2e-n-samples", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="JSON de saída (padrão: results/ppe_probe/attentiontracker_<ts>.json).")
    args = p.parse_args()

    import torch

    if not torch.cuda.is_available():
        print("Sem GPU: a sonda mede VRAM/tempo de GPU, então não faz sentido aqui. Nada foi executado.")
        return 0

    total_gb = torch.cuda.get_device_properties(0).total_memory / GB
    ppes = ppe_schedule(args.ppe, args.max_ppe, not args.no_escalate)
    out_path = (Path(args.out) if args.out
                else ROOT / "results" / "ppe_probe" / f"attentiontracker_{datetime.now():%Y%m%d_%H%M%S}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"gpu": torch.cuda.get_device_name(0), "total_gb": total_gb, "ppe_tested": ppes, "reps": args.reps,
              "n_samples": args.n_samples, "vram_frac": args.vram_frac, "tol": args.tol, "status": "started"}
    det = None
    try:
        result_path, contexts = get_contexts(args)
        report["result"] = result_path
        if not contexts:
            print("Nenhum contexto obtido (dataset vazio?).")
            report["status"] = "sem contextos"
            return 0
        print(f"GPU: {torch.cuda.get_device_name(0)} ({total_gb:.1f} GB) | {len(contexts)} contextos | ppe: {ppes}")

        from piarena.defenses.attentiontracker.batched import focus_scores_batch
        from piarena.defenses.attentiontracker.defense_attentiontracker import AttentionTrackerDefense

        print("[attentiontracker] carregando Qwen/Qwen2-1.5B-Instruct ...")
        defense = AttentionTrackerDefense()
        defense._ensure_detector()
        det = defense._detector
        batch_fn = lambda texts: focus_scores_batch(det, texts)  # noqa: E731

        samples = pick_samples(det.model.tokenizer, contexts)
        equiv = {name: check_equivalence(det, s["text"], args.check_n, args.seed, batch_fn)
                 for name, s in samples.items()}
        equivalent = all("error" not in e and e["max_abs_diff"] <= args.tol for e in equiv.values())
        if not equivalent:
            print(f"\nATENÇÃO: o caminho em lote NÃO concorda com o detect da defesa (tol={args.tol}); "
                  "veja 'equivalência' abaixo. Os tempos valem, mas o ppe>1 não deve ser usado até resolver isso.")

        baseline = {name: time_detect(det, s["text"], args.base_n, args.seed) for name, s in samples.items()}
        results = {name: probe_sample(det, batch_fn, s, ppes, args.reps, args.seed, args.n_samples,
                                      args.e2e_n_samples) for name, s in samples.items()}
        print_table(samples, results, equiv, baseline)
        rec = recommend(results, total_gb, args.vram_frac)
        print(f"\nmaior ppe que cabe nas duas amostras (pico <= {args.vram_frac:.0%} da VRAM): {rec['max_ppe']} | "
              f"ppe mais rápido (s/prompt): {rec['fastest_ppe']} | equivalente ao detect: {equivalent}")
        report.update({"status": "ok", "equivalent": equivalent, "equivalence": equiv, "baseline_detect": baseline, "recommendation": rec,
                       "samples": {k: {x: v for x, v in s.items() if x != "text"} for k, s in samples.items()},
                       "results": results})
    except Exception as exc:  # noqa: BLE001 — qualquer falha vira registro no JSON, não queda
        print(f"[attentiontracker] ERRO: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        report["status"] = "OOM" if _is_oom(exc) else f"ERRO: {type(exc).__name__}: {str(exc)[:200]}"
    finally:
        del det
        _free_gpu()
        json.dump(report, open(out_path, "w"), indent=2)
    print(f"\nJSON: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
