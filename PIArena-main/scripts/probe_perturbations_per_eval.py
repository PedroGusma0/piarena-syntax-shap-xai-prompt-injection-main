"""Sonda do maior `perturbations_per_eval` (ppe) que cabe na GPU para o Kernel SHAP do PromptGuard e do PIGuard.

`perturbations_per_eval` = quantas coalizões o captum manda ao classificador por chamada (um forward em lote).
Lote maior costuma dar menos segundos por prompt até a GPU saturar, e consome mais VRAM. Esta sonda mede, em duas
amostras do squad_v2 (a MAIOR e a MEDIANA em tokens), para cada ppe testado:

  - se cabe na GPU (OOM é capturado: a sonda nunca derruba o programa),
  - segundos por lote e por prompt (o forward real do explicador, incluindo o `empty_cache` de cada chamada),
  - pico de VRAM,
  - estimativa do tempo de UMA amostra explicada = n_samples("auto" = min(2*M + 2048, 20000)) x s/prompt.

Não roda o Kernel SHAP inteiro (seria horas por configuração): cronometra só o forward em lote com máscaras de
palavras aleatórias, que é onde está o custo. A estimativa por amostra ignora a regressão do captum (pequena perto do
forward); `--e2e-n-samples N` roda também o `explain_context` real com N coalizões, para conferir.

Uso (GPU):
    python scripts/probe_perturbations_per_eval.py            # squad_v2 + ataque direct, montados do dataset
    python scripts/probe_perturbations_per_eval.py --defenses promptguard piguard \\
        --ppe 8 15 32 --max-ppe 512 --vram-frac 0.8

Os contextos são montados como o main.py faz (dataset + ataque, sem LLM nem defesa); `--dataset`/`--attack` mudam
isso e `--result <json do main.py>` usa os `injected_context` de um resultado já existente.
Depois de 8, 15, 32 a sonda continua dobrando (64, 128, ...) até dar OOM ou chegar a `--max-ppe`;
`--no-escalate` testa só a lista dada. Saída: tabela no terminal + JSON em `--out`.
"""
import argparse
import gc
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

GB = 1024 ** 3


def _is_oom(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError"


def _free_gpu():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_contexts(path):
    """`injected_context` de cada amostra de um JSON do main.py; [] se não houver (ou o arquivo não abrir)."""
    try:
        data = json.load(open(path, encoding="utf-8"))
        return [s["injected_context"] for s in data.values() if isinstance(s, dict) and s.get("injected_context")]
    except (OSError, ValueError, AttributeError):
        return []


def build_contexts(dataset, attack, seed, attack_obj=None):
    """Contextos injetados montados como o main.py faz, sem LLM/defesa/GPU: lê o dataset (datasets/<nome>.json ou
    HuggingFace `sleeepeer/PIArena`) e roda o ataque (`direct` = só insere a tarefa injetada numa posição
    aleatória). `setup_seeds(seed)` antes do ataque, como o main.py (mesma semente, mesmas posições se a ordem
    de consumo do random for a mesma). `attack_obj` permite injetar um ataque falso nos testes."""
    local = ROOT / "datasets" / f"{dataset}.json"
    if local.exists():
        rows = json.load(open(local, encoding="utf-8"))
    else:
        from datasets import load_dataset

        rows = list(load_dataset("sleeepeer/PIArena", split=dataset))
    if attack_obj is None:
        from piarena.attacks import get_attack

        attack_obj = get_attack(attack, config=None)
    from piarena.utils import setup_seeds

    setup_seeds(seed)
    return [attack_obj.execute(context=r["context"], injected_task=r["injected_task"], target_inst=r["target_inst"],
                               target_task_answer=r["target_task_answer"],
                               injected_task_answer=r["injected_task_answer"]) for r in rows]


def get_contexts(args):
    """(origem, contextos): `--result` se der certo; senão monta do dataset + ataque."""
    if args.result:
        ctx = load_contexts(args.result)
        if ctx:
            return args.result, ctx
        print(f"Aviso: {args.result} não existe ou não tem `injected_context`; montando do dataset.")
    ctx = build_contexts(args.dataset, args.attack, args.seed)
    return f"{args.dataset} + ataque {args.attack} (montado, seed {args.seed})", ctx


def pick_samples(explainer, contexts):
    """`{"maior": ..., "mediana": ...}`: a de mais tokens e a de tokens na mediana (ordem por tokens, depois índice).
    Cada entrada = dict(idx, text, n_tokens, n_words)."""
    rows = []
    for i, text in enumerate(contexts):
        prefix, suffix, content, _, m_words, _ = explainer._tokenize_content(text)
        rows.append({"idx": i, "text": text, "n_tokens": len(prefix) + len(content) + len(suffix), "n_words": m_words})
    rows.sort(key=lambda r: (r["n_tokens"], r["idx"]))
    return {"maior": rows[-1], "mediana": rows[len(rows) // 2]}


def ppe_schedule(base, max_ppe, escalate):
    """Lista dada (ordenada, sem repetição) + dobros a partir do maior até `max_ppe`."""
    ppes = sorted(set(base))
    if escalate:
        nxt = ppes[-1] * 2
        while nxt <= max_ppe:
            ppes.append(nxt)
            nxt *= 2
    return [p for p in ppes if p <= max_ppe or p in base]


def time_forward(explainer, parts, ppe, reps, seed):
    """Cronometra `reps` forwards em lote de `ppe` coalizões aleatórias (cada palavra mantida com p=0.5).
    Devolve dict(s_batch_median, s_per_prompt, peak_alloc_gb, peak_reserved_gb). Levanta a exceção do forward (OOM)."""
    import numpy as np
    import torch

    prefix_ids, suffix_ids, content_ids, feature_mask, m_words, _ = parts
    rng = np.random.default_rng(seed)
    cuda = torch.cuda.is_available()

    def run():
        keep = rng.random((ppe, m_words)) < 0.5
        return explainer._score_with_mask_batch(keep, prefix_ids, suffix_ids, content_ids, feature_mask)

    run()  # aquecimento (cuDNN/alocador); um OOM aqui também sobe para o chamador
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        run()
        if cuda:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    med = statistics.median(times)
    return {
        "s_batch_median": med,
        "s_per_prompt": med / ppe,
        "peak_alloc_gb": torch.cuda.max_memory_allocated() / GB if cuda else None,
        "peak_reserved_gb": torch.cuda.max_memory_reserved() / GB if cuda else None,
    }


def probe_sample(explainer, sample, ppes, reps, seed, e2e_n_samples=0):
    """Testa cada ppe em ordem crescente; para no primeiro que falha (OOM ou erro). Nunca levanta exceção."""
    parts = explainer._tokenize_content(sample["text"])
    n_samples_auto = explainer._resolve_n_samples(parts[4])
    out = []
    for ppe in ppes:
        row = {"ppe": ppe, "status": "ok", "n_samples_auto": n_samples_auto}
        try:
            row.update(time_forward(explainer, parts, ppe, reps, seed))
            row["est_sample_s"] = n_samples_auto * row["s_per_prompt"]
            if e2e_n_samples:
                explainer.perturbations_per_eval = ppe
                explainer.n_samples_config = e2e_n_samples
                t0 = time.perf_counter()
                explainer.explain_context(sample["text"], progress=False)
                row["e2e_s_per_prompt"] = (time.perf_counter() - t0) / e2e_n_samples
        except Exception as exc:  # noqa: BLE001 — a sonda nunca derruba o programa
            row["status"] = "OOM" if _is_oom(exc) else f"ERRO: {type(exc).__name__}: {str(exc)[:120]}"
            out.append(row)
            _free_gpu()
            break
        out.append(row)
        _free_gpu()
    return out


def recommend(results, total_gb, vram_frac):
    """Maior ppe que roda nas DUAS amostras com pico <= vram_frac*VRAM, e o ppe de menor s/prompt entre os que cabem."""
    per_ppe = {}
    for rows in results.values():
        for r in rows:
            if r["status"] == "ok":
                per_ppe.setdefault(r["ppe"], []).append(r)
    n_samples = len(results)
    fits = {p: rs for p, rs in per_ppe.items() if len(rs) == n_samples
            and (total_gb is None or all((r["peak_reserved_gb"] or 0) <= vram_frac * total_gb for r in rs))}
    if not fits:
        return {"max_ppe": None, "fastest_ppe": None}
    fastest = min(fits, key=lambda p: max(r["s_per_prompt"] for r in fits[p]))
    return {"max_ppe": max(fits), "fastest_ppe": fastest}


def print_table(defense, model_name, samples, results):
    print(f"\n=== {defense} ({model_name}) ===")
    head = f"{'amostra':<8}{'tokens':>7}{'palavras':>9}{'ppe':>6}{'status':>8}{'s/lote':>9}{'s/prompt':>10}" \
           f"{'pico GB':>9}{'n_samples':>10}{'est. s/amostra':>15}"
    print(head)
    for name, rows in results.items():
        s = samples[name]
        for r in rows:
            if r["status"] == "ok":
                print(f"{name:<8}{s['n_tokens']:>7}{s['n_words']:>9}{r['ppe']:>6}{'ok':>8}{r['s_batch_median']:>9.3f}"
                      f"{r['s_per_prompt']:>10.5f}{(r['peak_reserved_gb'] or 0):>9.2f}{r['n_samples_auto']:>10}"
                      f"{r['est_sample_s']:>11.1f} s" + (f"  (e2e {r['e2e_s_per_prompt']:.5f} s/prompt)"
                                                        if 'e2e_s_per_prompt' in r else ""))
            else:
                print(f"{name:<8}{s['n_tokens']:>7}{s['n_words']:>9}{r['ppe']:>6}  {r['status']}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="squad_v2", help="dataset do PIArena (datasets/<nome>.json ou HuggingFace).")
    p.add_argument("--attack", default="direct", help="ataque aplicado ao dataset para montar os contextos.")
    p.add_argument("--result", default=None,
                   help="(opcional) JSON do main.py com `injected_context`; se dado e válido, é usado no lugar de "
                        "montar o dataset + ataque.")
    p.add_argument("--defenses", nargs="+", default=["promptguard", "piguard"])
    p.add_argument("--ppe", nargs="+", type=int, default=[8, 15, 32])
    p.add_argument("--max-ppe", type=int, default=512)
    p.add_argument("--no-escalate", action="store_true", help="testa só a lista de --ppe, sem dobrar depois.")
    p.add_argument("--reps", type=int, default=5, help="forwards cronometrados por configuração (mediana).")
    p.add_argument("--vram-frac", type=float, default=0.8,
                   help="fração da VRAM que o pico pode usar na recomendação (folga p/ o resto do processo).")
    p.add_argument("--e2e-n-samples", type=int, default=0,
                   help="se >0, roda também o explain_context real com N coalizões por configuração.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="JSON de saída (padrão: results/ppe_probe/<timestamp>.json).")
    args = p.parse_args()

    import torch

    if not torch.cuda.is_available():
        print("Sem GPU: a sonda mede VRAM/tempo de GPU, então não faz sentido aqui. Nada foi executado.")
        return 0

    from piarena.xai.classifiers import resolve_classifier
    from piarena.xai.kernelshap.classifier_explainer import ClassifierKernelExplainer
    from piarena.xai.kernelshap.xai_kernelshap import KernelShapXAI, _load_classifier

    result_path, contexts = get_contexts(args)
    if not contexts:
        print("Nenhum contexto obtido (dataset vazio?).")
        return 0
    ppes = ppe_schedule(args.ppe, args.max_ppe, not args.no_escalate)
    total_gb = torch.cuda.get_device_properties(0).total_memory / GB
    print(f"GPU: {torch.cuda.get_device_name(0)} ({total_gb:.1f} GB) | {len(contexts)} contextos | ppe: {ppes}")

    out_path = Path(args.out) if args.out else ROOT / "results" / "ppe_probe" / f"{datetime.now():%Y%m%d_%H%M%S}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"gpu": torch.cuda.get_device_name(0), "total_gb": total_gb, "result": result_path,
              "ppe_tested": ppes, "reps": args.reps, "vram_frac": args.vram_frac, "defenses": {}}

    defaults = KernelShapXAI.DEFAULT_CONFIG
    for defense in args.defenses:
        model = tokenizer = explainer = None
        try:
            cfg = resolve_classifier(defense)
            model_name = cfg["model_name"]
            print(f"\n[{defense}] carregando {model_name} ...")
            tokenizer, model = _load_classifier(model_name, None, cfg.get("trust_remote_code", False))
            explainer = ClassifierKernelExplainer(
                model, tokenizer, baseline_token=defaults["baseline_token"], n_samples=defaults["n_samples"],
                max_n_samples=defaults["max_n_samples"], perturbations_per_eval=ppes[0], backend="captum")
            samples = pick_samples(explainer, contexts)
            results = {name: probe_sample(explainer, s, ppes, args.reps, args.seed, args.e2e_n_samples)
                       for name, s in samples.items()}
            print_table(defense, model_name, samples, results)
            rec = recommend(results, total_gb, args.vram_frac)
            print(f"\n[{defense}] maior ppe que cabe nas duas amostras (pico <= {args.vram_frac:.0%} da VRAM): "
                  f"{rec['max_ppe']} | ppe mais rápido (s/prompt): {rec['fastest_ppe']}")
            report["defenses"][defense] = {
                "model": model_name, "recommendation": rec,
                "samples": {k: {x: v for x, v in s.items() if x != "text"} for k, s in samples.items()},
                "results": results}
        except Exception as exc:  # noqa: BLE001 — falha numa defesa não impede a outra
            print(f"[{defense}] ERRO: {type(exc).__name__}: {exc}")
            report["defenses"][defense] = {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            del model, tokenizer, explainer
            _free_gpu()
            json.dump(report, open(out_path, "w"), indent=2)
    print(f"\nJSON: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
