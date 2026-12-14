"""Gera V/O/M (Vetor, Objetivo, Mecânica) das amostras bloqueadas com dois backends de LLM e compara os dois.

Taxonomia: Berini et al., Information Fusion 132 (2026), §5.3 (ver piarena/xai/vom/taxonomy.py).
Backends (rodam em sequência; a GPU é liberada entre eles):
  qwen          Qwen/Qwen3-4B-Instruct-2507 (padrão do PIArena) — gera V/O/M + justificativa em JSON.
  gemma3        google/gemma-3-4b-it (gated no HF; precisa de HF_TOKEN) — gera V/O/M + justificativa em JSON, mesmo prompt.

A evidência vem só do XAI (sentença de maior Σφ⁺ + top-k tokens); `injected_task` nunca é lido.

Uso:
    python scripts/xai_vom_llm.py --result <resultado kernelshap>.json [--backends qwen gemma3] \
        [--out <saida>.json] [--top-k 10] [--limit N] [--language en]
Saída (default: <dir do resultado>/xai_metrics/vom_llm/<nome>.json): por amostra, a evidência, o resultado de cada
backend e a concordância (`needs_review` = discordância em V/O ou Jaccard das mecânicas < 0,5). Com dois backends
grava também `<saida>_kappa.json` (kappa de Cohen de V, O e M; ver piarena/xai/vom/kappa.py).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from piarena.xai.vom import build_backend, build_evidence, compare  # noqa: E402
from piarena.xai.vom import taxonomy as T  # noqa: E402
from piarena.xai.vom.prompts import build_system_prompt  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--result", type=Path)
    p.add_argument("--print-prompt", action="store_true", help="imprime o system prompt renderizado e sai")
    p.add_argument("--vector", default="auto", choices=["auto", "none", *T.VECTORS],
                   help="canal do ataque: auto = 'direct' no nome do resultado -> direct_prompt_injection, senão o LLM infere")
    p.add_argument("--backends", nargs="+", default=["qwen", "gemma3"], choices=["qwen", "gemma3"])
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--limit", type=int, default=None, help="só as N primeiras bloqueadas (teste rápido)")
    p.add_argument("--language", default="en", choices=["pt", "en"], help="idioma da justificativa dos LLMs")
    p.add_argument("--qwen-model", default=None)
    p.add_argument("--gemma-model", default=None)
    a = p.parse_args()
    if a.print_prompt:
        print(build_system_prompt(a.language))
        return
    if a.result is None:
        p.error("--result é obrigatório (exceto com --print-prompt)")
    hint = a.vector if a.vector not in ("auto", "none") else (
        "direct_prompt_injection" if a.vector == "auto" and "-direct-" in a.result.name else None)

    data = json.loads(a.result.read_text(encoding="utf-8"))
    blocked = [(k, s) for k, s in data.items()
               if s.get("defense_result", {}).get("detect_flag") and s.get("xai_result", {}).get("context")]
    if a.limit:
        blocked = blocked[:a.limit]
    out_path = a.out or a.result.parent / "xai_metrics" / "vom_llm" / a.result.name
    out_path.parent.mkdir(parents=True, exist_ok=True)

    evid = {k: build_evidence(k, s, a.top_k, hint) for k, s in blocked}
    out = {k: {"evidence": e.as_dict()} for k, e in evid.items()}
    kw = {"qwen": {"language": a.language, **({"model_name": a.qwen_model} if a.qwen_model else {})},
          "gemma3": {"language": a.language, **({"model_name": a.gemma_model} if a.gemma_model else {})}}
    print(f"{len(blocked)} amostras bloqueadas | backends: {a.backends}", flush=True)
    for name in a.backends:
        backend = build_backend(name, **kw[name])
        try:
            for i, (k, e) in enumerate(evid.items(), 1):
                r = backend.classify(e)
                out[k][name] = r.as_dict()
                print(f"[{name}] {i}/{len(evid)} amostra {k}: valid={r.valid} V={r.vector} O={r.objective} M={r.mechanics}",
                      flush=True)
        finally:
            backend.close()
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    if len(a.backends) == 2:
        x, y = a.backends
        from piarena.xai.vom.result import VomResult
        for k in out:
            rx, ry = (VomResult(**out[k][n]) for n in (x, y))
            out[k]["agreement"] = compare(rx, ry)
        n_rev = sum(o["agreement"]["needs_review"] for o in out.values())
        print(f"revisão humana: {n_rev}/{len(out)} amostras ({x} x {y})")
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        from piarena.xai.vom.kappa import agreement_report, format_report
        rep = agreement_report(out, x, y)
        print(format_report(rep))
        kp = out_path.with_name(out_path.stem + "_kappa.json")
        kp.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
        print(kp)
    print(out_path)


if __name__ == "__main__":
    main()
