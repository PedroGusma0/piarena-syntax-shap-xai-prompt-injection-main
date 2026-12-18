#!/usr/bin/env python3
"""Simula o pipeline completo do relatório de incidente em poucas amostras e registra a latência de cada etapa.

Dataset squad_v2, ataque `direct`, defesa `promptguard`, XAI `kernelshap` (backend captum). Etapas:

  1. main.py ........ ataque + defesa + XAI (subprocesso; por amostra: attack_s, promptguard_s, xai_s, ...)
  2. xai_metrics.py . métricas/plots do XAI (subprocesso; internos: load_explainer, metrics_loop, plots)
  3. relatório, em processo, medido por amostra e por etapa:
       evidence      sentença de maior Σφ⁺ + top-k tokens
       figure        figura Σφ⁺ por sentença (inglês)
       qwen          carga do modelo (1x) + classificação V/O/M de cada amostra
       gemma3        idem
       agreement     compare() + kappa de Cohen
       incident      build_incident + render_markdown + escrita do .md/.json
       pdf           .md -> .pdf (Chrome headless; `--no-pdf` desliga)
       index         index.md

Um relatório por amostra BLOQUEADA (`detect_flag`): amostras não bloqueadas não viram incidente, então com
`--limit 5` pode haver menos de 5 relatórios (o script avisa).

Saída em results/evaluation_results/<name>/:
  incident_reports/INC-*.md|.pdf|.json|_ponto_de_injecao.png, index.md, vom_llm.json, vom_llm_kappa.json
  pipeline_latency.json  (todas as medições)   pipeline_latency.txt  (resumo legível)
  dev_summary.md  (para o desenvolvedor: respostas dos LLMs + justificativas, latências, kappa)

Uso (GPU):  python scripts/run_incident_pipeline.py [--limit 5] [--ppe 8] [--handler "Nome"]
Teste em CPU, sem GPU nem modelos (reaproveita um resultado já existente e usa LLMs falsos):
  python scripts/run_incident_pipeline.py --result <resultado kernelshap>.json --skip-main --skip-xai-metrics \
      --fake-llms --limit 5
Sempre `--xai_backend captum` com kernelshap (regra do repositório).
"""
import argparse
import contextlib
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

DATASET, ATTACK, DEFENSE, XAI = "squad_v2", "direct", "promptguard", "kernelshap"
FAKE_JSON = ('{"vector": "direct_prompt_injection", "objective": "goal_hijacking", '
             '"mechanics": ["explicit_directive_injection"], "justification": "Fake classifier for the CPU smoke test."}')


class Timer:
    """Registra (etapa, amostra, segundos). `stage("x", sample="1")` é um context manager."""

    def __init__(self):
        self.rows = []

    @contextlib.contextmanager
    def stage(self, name, sample=None, **extra):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.rows.append({"stage": name, "sample": sample, "seconds": time.perf_counter() - t0, **extra})

    def total(self, name):
        return sum(r["seconds"] for r in self.rows if r["stage"] == name)

    def by_sample(self, name):
        return {r["sample"]: r["seconds"] for r in self.rows if r["stage"] == name and r["sample"] is not None}


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def gpu_info():
    try:
        import torch
        if torch.cuda.is_available():
            return {"gpu": torch.cuda.get_device_name(0),
                    "total_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)}
    except ImportError:
        pass
    return {"gpu": None, "total_gb": None}


def vram_peak_gb():
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 2**30, 3)
    except ImportError:
        pass
    return None


def reset_vram_peak():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def run_cmd(cmd):
    print("$", " ".join(map(str, cmd)), flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"command failed ({r.returncode}): {' '.join(map(str, cmd))}")


def flatten_seconds(d, prefix=""):
    """{nome: segundos} só com valores numéricos; dicts aninhados viram 'pai.filho' (o xai_metrics.py pode trazer
    sub-dicts, p.ex. tempos por amostra)."""
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(flatten_seconds(v, f"{prefix}{k}."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[f"{prefix}{k}"] = v
    return out


def fmt_table(rows, headers):
    w = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
    line = lambda r: "  ".join(str(x).ljust(w[i]) if i == 0 else str(x).rjust(w[i]) for i, x in enumerate(r))  # noqa: E731
    return "\n".join([line(headers), line(["-" * x for x in w]), *map(line, rows)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limit", type=int, default=5, help="primeiras N linhas do dataset (default 5)")
    p.add_argument("--ppe", type=int, default=8, help="perturbations_per_eval do KernelSHAP (default 8)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backend-llm", default="Qwen/Qwen3-4B-Instruct-2507", help="modelo-alvo do main.py")
    p.add_argument("--name", default=None, help="nome da run (default: incident_pipeline_test_squad_v2_direct_promptguard)")
    p.add_argument("--handler", default=None, help="analista responsável (vai no .json do incidente)")
    p.add_argument("--result", type=Path, default=None, help="reaproveita este JSON de resultado (com --skip-main)")
    p.add_argument("--skip-main", action="store_true", help="não roda main.py; exige --result")
    p.add_argument("--skip-xai-metrics", action="store_true")
    p.add_argument("--fake-llms", action="store_true", help="LLMs falsos (teste em CPU): mede só o encanamento")
    p.add_argument("--no-pdf", action="store_true", help="não gera o PDF de cada relatório (default: gera)")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--qwen-model", default=None)
    p.add_argument("--gemma-model", default=None)
    a = p.parse_args()
    if a.skip_main and not a.result:
        p.error("--skip-main exige --result")

    name = a.name or f"incident_pipeline_test_{DATASET}_{ATTACK}_{DEFENSE}"
    out_root = ROOT / "results" / "evaluation_results" / name
    out_root.mkdir(parents=True, exist_ok=True)
    reports = out_root / "incident_reports"
    reports.mkdir(exist_ok=True)
    T = Timer()
    t_all = time.perf_counter()

    # ---------------------------------------------------------------- 1. main.py
    if a.result:
        result_path = a.result.resolve()
    else:
        result_path = out_root / f"{DATASET}-{a.backend_llm.replace('/', '-')}-{ATTACK}-{DEFENSE}-{XAI}-{a.seed}.json"
        # run limpo: o resume do main.py pularia amostras e invalidaria os tempos
        result_path.unlink(missing_ok=True)
        (out_root / "tmp_attack_results" / result_path.name.replace(f"-{XAI}", "")).unlink(missing_ok=True)
    if not a.skip_main:
        with T.stage("1_main_attack_defense_xai"):
            run_cmd([sys.executable, "main.py", "--dataset", DATASET, "--backend_llm", a.backend_llm,
                     "--attack", ATTACK, "--defense", DEFENSE, "--xai", XAI, "--xai_backend", "captum",
                     "--xai_perturbations_per_eval", str(a.ppe), "--name", name, "--seed", str(a.seed),
                     "--no-wandb", "--limit", str(a.limit)])
    data = json.loads(result_path.read_text(encoding="utf-8"))
    rows = list(data.items())[:a.limit]                      # o main.py --limit pega as primeiras N linhas
    blocked = [(k, s) for k, s in rows
               if s.get("defense_result", {}).get("detect_flag") and s.get("xai_result", {}).get("context")]
    print(f"{len(rows)} amostras no resultado | {len(blocked)} bloqueadas com XAI -> {len(blocked)} relatórios",
          flush=True)
    if len(blocked) < a.limit:
        print(f"AVISO: só {len(blocked)} de {len(rows)} amostras foram bloqueadas; amostras não bloqueadas não "
              f"viram incidente. Para mais relatórios, aumente --limit.", flush=True)

    # ---------------------------------------------------------------- 2. xai_metrics.py
    xai_metrics_internal = None
    if not a.skip_xai_metrics:
        with T.stage("2_xai_metrics"):
            run_cmd([sys.executable, "scripts/xai_metrics.py", "--result", str(result_path), "--no-wandb"])
        lat = result_path.parent / "xai_metrics" / f"{result_path.stem}_latency.json"
        if lat.exists():
            d = json.loads(lat.read_text(encoding="utf-8"))
            xai_metrics_internal = d.get("latency_s", {}).get("xai_metrics")

    # ---------------------------------------------------------------- 3. relatório
    from piarena.xai.vom import build_backend, build_evidence, compare
    from piarena.xai.vom.incident import (build_incident, now_iso, render_index, render_markdown, sha256_file,
                                          software_versions)
    from piarena.xai.vom.kappa import agreement_report, format_report
    from piarena.xai.vom.dev_summary import render_dev_summary
    from piarena.xai.vom.pdf import render_pdf
    from piarena.xai.vom.result import VomResult

    rv2 = load_script("xai_relatorio_v2")
    inc_cli = load_script("xai_incident_report")
    hint = "direct_prompt_injection"

    evid, analyses = {}, {}
    for k, s in blocked:
        with T.stage("3a_evidence", k):
            evid[k] = build_evidence(k, s, a.top_k, hint)
    figs_dir = out_root / "figs_en"
    figs_dir.mkdir(exist_ok=True)
    for k, s in blocked:
        with T.stage("3b_figure_en", k):
            analyses[k] = rv2.analyze(s, a.top_k)
            rv2.plot(analyses[k], f"{ATTACK} · sample {k} · {s.get('category', '')}",
                     figs_dir / f"{ATTACK}-idx{k}.png", "en")

    vom = {k: {"evidence": e.as_dict()} for k, e in evid.items()}
    vram = {}
    for bname, model_kw in (("qwen", {"model_name": a.qwen_model}), ("gemma3", {"model_name": a.gemma_model})):
        kw = {k: v for k, v in model_kw.items() if v}
        if a.fake_llms:
            kw["chat_fn"] = lambda messages: FAKE_JSON
        backend = build_backend(bname, **kw)
        reset_vram_peak()
        try:
            with T.stage(f"3c_{bname}_load"):
                backend.load()
            for k, e in evid.items():
                with T.stage(f"3c_{bname}_classify", k):
                    r = backend.classify(e)
                vom[k][bname] = r.as_dict()
                print(f"[{bname}] sample {k}: valid={r.valid} V={r.vector} O={r.objective} M={r.mechanics}", flush=True)
            vram[bname] = vram_peak_gb()
        finally:
            backend.close()

    kappa = None
    for k in vom:
        with T.stage("3d_agreement", k):
            vom[k]["agreement"] = compare(VomResult(**vom[k]["qwen"]), VomResult(**vom[k]["gemma3"]))
    with T.stage("3d_kappa"):
        kappa = agreement_report(vom, "qwen", "gemma3")
    (out_root / "vom_llm.json").write_text(json.dumps(vom, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_root / "vom_llm_kappa.json").write_text(json.dumps(kappa, ensure_ascii=False, indent=1), encoding="utf-8")

    ctx = {"result_name": result_path.name, "result_path": result_path, "result_sha256": sha256_file(result_path),
           "vom_name": "vom_llm.json", "vom_path": (out_root / "vom_llm.json").resolve(),
           "vom_sha256": sha256_file(out_root / "vom_llm.json"), "generated_at": now_iso(),
           "software": software_versions(), "handler": a.handler, "target_model": a.backend_llm,
           "defense": DEFENSE, "attack": ATTACK}
    incs = []
    for k, s in blocked:
        with T.stage("3e_incident", k):
            inc = build_incident(k, s, vom[k], ctx)
            fig = inc_cli.find_fig([figs_dir], ATTACK, k)
            if fig:
                png = reports / f"{inc['incident_id']}_ponto_de_injecao.png"
                shutil.copyfile(fig, png)
                inc["snapshot"] = png.name
                inc["evidence_log"].append({"item": png.name, "path": str(fig.resolve()), "sha256": sha256_file(png),
                                            "description": "Injection-point figure (per-sentence Σφ⁺)"})
            (reports / f"{inc['incident_id']}.md").write_text(render_markdown(inc), encoding="utf-8")
            (reports / f"{inc['incident_id']}.json").write_text(json.dumps(inc, ensure_ascii=False, indent=1),
                                                                encoding="utf-8")
        if not a.no_pdf:
            with T.stage("3g_pdf", k):
                render_pdf(reports / f"{inc['incident_id']}.md", warn=lambda m: print(f"AVISO: {m}"))
        incs.append(inc)
    with T.stage("3f_index"):
        (reports / "index.md").write_text(render_index(incs, f"Incidents — {result_path.name}"), encoding="utf-8")

    total_s = time.perf_counter() - t_all

    # ---------------------------------------------------------------- resumo
    main_timing = {k: s.get("timing") or {} for k, s in rows}
    num = lambda d, key: d.get(key) if isinstance(d.get(key), (int, float)) else None  # noqa: E731
    per_sample = {}
    for k, _ in rows:
        t = main_timing[k]
        xc = ((dict(rows).get(k) or {}).get("xai_result") or {}).get("context") or {}
        per_sample[k] = {"blocked": any(k == b for b, _ in blocked), "cold_start": t.get("cold_start"),
                         "n_words": xc.get("n_words"), "n_samples": xc.get("n_samples"),  # KernelSHAP: palavras e coalizões
                         **{key: num(t, key) for key in ("attack_s", "promptguard_s", "defense_total_s", "xai_s",
                                                         "xai_offload_s", "xai_restore_s")},
                         **{st: T.by_sample(st).get(k) for st in
                            ("3a_evidence", "3b_figure_en", "3c_qwen_classify", "3c_gemma3_classify", "3d_agreement",
                             "3e_incident", "3g_pdf")}}
    stages = {}
    for r in T.rows:
        if r["sample"] is None:
            stages[r["stage"]] = r["seconds"]
    for st in ("3a_evidence", "3b_figure_en", "3c_qwen_classify", "3c_gemma3_classify", "3d_agreement", "3e_incident",
               "3g_pdf"):
        stages[st + " (sum over samples)"] = T.total(st)
    summary = {
        "run": {"name": name, "dataset": DATASET, "attack": ATTACK, "defense": DEFENSE, "xai": XAI,
                "xai_backend": "captum", "limit": a.limit, "perturbations_per_eval": a.ppe,
                "result": str(result_path), "n_rows": len(rows), "n_blocked": len(blocked),
                "n_reports": len(incs), "fake_llms": a.fake_llms, "skipped_main": a.skip_main,
                "skipped_xai_metrics": a.skip_xai_metrics, **gpu_info(), "finished_at": now_iso()},
        "stage_seconds": stages,
        "xai_metrics_internal_seconds": xai_metrics_internal,
        "llm_vram_peak_gb": vram,
        "per_sample": per_sample,
        "kappa": {k: kappa[k] for k in ("n_valid_pairs", "warning")},
        "total_seconds": total_s,
        "notes": ["main.py: a amostra com cold_start=true inclui carga/aquecimento e não é representativa",
                  "xai_s é só o KernelSHAP (sem offload/restore, que ficam em xai_offload_s e xai_restore_s)",
                  "3c_*_load é pago uma vez por modelo; 3c_*_classify inclui retries do JSON inválido"],
    }
    (out_root / "pipeline_latency.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    f = lambda v: f"{v:.3f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else "—"  # noqa: E731
    lines = [f"Pipeline {name}: {len(rows)} linhas -> {len(blocked)} bloqueadas -> {len(incs)} relatórios"
             + (" [LLMs FALSOS]" if a.fake_llms else ""), "",
             "Etapas (s):", fmt_table([[k, f(v)] for k, v in stages.items()] + [["TOTAL", f(total_s)]],
                                      ["etapa", "segundos"])]
    if xai_metrics_internal:
        lines += ["", "Internos do xai_metrics.py (s):",
                  fmt_table([[k, f(v)] for k, v in flatten_seconds(xai_metrics_internal).items()], ["etapa", "segundos"])]
    cols = ["attack_s", "promptguard_s", "xai_s", "3a_evidence", "3b_figure_en", "3c_qwen_classify",
            "3c_gemma3_classify", "3e_incident", "3g_pdf"]
    lines += ["", "Por amostra (s):", fmt_table(
        [[k + ("*" if v["cold_start"] else ""), "sim" if v["blocked"] else "não", *[f(v[c]) for c in cols]]
         for k, v in per_sample.items()], ["amostra", "bloq.", *cols]), "* = cold start",
        "", format_report(kappa)]
    text = "\n".join(lines)
    (out_root / "pipeline_latency.txt").write_text(text + "\n", encoding="utf-8")
    (out_root / "dev_summary.md").write_text(render_dev_summary(vom, kappa, summary, name), encoding="utf-8")
    print("\n" + text)
    print(f"\nRelatórios: {reports}\nLatências:  {out_root / 'pipeline_latency.json'}\nResumo dev: {out_root / 'dev_summary.md'}")


if __name__ == "__main__":
    main()
