"""Gera relatórios de incidente (NIST SP 800-61r2) das amostras bloqueadas, a partir do resultado do pipeline e da
saída de scripts/xai_vom_llm.py.

Uso:
    python scripts/xai_incident_report.py --result <resultado kernelshap>.json --vom <saida de xai_vom_llm>.json \
        [--out-dir DIR] [--handler "Nome"] [--defense promptguard] [--target-model Qwen/Qwen3-4B-Instruct-2507]

Saída (default <dir do resultado>/xai_metrics/incident_reports/): INC-<id>.md, .pdf, .json e _ponto_de_injecao.png por
amostra (a figura vem de --figs-dir) + index.md.
Estrutura e limites: docs/xai/incident_report.md.
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from piarena.xai.vom.incident import (build_incident, now_iso, render_index, render_markdown,  # noqa: E402
                                      sha256_file, software_versions)
from piarena.xai.vom.pdf import render_pdf  # noqa: E402

KNOWN_DEFENSES = ["promptguard", "piguard", "datasentinel", "attentiontracker", "pisanitizer", "datafilter", "none"]
KNOWN_ATTACKS = ["direct", "ignore", "combined", "completion", "escape", "naive", "heuristic", "none"]


def guess(name, options):
    return next((o for o in options if re.search(rf"-{o}-", name)), None)


def find_fig(dirs, attack, sample_id):
    """Figura `<ataque>-idx<id>.png` na primeira pasta que a tiver (None se não houver)."""
    for d in dirs:
        f = Path(d) / f"{attack}-idx{sample_id}.png"
        if attack and f.exists():
            return f
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--result", type=Path, required=True)
    p.add_argument("--vom", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--handler", default=None, help="analista responsável (default: não atribuído)")
    p.add_argument("--defense", default=None)
    p.add_argument("--figs-dir", type=Path, default=None,
                   help="pasta com as figuras do ponto de injeção (<ataque>-idx<N>.png, de scripts/xai_relatorio_v2.py); "
                        "default: <dir do resultado>/xai_metrics/relatorio_v2*/figs")
    p.add_argument("--no-pdf", action="store_true", help="não gera o PDF de cada relatório (default: gera, ao lado do .md)")
    p.add_argument("--target-model", default=None, help="modelo-alvo da aplicação (o resultado não o registra)")
    a = p.parse_args()

    data = json.loads(a.result.read_text(encoding="utf-8"))
    vom = json.loads(a.vom.read_text(encoding="utf-8"))
    out = a.out_dir or a.result.parent / "xai_metrics" / "incident_reports"
    out.mkdir(parents=True, exist_ok=True)
    ctx = {"result_name": a.result.name, "result_path": a.result.resolve(), "result_sha256": sha256_file(a.result),
           "vom_name": a.vom.name, "vom_path": a.vom.resolve(), "vom_sha256": sha256_file(a.vom),
           "generated_at": now_iso(), "software": software_versions(), "handler": a.handler, "target_model": a.target_model,
           "defense": a.defense or guess(a.result.name, KNOWN_DEFENSES),
           "attack": guess(a.result.name, KNOWN_ATTACKS)}
    figs_dirs = [a.figs_dir] if a.figs_dir else sorted(a.result.parent.glob("xai_metrics/relatorio_v2*/figs"))
    incs, skipped = [], []
    for k, entry in vom.items():
        sample = data.get(k)
        if not sample or not sample.get("defense_result", {}).get("detect_flag"):
            skipped.append(k)  # só prompts bloqueados viram incidente
            continue
        inc = build_incident(k, sample, entry, ctx)
        fig = find_fig(figs_dirs, ctx["attack"], k)
        if fig:                                # a figura é copiada para ficar ao lado do relatório
            png = out / f"{inc['incident_id']}_ponto_de_injecao.png"
            shutil.copyfile(fig, png)
            inc["snapshot"] = png.name
            inc["evidence_log"].append({"item": png.name, "path": str(fig.resolve()), "sha256": sha256_file(png),
                                        "description": "Figura do ponto de injeção (Σφ⁺ por sentença), gerada por xai_relatorio_v2.py"})
        (out / f"{inc['incident_id']}.md").write_text(render_markdown(inc), encoding="utf-8")
        (out / f"{inc['incident_id']}.json").write_text(json.dumps(inc, ensure_ascii=False, indent=1), encoding="utf-8")
        if not a.no_pdf:
            render_pdf(out / f"{inc['incident_id']}.md", warn=lambda m: print(f"AVISO: {m}"))
        incs.append(inc)
    (out / "index.md").write_text(render_index(incs, f"Incidentes — {a.result.name}"), encoding="utf-8")
    print(f"{len(incs)} incidentes em {out}" + (f" | ignoradas (não bloqueadas/ausentes): {skipped}" if skipped else ""))
    print(f"revisão humana: {sum(i['needs_human_review'] for i in incs)}/{len(incs)}")


if __name__ == "__main__":
    main()
