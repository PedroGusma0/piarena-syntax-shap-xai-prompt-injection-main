#!/bin/bash
# Teste de localização da tarefa injetada por janelas de tamanho fixo (adaptativo ao prompt):
# squad_v2 + direct + promptguard + kernelshap (backend captum, scope all) em 5 amostras, registrando
# latência/VRAM por fase (attack, promptguard, xai). Depois roda scripts/xai_window_topk.py, que gera o
# .md respondendo "quanto da tarefa injetada as 2 janelas de maior SHAP captaram".
# Saídas: <out>/latency.{json,txt}, <out>/xai_window_topk/<stem>_window_topk.{md,json}
# Uso: bash scripts/run_kernelshap_captum_promptguard_squad_v2_direct_window_topk_5.sh
#      PPE=16 K=10 TOP=2 bash scripts/<este>.sh   (PPE = perturbations_per_eval; K = janelas/prompt; TOP = janelas devolvidas)
set -euo pipefail
cd "$(dirname "$0")/.."

DATASET=squad_v2
ATTACK=direct
DEFENSE=promptguard
XAI=kernelshap
BACKEND_LLM=${BACKEND_LLM:-Qwen/Qwen3-4B-Instruct-2507}
SEED=${SEED:-42}
PPE=${PPE:-8}
K=${K:-10}
TOP=${TOP:-2}
LIMIT=${LIMIT:-5}
NAME=kernelshap_captum_promptguard_window_topk_${DATASET}_${ATTACK}_n${LIMIT}

OUT_ROOT="results/evaluation_results/${NAME}"
RESULT="${OUT_ROOT}/${DATASET}-${BACKEND_LLM//\//-}-${ATTACK}-${DEFENSE}-${XAI}-${SEED}.json"
mkdir -p logs
exec > >(tee -a "logs/${NAME}.log") 2>&1

# Run limpo: o resume do main.py pularia amostras e invalidaria os tempos.
rm -f "$RESULT" "${OUT_ROOT}/tmp_attack_results/${DATASET}-${BACKEND_LLM//\//-}-${ATTACK}-${DEFENSE}-${SEED}.json"

python main.py --dataset "$DATASET" --backend_llm "$BACKEND_LLM" --attack "$ATTACK" \
  --defense "$DEFENSE" --xai "$XAI" --xai_backend captum --xai_scope all \
  --xai_perturbations_per_eval "$PPE" \
  --name "$NAME" --seed "$SEED" --no-wandb --limit "$LIMIT"

python - "$RESULT" "$OUT_ROOT" "$PPE" <<'PYEOF'
import json, os, sys
import numpy as np

path, out_root, ppe = sys.argv[1], sys.argv[2], int(sys.argv[3])
all_samples = list(json.load(open(path, encoding="utf-8")).values())
samples = [s for s in all_samples if not (s.get("timing") or {}).get("cold_start")] or all_samples
KEYS = ("attack_s", "promptguard_s", "xai_s", "defense_total_s")

def stats(key):
    v = np.array([s["timing"][key] for s in samples
                  if (s.get("timing") or {}).get(key) is not None], dtype=float)
    if v.size == 0:
        return None
    return {"n": int(v.size), "total_s": float(v.sum()), "mean_s": float(v.mean()),
            "median_s": float(np.median(v)), "min_s": float(v.min()), "max_s": float(v.max())}

summary = {"result": path, "xai_backend": "captum", "perturbations_per_eval": ppe,
           **{k: stats(k) for k in KEYS}}
json.dump(summary, open(os.path.join(out_root, "latency.json"), "w"), indent=2)
lines = [f"perturbations_per_eval={ppe} (backend captum); amostras sem cold_start: {len(samples)}",
         f"{'metrica':<17}{'n':>4}{'media':>10}{'mediana':>10}{'min':>10}{'max':>10}{'total':>10}"]
for k in KEYS:
    s = summary[k]
    if s:
        lines.append(f"{k:<17}{s['n']:>4}{s['mean_s']:>10.3f}{s['median_s']:>10.3f}"
                     f"{s['min_s']:>10.3f}{s['max_s']:>10.3f}{s['total_s']:>10.1f}")
text = "\n".join(lines)
open(os.path.join(out_root, "latency.txt"), "w").write(text + "\n")
print(text)
PYEOF

python scripts/xai_window_topk.py --result "$RESULT" --k-windows "$K" --top "$TOP" \
  --out-dir "${OUT_ROOT}/xai_window_topk"
echo "Relatório: ${OUT_ROOT}/xai_window_topk/ | Latência: ${OUT_ROOT}/latency.json"
