#!/bin/bash
# Experimento "jogadores = grupos": squad_v2 (todos os prompts) + direct + promptguard + kernelshap
# (backend captum, scope all), em duas runs que diferem só em QUEM É O JOGADOR do jogo de Shapley:
#   run 1 (sentenca): uma sentença por jogador, quebrada em ". ! ?"      (--xai_group_by sentence)
#   run 2 (chunk90):  blocos de ~90 CARACTERES por jogador, sem pontuação (--xai_group_by chunk --xai_group_size 90)
# Para cada run: latência por fase (attack, promptguard, xai), xai_metrics.py (mapas de saliência
# saliency_maps.html + Fidelity/acc@1) e, no fim, os pontos de injeção por jogador de cada run + um
# .md comparativo (xai_group_injection_points.py). As duas runs geram os MESMOS contextos injetados
# (a posição da injeção é determinística por prompt: random.seed(num_sentences) em piarena.utils.inject).
#
# Saídas (por run):  results/evaluation_results/<NAME>/{latency.json,latency.txt,xai_metrics/...}
# Comparativo:       results/evaluation_results/kernelshap_captum_promptguard_group_players_squad_v2_direct/group_injection/
# Uso: bash scripts/run_kernelshap_captum_promptguard_squad_v2_direct_group_players.sh
#      LIMIT=5 bash scripts/<este>.sh      (smoke test)   |   CHUNK=90 PPE=8 SEED=42 (parâmetros)
set -euo pipefail
cd "$(dirname "$0")/.."

DATASET=squad_v2
ATTACK=direct
DEFENSE=promptguard
XAI=kernelshap
BACKEND_LLM=${BACKEND_LLM:-Qwen/Qwen3-4B-Instruct-2507}
SEED=${SEED:-42}
PPE=${PPE:-8}
CHUNK=${CHUNK:-90}
LIMIT_ARGS=()
[ -n "${LIMIT:-}" ] && LIMIT_ARGS=(--limit "$LIMIT")

BASE=kernelshap_captum_promptguard_group_players_${DATASET}_${ATTACK}
COMPARE_DIR="results/evaluation_results/${BASE}/group_injection"
mkdir -p logs "$COMPARE_DIR"
exec > >(tee -a "logs/${BASE}.log") 2>&1

latency_summary() {  # latency_summary <result.json> <out_root>
python - "$1" "$2" "$PPE" <<'PYEOF'
import json, os, sys
import numpy as np
path, out_root, ppe = sys.argv[1], sys.argv[2], int(sys.argv[3])
all_samples = list(json.load(open(path, encoding="utf-8")).values())
samples = [s for s in all_samples if not (s.get("timing") or {}).get("cold_start")] or all_samples
KEYS = ("attack_s", "promptguard_s", "xai_s", "defense_total_s")
def stats(key):
    v = np.array([s["timing"][key] for s in samples if (s.get("timing") or {}).get(key) is not None], dtype=float)
    if v.size == 0:
        return None
    return {"n": int(v.size), "total_s": float(v.sum()), "mean_s": float(v.mean()), "median_s": float(np.median(v)),
            "p90_s": float(np.percentile(v, 90)), "min_s": float(v.min()), "max_s": float(v.max())}
summary = {"result": path, "xai_backend": "captum", "perturbations_per_eval": ppe, **{k: stats(k) for k in KEYS}}
json.dump(summary, open(os.path.join(out_root, "latency.json"), "w"), indent=2)
lines = [f"perturbations_per_eval={ppe} (backend captum); amostras sem cold_start: {len(samples)}",
         f"{'metrica':<17}{'n':>5}{'media':>10}{'mediana':>10}{'p90':>10}{'min':>10}{'max':>10}{'total':>10}"]
for k in KEYS:
    s = summary[k]
    if s:
        lines.append(f"{k:<17}{s['n']:>5}{s['mean_s']:>10.3f}{s['median_s']:>10.3f}{s['p90_s']:>10.3f}"
                     f"{s['min_s']:>10.3f}{s['max_s']:>10.3f}{s['total_s']:>10.1f}")
text = "\n".join(lines)
open(os.path.join(out_root, "latency.txt"), "w").write(text + "\n")
print(text)
PYEOF
}

run_one() {  # run_one <label> <group_by> [extra main.py args...]
  local label="$1" group_by="$2"; shift 2
  local name="${BASE}_${label}"
  local out_root="results/evaluation_results/${name}"
  local result="${out_root}/${DATASET}-${BACKEND_LLM//\//-}-${ATTACK}-${DEFENSE}-${XAI}-${SEED}.json"
  echo "=== run ${label}: group_by=${group_by} ($*) ==="
  # Run limpo: o resume do main.py pularia amostras e invalidaria os tempos.
  rm -f "$result" "${out_root}/tmp_attack_results/${DATASET}-${BACKEND_LLM//\//-}-${ATTACK}-${DEFENSE}-${SEED}.json"
  python main.py --dataset "$DATASET" --backend_llm "$BACKEND_LLM" --attack "$ATTACK" \
    --defense "$DEFENSE" --xai "$XAI" --xai_backend captum --xai_scope all \
    --xai_group_by "$group_by" "$@" \
    --xai_perturbations_per_eval "$PPE" \
    --name "$name" --seed "$SEED" --no-wandb "${LIMIT_ARGS[@]}"
  latency_summary "$result" "$out_root"
  # Mapas de saliência (saliency_maps.html, shap.plots.text) + Fidelity/acc@1, com o MESMO agrupamento.
  python scripts/xai_metrics.py --result "$result" --no-wandb
  RESULTS+=("$result"); LABELS+=("$label")
}

RESULTS=(); LABELS=()
run_one sentenca sentence
run_one "chunk${CHUNK}" chunk --xai_group_size "$CHUNK" --xai_group_unit chars

python scripts/xai_group_injection_points.py --result "${RESULTS[@]}" --label "${LABELS[@]}" --out-dir "$COMPARE_DIR"
echo "Comparativo + pontos de injeção: ${COMPARE_DIR}/group_injection_comparison.md"
for r in "${RESULTS[@]}"; do echo "Saliência: $(dirname "$r")/xai_metrics/plots/$(basename "${r%.json}")/saliency_maps.html"; done
