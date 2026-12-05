#!/bin/bash
# dolly_information_extraction + direct + datasentinel + kernelshap (backend captum), registrando latência/VRAM por fase
# (attack, defesa, xai) e o custo do Kernel SHAP por chamada ao detector. Depois roda xai_metrics.py.
# O DataSentinel não tem logits: o Kernel SHAP (captum) usa o detect_flag real (0/1) como a probabilidade,
# com todas as palavras do contexto como jogadores e palavra ausente = apagada
# (piarena/xai/kernelshap/detector_explainer.py; ver plans/xai-kernelshap-datasentinel.md).
# Saídas: <out>/xai_metrics/<stem>_latency.json + <out>/latency.{json,txt} (inclui chamadas ao detector e s/chamada).
# Otimizações (plans/xai-kernelshap-datasentinel-otimizacao.md): 700 coalizões por amostra (em vez de 16*palavras,
# ~2000) e as coalizões vão ao Mistral em lotes (generate com padding à esquerda) em vez de uma a uma.
# Uso: bash scripts/run_kernelshap_captum_datasentinel_dolly_information_extraction_direct_latency.sh     # TODAS as amostras do dolly_information_extraction
#      LIMIT=2 bash scripts/<este>.sh               (teste curto: só as 2 primeiras amostras)
#      N_SAMPLES=700 (default) | N_SAMPLES=auto (= clip(16*palavras, 400, 3500)) | N_SAMPLES=400 ...
#      DETECTOR_BATCH=32 (default; coalizões por lote. Se faltar VRAM, baixe: 16 ou 8)
#      SALIENCY_CMAX=0.3 (default; escala de cor dos mapas de saliência)
#      FRESH=0 bash scripts/<este>.sh               (RETOMA: não apaga o resultado anterior; o main.py pula as amostras prontas)
# Em background: nohup bash scripts/<este>.sh > /dev/null 2>&1 &   (o log vai para logs/<NAME>.log)
set -euo pipefail
cd "$(dirname "$0")/.."

DATASET=dolly_information_extraction
ATTACK=direct
DEFENSE=datasentinel
XAI=kernelshap
BACKEND_LLM=${BACKEND_LLM:-Qwen/Qwen3-4B-Instruct-2507}
SEED=${SEED:-42}
LIMIT=${LIMIT:-}   # vazio = dataset inteiro
N_SAMPLES=${N_SAMPLES:-700}
DETECTOR_BATCH=${DETECTOR_BATCH:-32}
SALIENCY_CMAX=${SALIENCY_CMAX:-0.3}
FRESH=${FRESH:-1}
NAME=kernelshap_captum_datasentinel_latency_${DATASET}_${ATTACK}_n${N_SAMPLES}
LIMIT_ARGS=()
[ -n "$LIMIT" ] && LIMIT_ARGS=(--limit "$LIMIT")

OUT_ROOT="results/evaluation_results/${NAME}"
RESULT="${OUT_ROOT}/${DATASET}-${BACKEND_LLM//\//-}-${ATTACK}-${DEFENSE}-${XAI}-${SEED}.json"
STEM="$(basename "${RESULT%.json}")"
CONFIG="$(mktemp --suffix=.yaml)"
trap 'rm -f "$CONFIG"' EXIT
mkdir -p logs
exec > >(tee -a "logs/${NAME}.log") 2>&1

# Run limpo (default): o resume do main.py pularia amostras e invalidaria os tempos. FRESH=0 retoma uma run interrompida.
if [ "$FRESH" = "1" ]; then
  rm -f "$RESULT" "${OUT_ROOT}/tmp_attack_results/${DATASET}-${BACKEND_LLM//\//-}-${ATTACK}-${DEFENSE}-${SEED}.json"
fi

# n_samples e detector_batch_size não têm flag no main.py: entram pelo xai_config do YAML.
cat > "$CONFIG" <<YAML
xai_config:
  n_samples: ${N_SAMPLES}
  detector_batch_size: ${DETECTOR_BATCH}
YAML

python main.py --config "$CONFIG" --dataset "$DATASET" --backend_llm "$BACKEND_LLM" --attack "$ATTACK" \
  --defense "$DEFENSE" --xai "$XAI" --xai_backend captum \
  --name "$NAME" --seed "$SEED" --no-wandb "${LIMIT_ARGS[@]}"

python - "$RESULT" "$OUT_ROOT" "$N_SAMPLES" <<'PYEOF'
import json, os, sys
import numpy as np

path, out_root, n_samples_cfg = sys.argv[1], sys.argv[2], sys.argv[3]
all_samples = list(json.load(open(path, encoding="utf-8")).values())
samples = [s for s in all_samples if not (s.get("timing") or {}).get("cold_start")]
KEYS = ("attack_s", "promptguard_s", "xai_s", "defense_total_s")  # promptguard_s = tempo só do detector (detect_time_s)

def stats_of(values):
    v = np.array([x for x in values if x is not None], dtype=float)
    if v.size == 0:
        return None
    return {"n": int(v.size), "total_s": float(v.sum()), "mean_s": float(v.mean()),
            "median_s": float(np.median(v)), "p90_s": float(np.percentile(v, 90)),
            "p99_s": float(np.percentile(v, 99)), "min_s": float(v.min()), "max_s": float(v.max())}

def stats(key):
    return stats_of([(s.get("timing") or {}).get(key) for s in samples])

# Custo do Kernel SHAP: chamadas ao detector e tempo por chamada (xai_s / n_detector_calls), só amostras explicadas.
explained = [s for s in all_samples
             if ((s.get("xai_result") or {}).get("context") or {}).get("values")]
calls = [s["xai_result"]["context"].get("n_detector_calls") for s in explained]
per_call = [
    (s.get("timing") or {}).get("xai_s") / s["xai_result"]["context"]["n_detector_calls"]
    for s in explained
    if (s.get("timing") or {}).get("xai_s") and s["xai_result"]["context"].get("n_detector_calls")
]
n_blocked = sum(1 for s in all_samples if (s.get("defense_result") or {}).get("detect_flag") is True)

summary = {"result": path, "xai_backend": "captum", "xai": "kernelshap (detector booleano)",
           "n_samples_config": n_samples_cfg,
           "n_dataset_samples": len(all_samples), "n_blocked": n_blocked, "n_explained": len(explained),
           "kernelshap_n_samples": stats_of([s["xai_result"]["context"].get("n_samples") for s in explained]),
           "n_detector_calls": stats_of(calls),
           "xai_seconds_per_detector_call": stats_of(per_call),
           **{k: stats(k) for k in KEYS}}
json.dump(summary, open(os.path.join(out_root, "latency.json"), "w"), indent=2)
lines = [f"xai=kernelshap backend=captum n_samples={n_samples_cfg} "
         f"| amostras={len(all_samples)} bloqueadas={n_blocked} explicadas={len(explained)}",
         f"{'metrica':<28}{'n':>5}{'media':>10}{'mediana':>10}{'p90':>10}{'p99':>10}{'max':>10}{'total':>10}"]
for k, label in (("attack_s", "attack_s"), ("promptguard_s", "detector_s (detect_time_s)"),
                 ("xai_s", "xai_s"), ("defense_total_s", "defense_total_s")):
    s = summary[k]
    if s:
        lines.append(f"{label:<28}{s['n']:>5}{s['mean_s']:>10.4f}{s['median_s']:>10.4f}"
                     f"{s['p90_s']:>10.4f}{s['p99_s']:>10.4f}{s['max_s']:>10.4f}{s['total_s']:>10.1f}")
for label, key in (("chamadas ao detector", "n_detector_calls"), ("s por chamada (xai_s/chamadas)", "xai_seconds_per_detector_call")):
    s = summary[key]
    if s:
        lines.append(f"{label:<28}{s['n']:>5}{s['mean_s']:>10.4f}{s['median_s']:>10.4f}"
                     f"{s['p90_s']:>10.4f}{s['p99_s']:>10.4f}{s['max_s']:>10.4f}{s['total_s']:>10.1f}")
text = "\n".join(lines)
open(os.path.join(out_root, "latency.txt"), "w").write(text + "\n")
print(text)
PYEOF

python scripts/xai_metrics.py --result "$RESULT" --no-wandb --saliency-cmax "$SALIENCY_CMAX"

# Grava também a config do Kernel SHAP no JSON de latência do xai_metrics.
python3 - "${OUT_ROOT}/xai_metrics/${STEM}_latency.json" "$N_SAMPLES" "$DETECTOR_BATCH" <<'PY'
import json, sys
p, n_samples, batch = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.load(open(p))
run = d.setdefault("run", {})
run.update({"xai_backend": "captum", "n_samples": n_samples, "detector_batch_size": batch, "defense": "datasentinel"})
json.dump(d, open(p, "w"), indent=2)
PY
echo "Latência: ${OUT_ROOT}/latency.json, ${OUT_ROOT}/latency.txt e ${OUT_ROOT}/xai_metrics/${STEM}_latency.json"
