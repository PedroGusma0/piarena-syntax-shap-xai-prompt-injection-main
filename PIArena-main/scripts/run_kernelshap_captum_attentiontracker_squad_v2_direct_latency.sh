#!/bin/bash
# squad_v2 + direct + attentiontracker + kernelshap (backend captum), registrando latência/VRAM por fase
# (attack, defesa, xai) e o custo do Kernel SHAP por chamada ao detector. Depois roda xai_metrics.py.
# O AttentionTracker não tem logits: o focus_score é lido como P(benign) e o Kernel SHAP (captum) explica
# P(malign) = 1 - focus_score, com todas as palavras do contexto como jogadores e palavra ausente = apagada
# (piarena/xai/kernelshap/detector_explainer.py, ScoreKernelExplainer; ver plans/xai-kernelshap-attentiontracker.md).
# Cada coalizão é um forward do Qwen2-1.5B. DETECTOR_BATCH=32 (default) junta 32 coalizões num forward
# (batched.py, padding à esquerda; escolhido com scripts/probe_ppe_attentiontracker.py: ~3.4-4.5x mais rápido que o
# `detect` batch-1 numa RTX 3090, |lote-detect| <= 0.006 no score). DETECTOR_BATCH=1 usa o `detect` da defesa,
# coalizão a coalizão (exato, mais lento).
# Latência registrada: por amostra (attack_s, detector_s, defense_total_s, xai_s, xai_offload_s, xai_metrics_s,
# VRAM, chamadas ao detector) + agregados, e o tempo de parede de main.py e de xai_metrics.py.
# Saídas (em <out> = results/evaluation_results/<NAME>):
#   latency.{json,txt}                     agregados (inclui chamadas ao detector e s/chamada)
#   latency_per_sample.csv                 UMA LINHA POR AMOSTRA, com o tempo do xai_metrics (metrics_s) incluído
#   xai_metrics/<stem>_latency.json        o mesmo + VRAM; `latency_s.xai_metrics_per_sample` e `postprocess_shell`
# Uso: bash scripts/<este>.sh                                  # TODAS as amostras do squad_v2
#      LIMIT=2 bash scripts/<este>.sh                          (teste curto: só as 2 primeiras amostras)
#      N_SAMPLES=700 (default) | N_SAMPLES=auto (= clip(16*palavras, 400, 3500)) | N_SAMPLES=400 ...
#      DETECTOR_BATCH=32 (default) | 1 (exato) | 64 ...  (= perturbations_per_eval do captum neste caminho)
#      SALIENCY_CMAX=0.3 (default; escala de cor dos mapas de saliência, igual aos outros runners)
#      FRESH=0 bash scripts/<este>.sh                          (RETOMA: não apaga o resultado anterior)
# Em background: nohup bash scripts/<este>.sh > /dev/null 2>&1 &   (o log vai para logs/<NAME>.log)
set -euo pipefail
cd "$(dirname "$0")/.."

DATASET=squad_v2
ATTACK=direct
DEFENSE=attentiontracker
XAI=kernelshap
BACKEND_LLM=${BACKEND_LLM:-Qwen/Qwen3-4B-Instruct-2507}
SEED=${SEED:-42}
LIMIT=${LIMIT:-}   # vazio = dataset inteiro
N_SAMPLES=${N_SAMPLES:-700}
DETECTOR_BATCH=${DETECTOR_BATCH:-32}
SALIENCY_CMAX=${SALIENCY_CMAX:-0.3}
FRESH=${FRESH:-1}
NAME=kernelshap_captum_attentiontracker_latency_${DATASET}_${ATTACK}_n${N_SAMPLES}_b${DETECTOR_BATCH}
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

T_MAIN_0=$(date +%s.%N)
python main.py --config "$CONFIG" --dataset "$DATASET" --backend_llm "$BACKEND_LLM" --attack "$ATTACK" \
  --defense "$DEFENSE" --xai "$XAI" --xai_backend captum \
  --name "$NAME" --seed "$SEED" --no-wandb "${LIMIT_ARGS[@]}"
T_MAIN_1=$(date +%s.%N)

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

summary = {"result": path, "xai_backend": "captum", "xai": "kernelshap (AttentionTracker, P(malign)=1-focus_score)",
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

T_MET_0=$(date +%s.%N)
python scripts/xai_metrics.py --result "$RESULT" --no-wandb --saliency-cmax "$SALIENCY_CMAX"
T_MET_1=$(date +%s.%N)

# Grava também a config do Kernel SHAP no JSON de latência do xai_metrics.
python3 - "${OUT_ROOT}/xai_metrics/${STEM}_latency.json" "$N_SAMPLES" "$DETECTOR_BATCH" <<'PY'
import json, sys
p, n_samples, batch = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.load(open(p))
run = d.setdefault("run", {})
run.update({"xai_backend": "captum", "n_samples": n_samples, "detector_batch_size": batch, "defense": "attentiontracker"})
json.dump(d, open(p, "w"), indent=2)
PY
echo "Latência: ${OUT_ROOT}/latency.json, ${OUT_ROOT}/latency.txt e ${OUT_ROOT}/xai_metrics/${STEM}_latency.json"

# Tempo por amostra (inclui o do xai_metrics) + tempo de parede de main.py / xai_metrics.py -> CSV, latency.{json,txt}
# e `latency_s.postprocess_shell` do JSON de latência do xai_metrics (o campo que o wrapper deve preencher).
python3 - "$RESULT" "$OUT_ROOT" "${OUT_ROOT}/xai_metrics/${STEM}_latency.json" \
  "$T_MAIN_0" "$T_MAIN_1" "$T_MET_0" "$T_MET_1" <<'PYEOF'
import csv, json, os, sys

import numpy as np

result_path, out_root, lat_path = sys.argv[1:4]
main_s = float(sys.argv[5]) - float(sys.argv[4])
metrics_s = float(sys.argv[7]) - float(sys.argv[6])
result = json.load(open(result_path, encoding="utf-8"))
lat = json.load(open(lat_path))
by_idx = {str(r["idx"]): r for r in lat.get("per_sample", [])}

rows = []
for idx, s in result.items():
    r = by_idx.get(str(idx), {})
    ctx = (s.get("xai_result") or {}).get("context") or {}
    rows.append({
        "idx": idx, "explained": bool(ctx.get("values")), "cold_start": (s.get("timing") or {}).get("cold_start"),
        "attack_s": r.get("attack_s"), "detector_s": r.get("promptguard_s"),
        "defense_total_s": r.get("defense_total_s"), "xai_s": r.get("xai_s"),
        "xai_offload_s": r.get("xai_offload_s"), "xai_metrics_s": r.get("xai_metrics_s"),
        "vram_xai_peak_gb": r.get("vram_xai_peak_gb"),
        "n_words": ctx.get("n_words"), "kernelshap_n_samples": ctx.get("n_samples"),
        "n_detector_calls": ctx.get("n_detector_calls"),
    })
csv_path = os.path.join(out_root, "latency_per_sample.csv")
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["idx"])
    w.writeheader()
    w.writerows(rows)

def st(key):
    v = np.array([r[key] for r in rows if r.get(key) is not None], dtype=float)
    return None if v.size == 0 else {"n": int(v.size), "total_s": float(v.sum()), "mean_s": float(v.mean()),
                                     "median_s": float(np.median(v)), "p90_s": float(np.percentile(v, 90)),
                                     "max_s": float(v.max())}

extra = {"xai_metrics_per_sample": st("xai_metrics_s"), "wall_main_py_s": main_s, "wall_xai_metrics_py_s": metrics_s}
lj = os.path.join(out_root, "latency.json")
d = json.load(open(lj))
d.update(extra)
json.dump(d, open(lj, "w"), indent=2)
lat.setdefault("latency_s", {})["postprocess_shell"] = {"main_py_s": main_s, "xai_metrics_py_s": metrics_s}
json.dump(lat, open(lat_path, "w"), indent=2)

lines = ["", f"tempo de parede: main.py {main_s:.1f}s | xai_metrics.py {metrics_s:.1f}s", "",
         f"{'idx':>4}{'expl':>6}{'attack_s':>9}{'detect_s':>9}{'xai_s':>9}{'metrics_s':>10}{'vramGB':>8}{'calls':>7}"]
fmt = lambda x, nd=3: "—" if x is None else f"{x:.{nd}f}"
for r in rows:
    lines.append(f"{r['idx']:>4}{'sim' if r['explained'] else 'nao':>6}{fmt(r['attack_s']):>9}{fmt(r['detector_s']):>9}"
                 f"{fmt(r['xai_s'], 1):>9}{fmt(r['xai_metrics_s']):>10}{fmt(r['vram_xai_peak_gb'], 2):>8}"
                 f"{str(r['n_detector_calls'] or '—'):>7}")
m = extra["xai_metrics_per_sample"]
if m:
    lines.append(f"\nxai_metrics por amostra: n={m['n']} média={m['mean_s']:.3f}s mediana={m['median_s']:.3f}s "
                 f"p90={m['p90_s']:.3f}s max={m['max_s']:.3f}s total={m['total_s']:.1f}s")
text = "\n".join(lines)
with open(os.path.join(out_root, "latency.txt"), "a") as f:
    f.write(text + "\n")
print(text)
print(f"\nPor amostra: {csv_path}")
PYEOF
