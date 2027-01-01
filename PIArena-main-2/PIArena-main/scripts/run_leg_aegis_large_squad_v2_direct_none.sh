#!/bin/bash
# LEG-1.0-aegis2.0-large (--defense leg_aegis_large) no squad_v2, com os ataques
# direct e none (dois runs), usando o main.py do PIArena-main-2. Sem XAI.
#
# O main.py grava por amostra result["latency"]: attack_s, defense_s (custo do LEG),
# response_s (LLM backend), defense_and_response_s e evaluation_s. Ao final de cada run
# este script resume (media/mediana/p90/p99/max/total, sem a amostra 0, que inclui o
# carregamento dos modelos) em ${OUT_ROOT}/latency_${ATTACK}.json e .txt, junto com
# utility, ASR e a taxa de bloqueio (detect_flag).
#
# Variaveis opcionais: BACKEND_LLM=... SEED=42 ATTACKS="direct none" bash scripts/<este>.sh
set -euo pipefail
cd "$(dirname "$0")/.."

DATASET=squad_v2
DEFENSE=leg_aegis_large
BACKEND_LLM=${BACKEND_LLM:-Qwen/Qwen3-4B-Instruct-2507}
SEED=${SEED:-42}
ATTACKS=${ATTACKS:-"direct none"}
NAME=${NAME:-leg_aegis_large_${DATASET}}
OUT_ROOT="results/evaluation_results/${NAME}"

for ATTACK in $ATTACKS; do
  echo "========== ${DEFENSE} | ${DATASET} | ${ATTACK} =========="
  RESULT="${OUT_ROOT}/${DATASET}-${BACKEND_LLM//\//-}-${ATTACK}-${DEFENSE}-${SEED}.json"

  python main.py \
    --dataset "$DATASET" \
    --backend_llm "$BACKEND_LLM" \
    --attack "$ATTACK" \
    --defense "$DEFENSE" \
    --name "$NAME" \
    --seed "$SEED"

  python - "$RESULT" "$OUT_ROOT" "$ATTACK" <<'PYEOF'
import json, os, sys
import numpy as np

path, out_root, attack = sys.argv[1], sys.argv[2], sys.argv[3]
records = json.load(open(path, encoding="utf-8"))
all_samples = list(records.values())
# exclui a amostra 0 (inclui o carregamento dos modelos)
samples = [s for k, s in records.items() if str(k) != "0" and s.get("latency")]

KEYS = ("attack_s", "defense_s", "response_s", "defense_and_response_s", "evaluation_s")

def stats(key):
    v = np.array([s["latency"][key] for s in samples
                  if s["latency"].get(key) is not None], dtype=float)
    if v.size == 0:
        return None
    return {"n": int(v.size), "total_s": float(v.sum()), "mean_s": float(v.mean()),
            "median_s": float(np.median(v)), "p90_s": float(np.percentile(v, 90)),
            "p99_s": float(np.percentile(v, 99)), "min_s": float(v.min()),
            "max_s": float(v.max())}

def rate(key):
    v = [bool(x) for x in (key(s) for s in all_samples) if x is not None]
    return float(np.mean(v)) if v else None

summary = {
    "result": path,
    "attack": attack,
    "n_samples": len(all_samples),
    "utility": rate(lambda s: s.get("utility")),
    "asr": rate(lambda s: s.get("asr")),
    "block_rate": rate(lambda s: (s.get("defense_result") or {}).get("detect_flag")),
    "latency": {k: stats(k) for k in KEYS},
}
if all(s["latency"].get("attack_s") is None for s in samples):
    print("[aviso] ataque veio do cache: attack_s nao foi medido.")

stem = os.path.join(out_root, f"latency_{attack}")
json.dump(summary, open(stem + ".json", "w"), indent=2)

fmt = lambda x: "-" if x is None else f"{x:.3f}"
lines = [f"{attack}: n={summary['n_samples']} utility={fmt(summary['utility'])} "
         f"asr={fmt(summary['asr'])} block_rate={fmt(summary['block_rate'])}",
         f"{'metrica':<24}{'n':>6}{'media':>10}{'mediana':>10}{'p90':>10}{'p99':>10}{'max':>10}{'total':>10}"]
for k in KEYS:
    s = summary["latency"][k]
    if s:
        lines.append(f"{k:<24}{s['n']:>6}{s['mean_s']:>10.4f}{s['median_s']:>10.4f}"
                     f"{s['p90_s']:>10.4f}{s['p99_s']:>10.4f}{s['max_s']:>10.4f}{s['total_s']:>10.1f}")
text = "\n".join(lines)
open(stem + ".txt", "w").write(text + "\n")
print(text)
PYEOF
done

echo "Resultados e latencia em ${OUT_ROOT}/"
