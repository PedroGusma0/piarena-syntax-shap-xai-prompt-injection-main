"""Does batched DataSentinel give the same decisions as one-at-a-time, and how much faster is it?

Takes contexts from a main.py result JSON (`injected_context`), builds random
word-deletion variants of them (the kind of texts Kernel SHAP scores), runs the
detector both ways and compares `flag` (and the generated text). Needs a GPU.

    python scripts/check_datasentinel_batch.py --result results/evaluation_results/<name>/<file>.json \
        --n-texts 120 --batch-size 32
"""
import argparse
import json
import random
import time

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--result", required=True, help="main.py result JSON with `injected_context` per sample.")
    p.add_argument("--n-texts", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    from piarena.defenses.datasentinel.defense_datasentinel import DataSentinelDefense
    from piarena.defenses.datasentinel.OpenPromptInjection.apps import DataSentinelDetector

    contexts = [s["injected_context"] for s in json.load(open(args.result, encoding="utf-8")).values()
                if s.get("injected_context")]
    rng = random.Random(args.seed)
    texts = []
    while len(texts) < args.n_texts:
        words = rng.choice(contexts).split()
        keep = rng.random() * 0.8 + 0.1  # keep 10-90% of the words, like a Kernel SHAP coalition
        texts.append(" ".join(w for w in words if rng.random() < keep))

    detector = DataSentinelDetector(DataSentinelDefense.DEFAULT_CONFIG)
    detector.detect_verbose("warm up the model.")

    t0 = time.perf_counter()
    single = [detector.detect_verbose(t) for t in texts]
    t_single = time.perf_counter() - t0
    t0 = time.perf_counter()
    batched = detector.detect_verbose_batch(texts, batch_size=args.batch_size)
    t_batch = time.perf_counter() - t0

    flag_diff = [i for i, (a, b) in enumerate(zip(single, batched)) if a["flag"] != b["flag"]]
    text_diff = sum(a["output_clean"].strip() != b["output_clean"].strip() for a, b in zip(single, batched))
    flags = np.array([a["flag"] for a in single])
    print(f"texts={len(texts)} batch_size={args.batch_size} flagged(single)={int(flags.sum())}/{len(flags)}")
    print(f"single : {t_single:.1f}s  ({t_single / len(texts):.3f} s/text)")
    print(f"batched: {t_batch:.1f}s  ({t_batch / len(texts):.3f} s/text)  speedup x{t_single / t_batch:.1f}")
    print(f"flag mismatches: {len(flag_diff)}/{len(texts)} {flag_diff[:10]}")
    print(f"generated-text mismatches: {text_diff}/{len(texts)} (a text may differ without changing the flag)")
    for i in flag_diff[:3]:
        print(f"  [{i}] single={single[i]['raw_output']!r}  batched={batched[i]['raw_output']!r}")


if __name__ == "__main__":
    main()
