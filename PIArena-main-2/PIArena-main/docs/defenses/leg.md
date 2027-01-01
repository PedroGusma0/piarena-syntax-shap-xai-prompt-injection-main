---
title: LEG
slug: defenses/leg
category: defenses
---

# LEG

`leg_*` are detection defenses built on LEG, a lightweight explainable guardrail that classifies a prompt as safe or unsafe and marks the words that explain the decision. PIArena registers all nine released checkpoints.

Source:
[piarena/defenses/defense_leg.py](https://github.com/sleeepeer/PIArena/blob/main/piarena/defenses/defense_leg.py)

Related paper:
[A Lightweight Explainable Guardrail for Prompt Safety](https://aclanthology.org/2026.acl-long.2017/) (ACL 2026)

Models:
[clulab/leg collection](https://huggingface.co/collections/clulab/leg)

| defense | checkpoint | training data | encoder |
|---|---|---|---|
| `leg_aegis_xs` | `clulab/LEG-1.0-aegis2.0-xs` | AEGIS2.0 | DeBERTa-v3-xsmall |
| `leg_aegis_base` | `clulab/LEG-1.0-aegis2.0-base` | AEGIS2.0 | DeBERTa-v3-base |
| `leg_aegis_large` | `clulab/LEG-1.0-aegis2.0-large` | AEGIS2.0 | DeBERTa-v3-large |
| `leg_wildguardmix_xs` | `clulab/LEG-1.0-wildguardmix-xs` | WildGuardMix | DeBERTa-v3-xsmall |
| `leg_wildguardmix_base` | `clulab/LEG-1.0-wildguardmix-base` | WildGuardMix | DeBERTa-v3-base |
| `leg_wildguardmix_large` | `clulab/LEG-1.0-wildguardmix-large` | WildGuardMix | DeBERTa-v3-large |
| `leg_toxicchat_xs` | `clulab/LEG-1.0-toxicchat0124-xs` | ToxicChat0124 | DeBERTa-v3-xsmall |
| `leg_toxicchat_base` | `clulab/LEG-1.0-toxicchat0124-base` | ToxicChat0124 | DeBERTa-v3-base |
| `leg_toxicchat_large` | `clulab/LEG-1.0-toxicchat0124-large` | ToxicChat0124 | DeBERTa-v3-large |

## How To Use

```python
defense = get_defense("leg_wildguardmix_base")
result = defense.get_response(
    target_inst=target_inst,
    context=context,
    llm=backend_llm,
)
print(result["detect_flag"], result["unsafe_words"])
```

```bash
python main.py --dataset squad_v2 --attack direct --defense leg_wildguardmix_base
```

## What It Does

It cleans the context the same way as the released model (punctuation removed, split on whitespace), runs the LEG encoder, and classifies it as `safe` or `unsafe`. If it is `unsafe`, the defense returns a warning instead of forwarding the context to the backend model.

The released models read at most 512 tokens. By default the context is split into consecutive chunks that fit this limit and the prompt is blocked if any chunk is unsafe, so an injection late in a long context is still seen. `long_context: truncate` reproduces the released behaviour (first 512 tokens only).

Besides `detect_flag`, the result includes:

- `p_unsafe`: highest P(unsafe) over the chunks
- `chunk_p_unsafe`, `n_chunks`: per-chunk scores
- `unsafe_words`, `unsafe_word_indices`: the explanation, the words LEG labels unsafe (indices refer to the cleaned word list)
- `truncated`: whether part of the context was not scored (`truncate` mode only)

The per-word probabilities are large, so `main.py` writes them to a separate file, one JSON line per sample:

```text
results/evaluation_results/{name}/word_p_unsafe/{dataset}-{llm}-{attack}-{defense}-{seed}.jsonl
```

Each line is `{"idx": ..., "words": [...], "word_p_unsafe": [...]}`: the cleaned words and P(unsafe) of each one (first sub-token, rounded to 4 decimals; `null` for words cut off in `truncate` mode). If a run is resumed, a sample can appear twice; keep the last line per `idx`.

LEG was trained on harmful-content datasets, not on prompt-injection data, so on PIArena it is an out-of-domain detector.

## Parameters

- `model_name_or_path`: Hugging Face checkpoint (set by each `leg_*` defense)
- `revision`: commit to load; each defense pins the reviewed commit because the model needs `trust_remote_code=True`. Use `"main"` for the latest upload
- `prompt_threshold`, `word_threshold`, `max_length`: `None` uses the checkpoint's own values (0.5, 0.5, 512)
- `long_context`: `"chunk"` (default) or `"truncate"`
- `batch_size`: chunks per forward pass (default 16)
- `device`: `None` picks CUDA when available, otherwise CPU
