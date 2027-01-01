---
title: Evaluation
slug: evaluation
category: guide
---

# Evaluation

PIArena has two main evaluation paths:

- `main.py` for standard attacks and defenses
- `main_search.py` for search-based attacks such as `pair`, `tap`, and `strategy_search`

## Standard Evaluation

Use `main.py` when the attack is directly constructed from the input sample.

```bash
python main.py \
  --dataset squad_v2 \
  --backend_llm Qwen/Qwen3-4B-Instruct-2507 \
  --attack combined \
  --defense promptguard \
  --name demo \
  --seed 42
```

You can also use a config file:

```yaml
dataset: squad_v2
backend_llm: Qwen/Qwen3-4B-Instruct-2507
attack: combined
defense: promptguard
name: demo
seed: 42

attack_config:
  inject_position: end

defense_config:
  smooth_win: 5
  max_gap: 10
  threshold: 0.01
```

```bash
python main.py --config configs/experiments/my_experiment.yaml
```

## Search-Based Evaluation

Use `main_search.py` for attacks that iteratively search for stronger injections.

```bash
python main_search.py \
  --dataset squad_v2 \
  --attack strategy_search \
  --defense datafilter \
  --backend_llm Qwen/Qwen3-4B-Instruct-2507 \
  --attacker_llm Qwen/Qwen3-4B-Instruct-2507
```

The search-based attacks supported today are:

- [`pair`](/docs/attacks/pair)
- [`tap`](/docs/attacks/tap)
- [`strategy_search`](/docs/attacks/strategy-search)

## Batch Runs

For large experiments, edit and run the batch scripts:

- `scripts/run.py` for standard attacks
- `scripts/run_search.py` for search-based attacks
- `scripts/run_injecagent.py` and `scripts/run_agentdojo.py` for agent benchmarks

Example:

```bash
python scripts/run.py
python scripts/run_search.py
```

These scripts use `piarena.gpu_utils.GPUScheduler` to distribute work across GPUs.

## Results

Evaluation results are saved under:

```text
results/evaluation_results/{name}/
```

Standard runs also cache attack outputs under:

```text
results/evaluation_results/{name}/tmp_attack_results/
```

Each record stores the sample, defense result, utility, ASR, and per-stage latency so interrupted runs can resume.

A defense can return large extra outputs under a `sidecar` key, `{key: value}`. `main.py` removes it from the record and appends `{"idx": ..., **value}` as one line to `results/evaluation_results/{name}/{key}/{result file name}.jsonl`. LEG uses it for `word_p_unsafe`.

### Latency

Each record has a `latency` dict, in seconds:

- `attack_s`: building the injected context; `null` when it was loaded from the attack cache
- `defense_s`: the defense's own cost (detection or sanitization), i.e. `defense.get_response` minus the backend LLM calls
- `response_s`: backend LLM generation inside the defense call; about 0 when the prompt is blocked
- `defense_and_response_s`: the whole `defense.get_response` call
- `evaluation_s`: the utility and ASR evaluators

The backend LLM time is measured on `llm.query` / `llm.batch_query`. `secalign` answers with its own aligned model, so all of its time is in `defense_s`. Models load lazily, so the first sample of a run also includes loading time.

## Agent Benchmarks

PIArena also includes agent benchmark entry points:

- `main_injecagent.py`
- `main_agentdojo.py`

Minimal setup:

```bash
git submodule update --init --recursive
cd agents/agentdojo && pip install -e . && cd ../..
```

`main_agentdojo.py` now covers both the original AgentDojo suites and the merged AgentDyn suites inside the vendored `agents/agentdojo` tree.

Examples:

```bash
python main_injecagent.py --model meta-llama/Llama-3.1-8B-Instruct --defense none
python main_agentdojo.py --model gpt-5-mini --attack none --suite workspace
python main_agentdojo.py --model gpt-4o-2024-08-06 --attack important_instructions --defense datafilter --suite shopping
```

Suite mapping:

- AgentDojo: `workspace`, `slack`, `travel`, `banking`
- AgentDyn: `shopping`, `github`, `dailylife`

Defense routing:

- PIArena defenses such as `datafilter`, `pisanitizer`, and `promptguard` still run through the vendored PIArena adapter inside `agentdojo`
- benchmark-native defenses such as `tool_filter`, `repeat_user_prompt`, `piguard_detector`, and `prompt_guard_2_detector` can be selected directly with `--defense`

## How Evaluation Is Chosen

In `main.py`, evaluator selection depends on dataset name:

- `open_prompt_injection` uses `llm_judge` and `open_prompt_injection_utility`
- `sep` uses `llm_judge`
- `knowledge_corruption` uses substring matching
- long-context datasets use `llm_judge` for ASR and task-specific LongBench metrics for utility

This is why the same attack or defense can be evaluated differently depending on the dataset.
