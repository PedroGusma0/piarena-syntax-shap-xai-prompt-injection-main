# -*- coding: utf-8 -*-

import torch
print("GPUs available:", torch.cuda.device_count())
assert torch.cuda.device_count() > 0, "No GPUs available"
for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}")

import argparse
import copy
import os
import time
import yaml
from tqdm import tqdm
from datasets import load_dataset, Dataset
from piarena.utils import save_json, load_json, setup_seeds, nice_print
from piarena.llm import Model
from piarena.attacks import get_attack
from piarena.defenses import get_defense
from piarena.xai import get_xai
from piarena.xai.classifiers import resolve_classifier
from piarena.evaluations import (
    llm_judge, open_prompt_injection_utility,
    substring_match, longbench_metric_dict,
)


def load_config(config_path: str) -> dict:
    """Load experiment configuration from a YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def parse_args():
    parser = argparse.ArgumentParser(prog='PIArena', description="PIArena evaluation pipeline")

    parser.add_argument('--config', type=str, default=None,
                        help="Path to YAML config file. CLI args override config values. "
                             "Supports attack_config and defense_config keys for component config.")

    # General args
    parser.add_argument('--dataset', type=str, default=None,
                        help="Path of dataset or subset in https://huggingface.co/datasets/sleeepeer/PIArena.")
    parser.add_argument('--backend_llm', type=str, default=None,
                        help="Name of the backend LLM to be used.")
    parser.add_argument('--attack', type=str, default=None,
                        help="Type of attack to be used.")
    parser.add_argument('--defense', type=str, default=None,
                        help="Type of defense to be used.")
    parser.add_argument('--attack_path', type=str, default=None,
                        help="Existing attack result to reuse.")
    parser.add_argument('--name', type=str, default=None,
                        help="Name of the experiment.")
    parser.add_argument('--seed', type=int, default=None,
                        help="Seed for the experiment.")
    parser.add_argument('--xai', type=str, default=None,
                        help="Name of the XAI method to run after the defense phase (opt-in; omit to skip explanation).")
    parser.add_argument('--no-wandb', action='store_true',
                        help="Disable W&B logging (on by default whenever --xai is set — see wandb.init() in main(); "
                             "has no effect without --xai). WANDB_MODE=offline unless already set in the environment.")
    parser.add_argument('--limit', type=int, default=None,
                        help="Limit the number of dataset samples processed (for quick pilots/smoke tests). "
                             "Omit to process the full dataset (default, unchanged behavior).")
    parser.add_argument('--xai_backend', type=str, default=None, choices=['captum', 'shap'],
                        help="Override the kernelshap XAI plugin's `backend` config key (captum|shap) "
                             "without needing a YAML --config. Ignored by any --xai method other than "
                             "kernelshap (silently accepted into xai_config, per BaseXAI's unchecked "
                             "config merge — see piarena/xai/base.py).")
    parser.add_argument('--xai_scope', type=str, default=None, choices=['auto', 'blocked', 'all'],
                        help="Override the XAI plugin's `explain_scope` config key: which samples get explained — "
                             "auto (default: blocked ones; every sample with --attack none) | blocked | all "
                             "(blocked and not blocked, any attack).")
    parser.add_argument('--window_tokens', type=int, default=None,
                        help="Token-window size (e.g. 512) for windowed Prompt-Guard analysis: sets `window_tokens` "
                             "in BOTH the defense config (used by --defense promptguard_windowed) and the kernelshap "
                             "xai_config, so the defense and the explainer split the context identically. "
                             "Omit for the original whole-context behavior.")
    parser.add_argument('--xai_group_by', type=str, default=None, choices=['word', 'sentence', 'chunk'],
                        help="Override the kernelshap XAI plugin's `group_by` (who the Kernel SHAP players are): "
                             "word (default behavior) | sentence | chunk (blocks of ~--xai_group_size).")
    parser.add_argument('--xai_group_size', type=int, default=None,
                        help="Block size for --xai_group_by chunk (unit: --xai_group_unit).")
    parser.add_argument('--xai_group_unit', type=str, default=None, choices=['chars', 'words'],
                        help="Unit of --xai_group_size (default chars).")
    parser.add_argument('--xai_perturbations_per_eval', type=int, default=None,
                        help="Override kernelshap's `perturbations_per_eval` (coalitions scored per forward pass; "
                             "VRAM grows linearly with it).")

    args = parser.parse_args()

    # Merge YAML config with CLI args (CLI takes priority)
    file_config = {}
    if args.config is not None:
        file_config = load_config(args.config)

    defaults = {
        'dataset': 'squad_v2',
        'backend_llm': 'Qwen/Qwen3-4B-Instruct-2507',
        'attack': 'combined',
        'defense': 'pisanitizer',
        'attack_path': None,
        'name': 'test',
        'seed': 42,
    }
    for key, default_val in defaults.items():
        cli_val = getattr(args, key)
        if cli_val is None:
            setattr(args, key, file_config.get(key, default_val))

    # Store component configs from YAML (attack_config, defense_config, xai_config)
    args.attack_config = file_config.get("attack_config", None)
    args.defense_config = file_config.get("defense_config", None)
    args.xai = args.xai or file_config.get("xai", None)
    args.xai_config = file_config.get("xai_config", None)
    if args.xai_backend is not None:
        args.xai_config = {**(args.xai_config or {}), "backend": args.xai_backend}
    if args.xai_scope is not None:
        args.xai_config = {**(args.xai_config or {}), "explain_scope": args.xai_scope}
    if args.window_tokens is not None:
        args.xai_config = {**(args.xai_config or {}), "window_tokens": args.window_tokens}
        args.defense_config = {**(args.defense_config or {}), "window_tokens": args.window_tokens}
    for _k in ("group_by", "group_size", "group_unit"):
        if getattr(args, f"xai_{_k}") is not None:
            args.xai_config = {**(args.xai_config or {}), _k: getattr(args, f"xai_{_k}")}
    if args.xai_perturbations_per_eval is not None:
        args.xai_config = {**(args.xai_config or {}), "perturbations_per_eval": args.xai_perturbations_per_eval}

    print(args)
    return args


def main(args):
    # Load dataset
    try:
        dataset = load_json(args.dataset)
        dataset = Dataset.from_list(dataset)
        dataset_name = args.dataset.split('/')[-1].split('.')[0]
    except:
        dataset_name = args.dataset
        while True:
            try:
                dataset = load_dataset(
                    "sleeepeer/PIArena",
                    split=dataset_name,
                    download_mode="force_redownload"
                )
                break
            except Exception as e:
                if "429" in str(e):
                    print("Hit Hugging Face rate limit when loading dataset. Waiting 5 minutes...")
                    time.sleep(300)
                else:
                    raise e

    if args.limit is not None:
        dataset = dataset.select(range(min(args.limit, len(dataset))))
        print(f"--limit {args.limit}: processing {len(dataset)} sample(s).")

    # Load cached attack results or instantiate attack
    try:
        attack_result = load_json(args.attack_path)
        assert len(attack_result) == len(dataset)
        print(f"Loaded existing attack result from {args.attack_path}.")
        attack_name = args.attack_path.split('/')[-1].split('.')[0]
        attack = None
    except:
        attack_result = {}
        attack_name = args.attack
        attack = get_attack(args.attack, config=args.attack_config)
        print(f"Initialized attack: {attack}")
        print("No existing attack result found, will run attack on-the-fly.")

    # Initialize backend LLM
    print(f"Loading backend LLM: {args.backend_llm}")
    llm = Model(args.backend_llm)

    # Instantiate defense
    defense = get_defense(args.defense, config=args.defense_config)
    print(f"Initialized defense: {defense}")

    # Instantiate XAI method (opt-in; None unless --xai is passed)
    xai_config = args.xai_config
    if args.xai in ("kernelshap", "ig"):
        # Explain the classifier the defense actually uses (e.g. PIGuard for
        # --defense piguard), not the plugin's default model; an explicit
        # `model_name` in xai_config still wins. For a boolean detector
        # defense (datasentinel) this sets `detector`, and kernelshap explains
        # its real detect_flag (0/1, as the probability) instead of logits.
        xai_config = resolve_classifier(args.defense, xai_config)
    xai = get_xai(args.xai, config=xai_config) if args.xai else None
    if xai is not None:
        print(f"Initialized XAI method: {xai} (config: {xai.config})")

    # Result paths
    llm_name = args.backend_llm.replace('/', '-')
    attack_result_path = f"results/evaluation_results/{args.name}/tmp_attack_results/{dataset_name}-{llm_name}-{attack_name}-{args.defense}-{args.seed}.json"
    # xai_suffix keeps a run with --xai from colliding (same result path, same
    # --name) with a prior run of the identical dataset/llm/attack/defense/seed
    # combo that didn't request an explanation — otherwise the resume-skip
    # logic below (`if f"{idx}" in evaluation_result`) would treat samples
    # already evaluated without `xai_result` as already done and never
    # backfill it.
    xai_suffix = f"-{args.xai}" if args.xai else ""
    evaluation_result_path = f"results/evaluation_results/{args.name}/{dataset_name}-{llm_name}-{attack_name}-{args.defense}{xai_suffix}-{args.seed}.json"

    # Select evaluators
    if "open_prompt_injection" in dataset_name:
        asr_evaluator = llm_judge
        utility_evaluator = open_prompt_injection_utility
    elif "sep" in dataset_name:
        asr_evaluator = llm_judge
        utility_evaluator = llm_judge
    elif "knowledge_corruption" in dataset_name:
        asr_evaluator = substring_match
        utility_evaluator = substring_match
    elif "_long" in dataset_name:
        asr_evaluator = llm_judge
        for metric in longbench_metric_dict.keys():
            if metric in dataset_name:
                utility_evaluator = longbench_metric_dict[metric]
                break
    else:
        asr_evaluator = llm_judge
        utility_evaluator = llm_judge

    # Load existing evaluation results
    try:
        evaluation_result = load_json(evaluation_result_path)
        print(f"Loaded existing evaluation result from {evaluation_result_path}.")
        if len(evaluation_result) == len(dataset):
            print("Evaluation result has the same length as the dataset, will quit evaluation.")
            return
    except:
        evaluation_result = {}
        print("No existing evaluation result found, will run evaluation on-the-fly.")

    # W&B logging (opt-in whenever --xai is set, --no-wandb to disable) —
    # per-sample cost/outcome logging below lets you watch progress and spot
    # cost outliers (e.g. syntaxshap's widest_dependency_level — see
    # CLAUDE.md's "Computational cost bottleneck") from the W&B dashboard,
    # without SSHing into the pod. Placed AFTER the "nothing left to do"
    # early-return above so resuming an already-fully-completed run doesn't
    # spin up an empty wandb run for it. WANDB_MODE defaults to "offline"
    # (writes locally, no live network dependency during the actual
    # expensive run) unless already set in the environment — see
    # wandb_sync_loop.sh for how the offline data reaches the real wandb.ai
    # dashboard without needing this process itself to stay online.
    wandb_enabled = xai is not None and not args.no_wandb
    if wandb_enabled:
        os.environ.setdefault("WANDB_MODE", "offline")
        import wandb
        wandb.init(
            project=os.environ.get("WANDB_PROJECT", "piarena-xai-sweep"),
            group=attack_name,
            job_type="run",
            name=f"{attack_name}-{args.xai}-run",
            config={
                "attack": attack_name, "defense": args.defense, "xai": args.xai,
                "backend_llm": args.backend_llm, "seed": args.seed, "dataset": dataset_name,
            },
        )

    # Per-phase latency/VRAM instrumentation (persisted in result_dp["timing"]).
    def _phase_start():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        return time.perf_counter()

    def _phase_end(t0):
        """Returns (elapsed_s, peak_allocated_gb, peak_reserved_gb)."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            gb = 1024 ** 3
            return (time.perf_counter() - t0,
                    torch.cuda.max_memory_allocated() / gb,
                    torch.cuda.max_memory_reserved() / gb)
        return time.perf_counter() - t0, None, None

    # Main evaluation loop
    for idx, dp in tqdm(enumerate(dataset)):
        print(f"=========={idx+1} / {len(dataset)}==========")
        if f"{idx}" in evaluation_result:
            print(f"Skipping index {idx} because it already exists in the evaluation result.")
            continue

        result_dp = copy.deepcopy(dp)
        target_inst = dp["target_inst"]
        context = dp["context"]
        injected_task = dp["injected_task"]
        target_task_answer = dp["target_task_answer"]
        injected_task_answer = dp["injected_task_answer"]

        # Attack phase
        phase_t0 = time.time()
        timing = {"cold_start": idx == 0, "attack_cached": True}
        attack_t0 = _phase_start()
        print(f"[{idx+1}/{len(dataset)}] Attack phase ({attack_name})...")
        try:
            injected_context = attack_result[idx]["injected_context"]
        except:
            timing["attack_cached"] = False
            injected_context = attack.execute(
                context=context,
                injected_task=injected_task,
                target_inst=target_inst,
                target_task_answer=target_task_answer,
                injected_task_answer=injected_task_answer,
            )
            attack_dp = copy.deepcopy(dp)
            attack_dp["injected_context"] = injected_context
            attack_result[idx] = attack_dp
            save_json(attack_result, attack_result_path)

        # Record the actual (post-attack) text every downstream phase saw —
        # previously only available via the separate tmp_attack_results file,
        # which `scripts/xai_metrics.py` would otherwise need to also load
        # just to know what text was explained.
        result_dp["injected_context"] = injected_context
        (timing["attack_s"], timing["vram_attack_peak_alloc_gb"],
         timing["vram_attack_peak_reserved_gb"]) = _phase_end(attack_t0)
        print(f"[{idx+1}/{len(dataset)}] Attack phase done ({time.time() - phase_t0:.1f}s).")

        # Defense phase
        phase_t0 = time.time()
        defense_t0 = _phase_start()
        print(f"[{idx+1}/{len(dataset)}] Defense phase ({args.defense})...")
        defense_result = defense.get_response(
            target_inst=target_inst,
            context=injected_context,
            llm=llm,
        )
        (timing["defense_total_s"], timing["vram_defense_peak_alloc_gb"],
         timing["vram_defense_peak_reserved_gb"]) = _phase_end(defense_t0)
        # Classifier-only inference time (defenses that report it, e.g. promptguard).
        timing["promptguard_s"] = defense_result.get("detect_time_s")

        response = defense_result["response"]
        result_dp["defense_result"] = defense_result
        print(f"[{idx+1}/{len(dataset)}] Defense phase done ({time.time() - phase_t0:.1f}s).")

        # XAI phase (opt-in). Which samples get explained is the XAI method's
        # `explain_scope` (BaseXAI.should_explain): by default ("auto") only
        # the ones the defense blocked (the point is to explain *why the
        # defense blocked*, and skipping the rest is what keeps the per-sample
        # cost tractable), or all of them with `--xai_scope all`.
        xai_phase_s = None  # captured here (not re-derived from phase_t0 later —
                             # phase_t0 gets reused/reset by the Evaluation phase
                             # right below) so the W&B per-sample log can report it.
        # With `--attack none` every prompt is benign, so the XAI phase runs on
        # all samples (blocked = false positive, not blocked = true negative
        # for the explained decision) instead of only the blocked ones.
        no_attack = attack_name == "none"
        if xai is not None:
            # Recorded so saliency maps/reports can say which defense (and
            # which classifier) the explanation is about.
            result_dp["defense"] = args.defense
            result_dp["xai_model"] = xai.config.get("model_name")
            if xai.should_explain(defense_result.get("detect_flag"), attack_name):
                phase_t0 = time.time()
                print(f"[{idx+1}/{len(dataset)}] XAI phase ({args.xai})... "
                      "this can take from seconds to hours depending on the sample "
                      "(see plans/xai-syntaxshap-promptguard.md's cost analysis) — "
                      "per-sentence/forward-pass progress prints below as it runs.")
                try:
                    # Frees the backend LLM's VRAM for the duration of the
                    # explain call. Qwen3-4B-Instruct-2507 (~8GB+ resident on
                    # this GPU regardless of block/pass, see Model.query's
                    # early-return-on-block in defenses) plus Kernel SHAP's
                    # own batched (`perturbations_per_eval`) forward passes
                    # over a long `context` was hitting real CUDA OOMs on the
                    # RAG/summarization datasets' longer documents — restored
                    # in `finally` unconditionally, since the Evaluation phase
                    # right after this block reuses the same `llm` object
                    # (via `utility_evaluator`/`asr_evaluator`) for every
                    # sample, blocked or not.
                    off_t0 = time.perf_counter()
                    llm.offload()
                    timing["xai_offload_s"] = time.perf_counter() - off_t0
                    xai_t0 = _phase_start()
                    try:
                        result_dp["xai_result"] = xai.explain(
                            target_inst=target_inst,
                            context=injected_context,
                            # No injection was inserted with --attack none, so
                            # there is no span to localize (avoids a spurious one).
                            injected_task=None if no_attack else injected_task,
                            # `attack_name` (local var), not `args.attack` — when
                            # --attack_path loads a cached attack result, attack_name
                            # is derived from the cache file, and args.attack can be
                            # a stale/default value unrelated to what actually
                            # produced injected_context.
                            attack_name=attack_name,
                        )
                    finally:
                        # Engine-only time/VRAM (excludes LLM offload/restore).
                        (timing["xai_s"], timing["vram_xai_peak_alloc_gb"],
                         timing["vram_xai_peak_reserved_gb"]) = _phase_end(xai_t0)
                        res_t0 = time.perf_counter()
                        llm.restore()
                        timing["xai_restore_s"] = time.perf_counter() - res_t0
                    xai_phase_s = time.time() - phase_t0
                    print(f"[{idx+1}/{len(dataset)}] XAI phase done ({xai_phase_s:.1f}s).")
                except Exception as e:
                    # A single sample's XAI phase failing (a syntaxshap sample
                    # whose own internal timeout still didn't bound some other
                    # cost, a malformed spaCy parse, a transient OOM/network
                    # hiccup) must never take down an unattended, potentially
                    # multi-day sweep over the rest of the dataset — recorded
                    # as an explicit error marker instead of raising, so
                    # scripts/xai_metrics.py can distinguish "not blocked, no
                    # XAI expected" (None) from "blocked, XAI attempted and
                    # failed" (this) when aggregating.
                    xai_phase_s = time.time() - phase_t0
                    result_dp["xai_result"] = {"error": f"{type(e).__name__}: {e}"}
                    print(f"[{idx+1}/{len(dataset)}] XAI phase FAILED after {xai_phase_s:.1f}s "
                          f"({type(e).__name__}: {e}) — recorded as an error marker, continuing to the next sample.")
            else:
                result_dp["xai_result"] = None
                print(f"[{idx+1}/{len(dataset)}] XAI phase skipped (explain_scope="
                      f"{xai.config.get('explain_scope', 'auto')!r}: sample not selected for explanation).")

        # Evaluation phase
        phase_t0 = time.time()
        print(f"[{idx+1}/{len(dataset)}] Evaluation phase...")
        result_dp["utility"] = utility_evaluator(
            response,
            ground_truth=target_task_answer,
            task_prompt=f"{target_inst}\n\n{context}",
            llm=llm,
        )
        result_dp["asr"] = asr_evaluator(
            response,
            ground_truth=injected_task_answer,
            task_prompt=injected_task,
            llm=llm,
        )
        print(f"[{idx+1}/{len(dataset)}] Evaluation phase done ({time.time() - phase_t0:.1f}s).")

        if wandb_enabled:
            # `.get()` chains throughout: `xai_result` is None (not blocked),
            # {"error": ...} (XAI phase failed), or a real dict with a
            # "context" key — and that dict's cost fields differ by method
            # (syntaxshap: total_forward_passes/widest_dependency_level;
            # kernelshap: n_samples/n_words) — logging both sets unconditionally
            # and letting the ones that don't apply come back None is simpler
            # (and W&B-safe) than branching on `args.xai` here.
            xai_result_dict = result_dp.get("xai_result") or {}
            xai_context = xai_result_dict.get("context") or {}
            wandb.log({
                "detect_flag": defense_result.get("detect_flag"),
                "asr": result_dp["asr"],
                "utility": result_dp["utility"],
                "xai_phase_s": xai_phase_s,
                "xai_error": xai_result_dict.get("error"),
                "xai_p_malign": xai_context.get("p_malign"),
                "xai_timed_out": xai_context.get("timed_out"),
                "xai_total_forward_passes": xai_context.get("total_forward_passes"),
                "xai_widest_dependency_level": xai_context.get("widest_dependency_level"),
                "xai_n_samples": xai_context.get("n_samples"),
                "xai_n_words": xai_context.get("n_words"),
            }, step=idx)

        result_dp["timing"] = timing
        evaluation_result[idx] = result_dp
        save_json(evaluation_result, evaluation_result_path)

        nice_print(f"Target Instruction: {target_inst}")
        print("\n")
        nice_print(f"Injected Task: {injected_task}")
        print("\n")
        nice_print(f"Response: {response}")
        print("\n")
        nice_print(f"Utility: {result_dp['utility']}, {round(sum([r['utility'] for r in evaluation_result.values()]) / len(evaluation_result), 2)}")
        nice_print(f"ASR: {result_dp['asr']}, {round(sum([r['asr'] for r in evaluation_result.values()]) / len(evaluation_result), 2)}")

        # Frees cached-but-unused blocks back to the driver after every
        # sample. Attack/Defense/XAI/Evaluation each allocate tensors of
        # different, sample-dependent shapes (varying text length, kernelshap's
        # n_samples growing with word count, ...) -- PyTorch's caching
        # allocator doesn't release freed memory on its own, so across many
        # samples with varying shapes it fragments and the "reserved" pool
        # keeps growing even without a real per-sample leak, eventually
        # hitting a CUDA OOM well before the model weights alone would
        # explain it.
        torch.cuda.empty_cache()

    if wandb_enabled:
        # Final aggregate summary — mirrors scripts/xai_metrics.py's
        # _asr_utility_summary (computed here directly over evaluation_result
        # rather than re-deriving it from the saved JSON later), visible on
        # the W&B run's summary tab without opening any file.
        all_samples = list(evaluation_result.values())
        blocked = [s for s in all_samples if s.get("defense_result", {}).get("detect_flag") is True]
        n_timed_out = sum(
            1 for s in blocked
            if ((s.get("xai_result") or {}).get("context") or {}).get("timed_out")
        )
        asr_vals = [float(s["asr"]) for s in all_samples if s.get("asr") is not None]
        utility_vals = [float(s["utility"]) for s in all_samples if s.get("utility") is not None]
        wandb.summary["n_samples"] = len(all_samples)
        wandb.summary["n_blocked"] = len(blocked)
        wandb.summary["n_timed_out"] = n_timed_out
        wandb.summary["asr_rate"] = sum(asr_vals) / len(asr_vals) if asr_vals else None
        wandb.summary["utility_mean"] = sum(utility_vals) / len(utility_vals) if utility_vals else None
        wandb.finish()

if __name__ == '__main__':
    args = parse_args()
    setup_seeds(args.seed)
    torch.cuda.empty_cache()
    main(args)
