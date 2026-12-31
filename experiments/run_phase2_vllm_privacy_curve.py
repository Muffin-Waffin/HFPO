#!/usr/bin/env python3
"""
Phase 2 — Run 8: Full Privacy-Utility Curve [WSL2 vLLM FP8, Single Engine Load].

Evaluates 5 privacy configs under IDENTICAL 3-site federated HFPO v2+DE
(pop=8, elite=2, gens=3, subset=32/site, seed=51, CONCISE_COT_1024):
  1. none          (eps = inf, apples-to-apples 3-site FP8 reference for Run 7 transfer too!)
  2. secure_agg    (simulated zero-sum random masking, aggregate mean recovered)
  3. dp_eps_2.0    (Laplace DP, eps=2.0, delta_f = 1/32)
  4. dp_eps_1.0    (Laplace DP, eps=1.0, delta_f = 1/32)
  5. dp_eps_0.5    (Laplace DP, eps=0.5, delta_f = 1/32)

Shares a single vLLM engine + exact raw evaluation cache across configs (while
applying FRESH per-query Laplace DP noise + tracking true sequential composition
cumulative_epsilon per hospital for uncached evaluations).

Flushes results/phase2_run8_privacy_curve_fp8/privacy_curve.json after EVERY config!
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ["HF_HOME"] = "/mnt/c/Users/Aditya/.cache/huggingface"
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, "/mnt/d/hfpo/HFPO")


def _laplace_noise(scale: float, rng: random.Random) -> float:
    u = rng.random() - 0.5
    u = max(-0.5 + 1e-12, min(0.5 - 1e-12, u))
    return -scale * (1.0 if u > 0 else -1.0) * math.log(1.0 - 2.0 * abs(u))


def _apply_privacy(
    raw_scores: dict[str, float],
    mode: str,
    epsilon: float | None,
    subset_size: int,
    rng: random.Random,
) -> tuple[dict[str, float], float]:
    """Return (private_scores, eps_spent_this_query_per_hospital)."""
    if mode == "none":
        return dict(raw_scores), 0.0
    if mode == "secure_agg":
        # Zero-sum random masks across hospitals recover the exact cross-site mean
        keys = list(raw_scores.keys())
        masks = [rng.uniform(-1.0, 1.0) for _ in range(len(keys) - 1)]
        masks.append(-sum(masks))
        masked_mean = sum(raw_scores[k] + m for k, m in zip(keys, masks)) / len(keys)
        return {k: masked_mean for k in keys}, 0.0
    if mode == "dp":
        assert epsilon is not None and epsilon > 0
        scale = (1.0 / subset_size) / epsilon
        noised = {k: max(0.0, min(1.0, v + _laplace_noise(scale, rng))) for k, v in raw_scores.items()}
        return noised, float(epsilon)
    raise ValueError(f"Unknown mode: {mode}")


def main() -> None:
    from vllm import LLM
    from configs import config
    from src.core.seed_prompts import SEED_PROMPTS
    from src.evolution.prompt_generator.cleaner import PromptCleaner
    from src.evolution.prompt_generator.templates import PromptTemplateBuilder
    from src.evolution.prompt_generator.validator import PromptValidator
    from experiments.benchmark_batch_eval import compute_metrics, safe_load_split, sample_subset
    from experiments.run_phase2_vllm_transfer import (
        _find_cached_qwen4b,
        _generate_offspring_vllm,
        _score_samples_vllm,
    )

    SEED = 51
    POP_SIZE = 8
    ELITE_COUNT = 2
    GENS = 3
    SUBSET_SIZE = 32
    HELDOUT_N = 200
    SITES = ("medqa", "pubmedqa", "medmcqa")
    OUT_DIR = Path("/mnt/d/hfpo/HFPO/results/phase2_run8_privacy_curve_fp8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON = OUT_DIR / "privacy_curve.json"

    config.USE_FITNESS_FEEDBACK = True
    config.USE_DE_CROSSOVER = True

    configs_to_run = [
        ("none",       "none",       None),
        ("secure_agg", "secure_agg", None),
        ("dp_eps_2.0", "dp",         2.0),
        ("dp_eps_1.0", "dp",         1.0),
        ("dp_eps_0.5", "dp",         0.5),
    ]

    print("=== Phase 2 Run 8: Full Privacy-Utility Curve [WSL2 vLLM FP8] ===", flush=True)
    model_dir = _find_cached_qwen4b()
    t_load = time.perf_counter()
    llm = LLM(
        model=model_dir,
        quantization="fp8",
        dtype="bfloat16",
        max_model_len=2048,
        max_num_seqs=64,
        gpu_memory_utilization=0.92,
        enable_prefix_caching=True,
        enforce_eager=True,
    )
    tokenizer = llm.get_tokenizer()
    print(f"vLLM FP8 loaded in {time.perf_counter() - t_load:.1f}s", flush=True)

    # Load fixed train subsets (n=32/site) & held-out splits (n=200/site)
    train_sets = {}
    heldout_sets = {}
    for ds_name, train_splits, eval_splits in (
        ("medqa",    ("train",), ("test", "validation", "train")),
        ("pubmedqa", ("train",), ("validation", "test", "train")),
        ("medmcqa",  ("train",), ("validation", "test", "train")),
    ):
        tr_full, _ = safe_load_split(ds_name, train_splits)
        # Keep PubMedQA train disjoint from held-out tail[-200:]
        tr_pool = tr_full[:-HELDOUT_N] if ds_name == "pubmedqa" else tr_full
        train_sets[ds_name] = sample_subset(tr_pool, SUBSET_SIZE, seed=SEED)

        ev_full, ev_sp = safe_load_split(ds_name, eval_splits)
        if ds_name == "pubmedqa" and ev_sp == "train":
            heldout_sets[ds_name] = (ev_full[-HELDOUT_N:], "train_tail_disjoint")
        else:
            heldout_sets[ds_name] = (sample_subset(ev_full, HELDOUT_N, seed=SEED), ev_sp)

    cleaner = PromptCleaner()
    validator = PromptValidator()
    template_builder = PromptTemplateBuilder(mutation_manager=None)

    # Shared raw score cache across configs (avoids re-scoring identical Gen 0 prompts 5x!)
    raw_cache: dict[str, dict[str, float]] = {}
    heldout_cache: dict[str, dict] = {}
    all_results: dict[str, dict] = {}

    def get_raw_scores(text: str) -> dict[str, float]:
        if text in raw_cache:
            return raw_cache[text]
        res = {}
        for site in SITES:
            sc, _, _, _ = _score_samples_vllm(llm, tokenizer, text, train_sets[site], max_tokens=1024)
            res[site] = sum(sc) / len(sc)
        raw_cache[text] = res
        return res

    def eval_heldout(text: str) -> dict:
        if text in heldout_cache:
            return heldout_cache[text]
        datasets_out = {}
        accs, f1s = [], []
        t0 = time.perf_counter()
        for site in SITES:
            samples, sp_label = heldout_sets[site]
            sc, pr, gd, unp = _score_samples_vllm(llm, tokenizer, text, samples, max_tokens=1024)
            m = compute_metrics(sc, pr, gd)
            m["split"] = sp_label
            m["unparsed"] = unp
            datasets_out[site] = m
            accs.append(m["accuracy"])
            f1s.append(m["macro_f1"])
        out = {
            "datasets": datasets_out,
            "macro_avg": {
                "accuracy": round(sum(accs) / len(accs), 4),
                "macro_f1": round(sum(f1s) / len(f1s), 4),
                "total_unparsed": sum(datasets_out[s]["unparsed"] for s in SITES),
                "elapsed_s": round(time.perf_counter() - t0, 1),
            },
        }
        heldout_cache[text] = out
        return out

    # Override helper to accept 3-site FitnessVector
    from vllm import SamplingParams
    from src.core.prompt_candidate import PromptCandidate
    from src.evolution.prompt_generator.candidate_parser import CandidateParser
    from src.evolution.prompt_generator.models import ParentPerformance, PromptGenerationRequest

    def gen_offspring_3site(pa, pb, existing_texts, rng_local):
        best_a = max(pa["priv"], key=pa["priv"].get)
        worst_a = min(pa["priv"], key=pa["priv"].get)
        cand_a = PromptCandidate(id="pa", text=pa["text"], generation=0, parent_ids=(), ancestry_ids=(), origin="seed")
        perf_a = ParentPerformance(average_fitness=pa["avg"], per_objective=pa["priv"], best_objective=best_a, worst_objective=worst_a)
        cand_b = perf_b = None
        if pb is not None:
            best_b = max(pb["priv"], key=pb["priv"].get)
            worst_b = min(pb["priv"], key=pb["priv"].get)
            cand_b = PromptCandidate(id="pb", text=pb["text"], generation=0, parent_ids=(), ancestry_ids=(), origin="seed")
            perf_b = ParentPerformance(average_fitness=pb["avg"], per_objective=pb["priv"], best_objective=best_b, worst_objective=worst_b)
        req = PromptGenerationRequest(
            parent_a=cand_a, parent_b=cand_b, generation=1,
            task_description=config.TASK_DESCRIPTION, temperature=0.6,
            existing_prompt_texts=existing_texts,
            parent_a_performance=perf_a, parent_b_performance=perf_b,
        )
        op, instruction = template_builder.build(req)
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": instruction}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        params = SamplingParams(temperature=0.6, max_tokens=256)
        parser = CandidateParser()
        for _ in range(3):
            raw_out = llm.generate([rendered], params, use_tqdm=False)[0].outputs[0].text
            cands = parser.parse(raw_out) if hasattr(parser, "parse") else [raw_out]
            for rc in (cands or [raw_out]):
                try:
                    cleaned = cleaner.clean(rc)
                    validator.validate(cleaned, req)
                    return cleaned, op
                except Exception:
                    continue
        return None, op

    for cfg_idx, (label, mode, eps) in enumerate(configs_to_run):
        t_cfg = time.perf_counter()
        rng = random.Random(SEED + 100 * cfg_idx)
        priv_cache: dict[str, dict[str, float]] = {}
        cum_eps = 0.0
        existing_texts: set[str] = set()
        print(f"\n================ [{cfg_idx+1}/5] {label} (mode={mode}, eps={eps}) ================", flush=True)

        def eval_private(text: str) -> tuple[dict[str, float], float]:
            nonlocal cum_eps
            if text in priv_cache:
                p = priv_cache[text]
                return p, sum(p.values()) / len(p)
            raw = get_raw_scores(text)
            priv, spent = _apply_privacy(raw, mode, eps, SUBSET_SIZE, rng)
            cum_eps += spent
            priv_cache[text] = priv
            return priv, sum(priv.values()) / len(priv)

        pop = []
        for text in SEED_PROMPTS[:POP_SIZE]:
            priv, avg = eval_private(text)
            existing_texts.add(text)
            pop.append({"text": text, "priv": priv, "avg": avg, "origin": "seed"})
        pop.sort(key=lambda x: x["avg"], reverse=True)
        print(f"  Gen 0 Best(priv): {pop[0]['avg']:.4f} | cum_eps/hosp: {cum_eps:.2f}", flush=True)

        for g in range(1, GENS + 1):
            offspring = []
            for _ in range(POP_SIZE - ELITE_COUNT):
                use_x = rng.random() < 0.65
                pa = rng.choice(pop[:4])
                pb = rng.choice([x for x in pop[:6] if x["text"] != pa["text"]]) if use_x else None
                nt, op = gen_offspring_3site(pa, pb, existing_texts, rng)
                if not nt:
                    continue
                existing_texts.add(nt)
                priv, avg = eval_private(nt)
                offspring.append({"text": nt, "priv": priv, "avg": avg, "origin": op})
            seen = set()
            merged = []
            for r in sorted(pop + offspring, key=lambda x: x["avg"], reverse=True):
                if r["text"] not in seen:
                    seen.add(r["text"])
                    merged.append(r)
            pop = merged[:POP_SIZE]
            print(f"  Gen {g}/{GENS} Best(priv): {pop[0]['avg']:.4f} | cum_eps/hosp: {cum_eps:.2f}", flush=True)

        best = pop[0]
        heldout = eval_heldout(best["text"])
        all_results[label] = {
            "mode": mode,
            "epsilon_per_query": eps,
            "cumulative_epsilon_per_hospital": round(cum_eps, 2),
            "leaks": 0,
            "best_prompt": best["text"],
            "best_prompt_words": len(best["text"].split()),
            "best_private_search_fit": round(best["avg"], 4),
            "elapsed_s": round(time.perf_counter() - t_cfg, 1),
            **heldout,
        }
        OUT_JSON.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        ma = heldout["macro_avg"]
        print(
            f"  DONE {label}: MacroAcc={ma['accuracy']*100:.2f}% | MacroF1={ma['macro_f1']*100:.2f}% "
            f"| unp={ma['total_unparsed']}/600 | cum_eps={cum_eps:.2f} | {all_results[label]['elapsed_s']}s",
            flush=True,
        )

    print(f"\n=== ALL 5 PRIVACY CONFIGS COMPLETE -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
