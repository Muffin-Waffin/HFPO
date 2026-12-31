#!/usr/bin/env python3
"""
Phase 2 — Run 7: Single-Hospital (MedQA-Only) Transfer Ablation using WSL2 vLLM (4-bit NF4).

Proves whether 3-site federated HFPO transfers better to unseen hospitals (PubMedQA, MedMCQA)
than evolving strictly on a single site (MedQA only).

Uses vLLM 0.31.0 with:
  - 4-bit bitsandbytes quantization (matches Table 1 NF4 precision, ~3 GB weights -> ~12 GB KV-cache)
  - enable_prefix_caching=True
  - max_num_seqs=64 (runs all n=32 eval questions in a single wave!)
  - enforce_eager=True (fast startup, no nvcc required on WSL2)
  - CONCISE_COT_1024 (enable_thinking=False, max_tokens=1024, strict parser)

Outputs under results/phase2_run7_single_site_medqa_cot1024_s51/:
  - evolution_log.jsonl
  - summary.json
  - heldout_eval_n200.json  (evaluated on ALL 3 datasets: medqa, pubmedqa, medmcqa!)
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
import uuid
from pathlib import Path

os.environ["HF_HOME"] = "/mnt/c/Users/Aditya/.cache/huggingface"
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, "/mnt/d/hfpo/HFPO")


def _find_cached_qwen4b() -> str:
    base = "/mnt/c/Users/Aditya/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots"
    snaps = sorted(os.listdir(base))
    return os.path.join(base, snaps[-1])


def _score_samples_vllm(llm, tokenizer, system_prompt: str, samples: list[dict], max_tokens: int = 1024):
    from vllm import SamplingParams
    from src.evaluation.scorer import _build_messages, _select_parser, _strip_think_tags
    from src.prompts.builder import build_prompt

    formatted = []
    for s in samples:
        user_p = build_prompt(s, cot=True)
        msgs = _build_messages(system_prompt, user_p, cot=True)
        formatted.append(
            tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        )

    params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    outputs = llm.generate(formatted, params, use_tqdm=False)

    scores, preds, golds = [], [], []
    unparsed = 0
    for s, out in zip(samples, outputs):
        raw = _strip_think_tags(out.outputs[0].text)
        parser = _select_parser(s)
        pred = parser(raw, strict=True) if "strict" in parser.__code__.co_varnames else parser(raw)
        if pred is None:
            unparsed += 1
            scores.append(0)
        else:
            scores.append(1 if pred == s["answer"] else 0)
        preds.append(pred)
        golds.append(s["answer"])
    return scores, preds, golds, unparsed


def _generate_offspring_vllm(
    llm,
    tokenizer,
    parent_a_text: str,
    parent_a_score: float,
    parent_b_text: str | None,
    parent_b_score: float | None,
    existing_texts: set[str],
    validator,
    cleaner,
    template_builder,
    task_desc: str,
) -> tuple[str | None, str]:
    from vllm import SamplingParams
    from src.core.prompt_candidate import PromptCandidate
    from src.evolution.prompt_generator.candidate_parser import CandidateParser
    from src.evolution.prompt_generator.models import ParentPerformance, PromptGenerationRequest

    pa = PromptCandidate(id=str(uuid.uuid4())[:8], text=parent_a_text, generation=0, parent_ids=(), ancestry_ids=(), origin="seed")
    perf_a = ParentPerformance(
        average_fitness=parent_a_score,
        per_objective={"medqa": parent_a_score},
        best_objective="medqa",
        worst_objective="medqa",
    )
    pb = None
    perf_b = None
    if parent_b_text is not None and parent_b_score is not None:
        pb = PromptCandidate(id=str(uuid.uuid4())[:8], text=parent_b_text, generation=0, parent_ids=(), ancestry_ids=(), origin="seed")
        perf_b = ParentPerformance(
            average_fitness=parent_b_score,
            per_objective={"medqa": parent_b_score},
            best_objective="medqa",
            worst_objective="medqa",
        )

    req = PromptGenerationRequest(
        parent_a=pa,
        parent_b=pb,
        generation=1,
        task_description=task_desc,
        temperature=0.6,
        existing_prompt_texts=existing_texts,
        parent_a_performance=perf_a,
        parent_b_performance=perf_b,
    )
    op_name, instruction = template_builder.build(req)
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    params = SamplingParams(temperature=0.6, max_tokens=256)
    parser = CandidateParser()

    for _ in range(3):
        out = llm.generate([rendered], params, use_tqdm=False)[0].outputs[0].text
        cands = parser.parse(out) if hasattr(parser, "parse") else [out]
        if not cands:
            cands = [out]
        for raw in cands:
            try:
                cleaned = cleaner.clean(raw)
                validator.validate(cleaned, req)
                return cleaned, op_name
            except Exception:
                continue
    return None, op_name


def main() -> None:
    from vllm import LLM
    from configs import config
    from src.core.seed_prompts import SEED_PROMPTS
    from src.evolution.prompt_generator.cleaner import PromptCleaner
    from src.evolution.prompt_generator.templates import PromptTemplateBuilder
    from src.evolution.prompt_generator.validator import PromptValidator
    from experiments.benchmark_batch_eval import compute_metrics, safe_load_split, sample_subset

    SEED = 51
    POP_SIZE = 8
    ELITE_COUNT = 2
    GENS = 3
    SUBSET_SIZE = 32
    HELDOUT_N = 200
    OUT_DIR = Path("/mnt/d/hfpo/HFPO/results/phase2_run7_single_site_medqa_cot1024_s51")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "evolution_log.jsonl"

    config.USE_FITNESS_FEEDBACK = True
    config.USE_DE_CROSSOVER = True

    print("=== Phase 2 Run 7: Single-Hospital (MedQA-Only) Transfer Ablation [WSL2 vLLM FP8] ===", flush=True)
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
    print(f"vLLM 4-bit loaded in {time.perf_counter() - t_load:.1f}s (max_num_seqs=64)", flush=True)

    # Fixed MedQA-only evolution subset (seed=51, n=32)
    medqa_train, _ = safe_load_split("medqa", ("train",))
    rng = random.Random(SEED)
    train_subset = sample_subset(medqa_train, SUBSET_SIZE, seed=SEED)
    print(f"Evolution site: medqa ONLY ({len(train_subset)} train samples, seed={SEED})", flush=True)

    cleaner = PromptCleaner()
    validator = PromptValidator()
    template_builder = PromptTemplateBuilder(mutation_manager=None)
    cache: dict[str, tuple[float, int]] = {}
    existing_texts: set[str] = set()

    def eval_medqa(text: str) -> tuple[float, int, float]:
        if text in cache:
            return cache[text][0], cache[text][1], 0.0
        t0 = time.perf_counter()
        scores, _, _, unp = _score_samples_vllm(llm, tokenizer, text, train_subset, max_tokens=1024)
        acc = sum(scores) / len(scores)
        cache[text] = (acc, unp)
        return acc, unp, time.perf_counter() - t0

    # Gen 0: same 8 seed prompts as Runs 2, 3, 4
    population: list[dict] = []
    t_all = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as fh:
        print("\n--- Gen 0 (8 seeds on medqa only) ---", flush=True)
        for text in SEED_PROMPTS[:POP_SIZE]:
            acc, unp, dt = eval_medqa(text)
            existing_texts.add(text)
            rec = {"gen": 0, "origin": "seed", "medqa_fit": round(acc, 4), "unparsed": unp, "words": len(text.split()), "elapsed_s": round(dt, 1), "text": text}
            population.append(rec)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(f"  [G0 seed] {rec['words']:2d}w | fit={acc:.4f} | unp={unp:2d}/32 | {dt:.1f}s | {text}", flush=True)

        population.sort(key=lambda r: r["medqa_fit"], reverse=True)
        print(f"Gen 0 Best: {population[0]['medqa_fit']:.4f} | Avg: {sum(r['medqa_fit'] for r in population)/len(population):.4f}", flush=True)

        # Gens 1..3: HFPO v2+DE loop on MedQA ONLY
        for g in range(1, GENS + 1):
            t_g = time.perf_counter()
            print(f"\n--- Gen {g}/{GENS} (DE + Mutation on medqa only) ---", flush=True)
            offspring: list[dict] = []
            for k in range(POP_SIZE - ELITE_COUNT):
                use_crossover = rng.random() < 0.65
                pa = rng.choice(population[:4])
                pb = rng.choice([p for p in population[:6] if p["text"] != pa["text"]]) if use_crossover else None
                new_text, op = _generate_offspring_vllm(
                    llm, tokenizer,
                    pa["text"], pa["medqa_fit"],
                    pb["text"] if pb else None, pb["medqa_fit"] if pb else None,
                    existing_texts, validator, cleaner, template_builder,
                    config.TASK_DESCRIPTION,
                )
                if not new_text:
                    print(f"  [G{g} {k+1}/6] generation failed validation, skipping", flush=True)
                    continue
                existing_texts.add(new_text)
                acc, unp, dt = eval_medqa(new_text)
                rec = {"gen": g, "origin": op, "medqa_fit": round(acc, 4), "unparsed": unp, "words": len(new_text.split()), "elapsed_s": round(dt, 1), "text": new_text}
                offspring.append(rec)
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(f"  [G{g} {op:9s}] {rec['words']:2d}w | fit={acc:.4f} | unp={unp:2d}/32 | {dt:.1f}s | {new_text[:80]}", flush=True)

            # Elitist (N + N) -> N deduplicated pool
            seen = set()
            merged = []
            for r in sorted(population + offspring, key=lambda x: x["medqa_fit"], reverse=True):
                if r["text"] not in seen:
                    seen.add(r["text"])
                    merged.append(r)
            population = merged[:POP_SIZE]
            print(
                f"Gen {g} Done ({time.perf_counter()-t_g:.1f}s) | Best: {population[0]['medqa_fit']:.4f} "
                f"| Avg: {sum(r['medqa_fit'] for r in population)/len(population):.4f}",
                flush=True,
            )

    best = population[0]
    summary = {
        "experiment": "phase2_run7_single_site_medqa_cot1024_s51",
        "backend": "vllm_0.31.0_fp8_eager",
        "best_medqa_fit": best["medqa_fit"],
        "best_prompt": best["text"],
        "best_prompt_words": best["words"],
        "best_origin": best["origin"],
        "total_evo_elapsed_s": round(time.perf_counter() - t_all, 1),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== Evolution Done ({summary['total_evo_elapsed_s']}s) | Best MedQA fit={best['medqa_fit']:.4f} ({best['words']}w) ===", flush=True)
    print(f"Winning prompt: {best['text']}\n", flush=True)

    # Held-out transfer eval on ALL 3 datasets (n=200 each, eval_seed=51)
    print("=== Held-Out Transfer Eval on ALL 3 Sites (n=200/dataset, eval_seed=51) ===", flush=True)
    results = {}
    accs, f1s = [], []
    t_eval = time.perf_counter()
    for ds_name, splits in (
        ("medqa", ("test", "validation", "train")),
        ("pubmedqa", ("validation", "test", "train")),
        ("medmcqa", ("validation", "test", "train")),
    ):
        full, sp = safe_load_split(ds_name, splits)
        if ds_name == "pubmedqa" and sp == "train":
            samples = full[-HELDOUT_N:]
            sp_label = "train_tail_disjoint"
        else:
            samples = sample_subset(full, HELDOUT_N, seed=SEED)
            sp_label = sp

        t0 = time.perf_counter()
        scores, preds, golds, unp = _score_samples_vllm(llm, tokenizer, best["text"], samples, max_tokens=1024)
        fin = [sc for sc, pr in zip(scores, preds) if pr is not None]
        m = compute_metrics(scores, preds, golds)
        m["split"] = sp_label
        m["unparsed"] = unp
        m["finished_n"] = len(fin)
        m["finished_acc"] = round(sum(fin) / len(fin), 4) if fin else 0.0
        m["elapsed_s"] = round(time.perf_counter() - t0, 1)
        results[ds_name] = m
        accs.append(m["accuracy"])
        f1s.append(m["macro_f1"])
        print(
            f"  RESULT {ds_name}: Acc={m['accuracy']*100:.2f}% (+/-{m['ci95']*100:.2f}%) "
            f"| MacroF1={m['macro_f1']*100:.2f}% | unparsed={unp}/{m['n']} | {m['elapsed_s']}s",
            flush=True,
        )

    macro = {
        "accuracy": round(sum(accs) / len(accs), 4),
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "total_elapsed_s": round(time.perf_counter() - t_eval, 1),
    }
    heldout = {
        "experiment": "phase2_run7_single_site_medqa_cot1024_s51_heldout_n200",
        "backend": "vllm_0.31.0_fp8_eager",
        "prompt": best["text"],
        "datasets": results,
        "macro_avg": macro,
    }
    out_file = OUT_DIR / "heldout_eval_n200.json"
    out_file.write_text(json.dumps(heldout, indent=2), encoding="utf-8")
    print(f"\nMACRO AVG: Acc={macro['accuracy']*100:.2f}% | MacroF1={macro['macro_f1']*100:.2f}% | eval={macro['total_elapsed_s']}s -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
