#!/usr/bin/env python3
"""
Phase 2 — Run 3: Compute-Matched Random Search Baseline (CONCISE_COT_1024).

Matches Phase 2 Run 2 (HFPO v2 + DE, pop=8, elite=2, completed gens 0-2):
  - Same 8 seed prompts (evaluated first) + 12 random unguided mutations = 20 total candidates
  - Same fixed subset_size=32 samples/hospital (medqa, pubmedqa, medmcqa), RANDOM_SEED=51
  - Same evaluator settings: cot=True, enable_thinking=False, max_new_tokens=1024, batch_size=8
  - NO fitness feedback, NO DE crossover, NO elitist parent selection
  - Automatically runs held-out n=200/dataset eval on the winning prompt.

Outputs under --output-dir (default: results/phase2_run3_random_search_cot1024_s51):
  - random_search.jsonl       (one line per candidate, flushed immediately)
  - summary.json              (best candidate + running-best curve)
  - heldout_eval_n200.json    (Table 1 held-out metrics, identical format to Run 1 & Run 2)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
import uuid
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from configs import config
from src.core.lineage_tracker import LineageTracker
from src.core.prompt_candidate import PromptCandidate
from src.core.seed_prompts import SEED_PROMPTS
from src.data.loader import load_dataset
from src.evaluation import scorer
from src.evaluation.qwen_evaluator import QwenEvaluator
from src.evolution.prompt_generator.candidate_parser import CandidateParser
from src.evolution.prompt_generator.cleaner import PromptCleaner
from src.evolution.prompt_generator.generator import PromptGenerator
from src.evolution.prompt_generator.models import PromptGenerationRequest
from src.evolution.prompt_generator.similarity_selector import PromptSimilaritySelector
from src.evolution.prompt_generator.templates import PromptTemplateBuilder
from src.evolution.prompt_generator.validator import PromptValidator
from src.federated.hospital_client import HospitalClient
from experiments.run_evolution import _QwenReasoningLLM
from src.llms.loader import load_model
from experiments.benchmark_batch_eval import (
    compute_metrics,
    safe_load_split,
    sample_subset,
)

HOSPITAL_DATASET_NAMES = ("medqa", "pubmedqa", "medmcqa")


def _build_hospitals(model, tokenizer, subset_size: int, batch_size: int, max_tokens: int, seed: int):
    hospitals = []
    rng = random.Random(seed)
    for dataset_name in HOSPITAL_DATASET_NAMES:
        dataset = load_dataset(dataset_name, split=config.DATASET_SPLIT)
        if len(dataset) > subset_size:
            indices = rng.sample(range(len(dataset)), subset_size)
            if hasattr(dataset, "select"):
                dataset = dataset.select(indices)
            else:
                dataset = [dataset[i] for i in indices]
        print(f"  {dataset_name}: {len(dataset)} train samples (seed={seed})", flush=True)
        hospitals.append(
            HospitalClient(
                hospital_id=dataset_name,
                dataset=dataset,
                evaluator=QwenEvaluator(
                    model=model,
                    tokenizer=tokenizer,
                    cot=True,
                    max_new_tokens=max_tokens,
                    enable_thinking=False,
                ),
                batch_size=batch_size,
            )
        )
    return hospitals


def _evaluate_prompt(candidate: PromptCandidate, hospitals: list[HospitalClient]) -> tuple[dict[str, float], float]:
    per_obj: dict[str, float] = {}
    for h in hospitals:
        res = h.evaluate_prompt(candidate)
        per_obj[h.hospital_id] = float(res.score)
    avg = sum(per_obj.values()) / len(per_obj)
    return per_obj, avg


def _run_heldout_eval(
    model,
    tokenizer,
    prompt_text: str,
    n: int,
    batch_size: int,
    max_tokens: int,
    seed: int,
    out_path: Path,
) -> dict:
    print(f"\n=== Held-Out Eval (n={n}/dataset, bs={batch_size}, CONCISE_COT_{max_tokens}) ===", flush=True)
    print(f"Winning prompt ({len(prompt_text.split())} words): {prompt_text}\n", flush=True)
    results = {}
    accs, f1s = [], []
    t_total = time.perf_counter()

    for ds_name, splits in (
        ("medqa", ("test", "validation", "train")),
        ("pubmedqa", ("validation", "test", "train")),
        ("medmcqa", ("validation", "test", "train")),
    ):
        full, sp = safe_load_split(ds_name, splits)
        if ds_name == "pubmedqa" and sp == "train":
            samples = full[-n:]
            sp_label = "train_tail_disjoint"
        else:
            samples = sample_subset(full, n, seed=seed)
            sp_label = sp

        t0 = time.perf_counter()
        raw = []
        for i in range(0, len(samples), batch_size):
            chunk = samples[i : i + batch_size]
            raw.extend(
                scorer.score_batch(
                    model,
                    tokenizer,
                    prompt_text,
                    chunk,
                    cot=True,
                    max_new_tokens=max_tokens,
                    enable_thinking=False,
                )
            )
            done = min(i + batch_size, len(samples))
            if done % (batch_size * 4) == 0 or done == len(samples):
                print(f"  {ds_name}: {done}/{len(samples)} ({time.perf_counter() - t0:.1f}s)", flush=True)

        scores = [r[0] for r in raw]
        preds = [r[1] for r in raw]
        golds = [s["answer"] for s in samples]
        unparsed = sum(1 for p in preds if p is None)
        fin = [s for s, p in zip(scores, preds) if p is not None]
        fin_acc = round(sum(fin) / len(fin), 4) if fin else 0.0

        m = compute_metrics(scores, preds, golds)
        m["split"] = sp_label
        m["unparsed"] = unparsed
        m["finished_n"] = len(fin)
        m["finished_acc"] = fin_acc
        m["elapsed_s"] = round(time.perf_counter() - t0, 1)
        results[ds_name] = m
        accs.append(m["accuracy"])
        f1s.append(m["macro_f1"])

        print(
            f"  RESULT {ds_name}: Acc={m['accuracy']*100:.2f}% (+/-{m['ci95']*100:.2f}%) "
            f"| MacroF1={m['macro_f1']*100:.2f}% | unparsed={unparsed}/{m['n']} "
            f"| {m['elapsed_s']}s",
            flush=True,
        )

    macro = {
        "accuracy": round(sum(accs) / len(accs), 4),
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "total_elapsed_s": round(time.perf_counter() - t_total, 1),
    }
    output = {
        "experiment": "phase2_run3_random_search_cot1024_s51_heldout_n200",
        "prompt": prompt_text,
        "batch_size": batch_size,
        "datasets": results,
        "macro_avg": macro,
    }
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(
        f"\nMACRO AVG: Acc={macro['accuracy']*100:.2f}% | MacroF1={macro['macro_f1']*100:.2f}% "
        f"| total={macro['total_elapsed_s']}s -> {out_path}",
        flush=True,
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=int, default=20, help="Total prompts (8 seeds + N random mutations)")
    parser.add_argument("--subset-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=config.EVAL_BATCH_SIZE)
    parser.add_argument("--max-tokens", type=int, default=config.MAX_NEW_TOKENS_COT)
    parser.add_argument("--heldout-n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--output-dir", default="results/phase2_run3_random_search_cot1024_s51")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "random_search.jsonl"

    # Disable fitness feedback during random search
    config.USE_FITNESS_FEEDBACK = False

    print(
        f"=== Phase 2 Run 3: Random Search (candidates={args.candidates}, subset={args.subset_size}/hosp, "
        f"bs={args.batch_size}, CONCISE_COT_{args.max_tokens}, seed={args.seed}) ===",
        flush=True,
    )
    model, tokenizer = load_model(config.DEFAULT_MODEL)
    hospitals = _build_hospitals(model, tokenizer, args.subset_size, args.batch_size, args.max_tokens, args.seed)

    llm = _QwenReasoningLLM(model=model, tokenizer=tokenizer, max_new_tokens=config.MAX_NEW_TOKENS)
    lineage_tracker = LineageTracker()
    prompt_generator = PromptGenerator(
        llm=llm,
        template_builder=PromptTemplateBuilder(mutation_manager=None),
        candidate_parser=CandidateParser(),
        similarity_selector=PromptSimilaritySelector(),
        cleaner=PromptCleaner(),
        validator=PromptValidator(),
        lineage_tracker=lineage_tracker,
    )

    rng = random.Random(args.seed + 303)
    existing_texts: set[str] = set()
    seed_pool = list(SEED_PROMPTS[:8])

    best_score = -1.0
    best_prompt = ""
    records: list[dict] = []
    t_start = time.perf_counter()

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for idx in range(args.candidates):
            t_c = time.perf_counter()
            if idx < len(seed_pool):
                origin = "seed"
                text = seed_pool[idx]
                candidate = PromptCandidate(
                    id=str(uuid.uuid4())[:8],
                    text=text,
                    generation=0,
                    parent_ids=(),
                    ancestry_ids=(),
                    origin=origin,
                )
                existing_texts.add(text)
            else:
                origin = "random_mutation"
                parent_text = rng.choice(seed_pool)
                parent = PromptCandidate(
                    id=str(uuid.uuid4())[:8],
                    text=parent_text,
                    generation=0,
                    parent_ids=(),
                    ancestry_ids=(),
                    origin="seed",
                )
                lineage_tracker.register(parent)
                req = PromptGenerationRequest(
                    parent_a=parent,
                    parent_b=None,
                    generation=1,
                    task_description=config.TASK_DESCRIPTION,
                    temperature=config.TEMPERATURE,
                    existing_prompt_texts=existing_texts,
                    parent_a_performance=None,
                    parent_b_performance=None,
                )
                candidate = None
                for attempt in range(3):
                    try:
                        res = prompt_generator.generate(req)
                        candidate = res.candidate
                        break
                    except Exception as exc:
                        print(f"  [warn] gen attempt {attempt+1}/3 failed: {exc}", flush=True)
                if candidate is None:
                    print(f"  [skip] candidate {idx+1}: generation failed 3 times", flush=True)
                    continue
                existing_texts.add(candidate.text)

            per_obj, avg = _evaluate_prompt(candidate, hospitals)
            elapsed = time.perf_counter() - t_c
            if avg > best_score:
                best_score = avg
                best_prompt = candidate.text

            rec = {
                "index": idx + 1,
                "id": candidate.id,
                "origin": origin,
                "words": len(candidate.text.split()),
                "chars": len(candidate.text),
                "per_objective": {k: round(v, 4) for k, v in per_obj.items()},
                "fitness": round(avg, 4),
                "best_so_far": round(best_score, 4),
                "elapsed_s": round(elapsed, 1),
                "text": candidate.text,
            }
            records.append(rec)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()

            print(
                f"[{idx+1:2d}/{args.candidates}] {origin:15s} | {rec['words']:2d}w | "
                f"fit={avg:.4f} (best={best_score:.4f}) | {per_obj} | {elapsed:.1f}s",
                flush=True,
            )

    summary = {
        "experiment": "phase2_run3_random_search_cot1024_s51",
        "candidates_evaluated": len(records),
        "best_fitness": round(best_score, 4),
        "best_prompt": best_prompt,
        "best_prompt_words": len(best_prompt.split()),
        "total_search_elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== Random Search Done: best={best_score:.4f} ({summary['total_search_elapsed_s']}s) ===", flush=True)

    _run_heldout_eval(
        model=model,
        tokenizer=tokenizer,
        prompt_text=best_prompt,
        n=args.heldout_n,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens,
        seed=args.seed,
        out_path=out_dir / "heldout_eval_n200.json",
    )


if __name__ == "__main__":
    main()
