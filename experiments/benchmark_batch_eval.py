#!/usr/bin/env python3
"""
Real-GPU A/B Speedup Benchmark & Held-Out Multi-Metric Evaluation for HFPO.

Part A: Compares old (bs=1, max_new_tokens=256) vs. new (bs=16, max_new_tokens=8)
        on 32 real MedQA samples to prove prediction agreement & measured speedup.

Part B: Evaluates baseline prompts + saved HFPO best prompts on held-out
        splits of MedQA, PubMedQA, and MedMCQA (reporting Accuracy, SE, 95% CI,
        and Macro F1).

Usage:
    python -m experiments.benchmark_batch_eval --model 4b --ab-n 32 --eval-n 200
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

from configs import config
from src.data.loader import load_dataset
from src.evaluation import scorer
from src.llms.loader import load_model
from src.prompts.baseline import BASELINE_PROMPTS


def compute_metrics(scores: list[int], preds: list[Any], golds: list[Any]) -> dict[str, float]:
    n = len(scores)
    if n == 0:
        return {"n": 0, "accuracy": 0.0, "se": 0.0, "ci95": 0.0, "macro_f1": 0.0}
    acc = sum(scores) / n
    se = math.sqrt(acc * (1.0 - acc) / n)
    ci95 = 1.96 * se

    labels = sorted({str(g) for g in golds})
    f1s = []
    for lbl in labels:
        tp = sum(1 for p, g in zip(preds, golds) if str(p) == lbl and str(g) == lbl)
        fp = sum(1 for p, g in zip(preds, golds) if str(p) == lbl and str(g) != lbl)
        fn = sum(1 for p, g in zip(preds, golds) if str(p) != lbl and str(g) == lbl)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0
    return {
        "n": n,
        "accuracy": round(acc, 4),
        "se": round(se, 4),
        "ci95": round(ci95, 4),
        "macro_f1": round(macro_f1, 4),
    }


def safe_load_split(dataset_name: str, preferred_splits: tuple[str, ...]) -> tuple[list[dict[str, Any]], str]:
    last_err = None
    for sp in preferred_splits:
        try:
            ds = load_dataset(dataset_name, split=sp)
            if len(ds) > 0:
                return list(ds), sp
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Could not load {dataset_name} for splits {preferred_splits}: {last_err}")


def sample_subset(data: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    if n >= len(data):
        return data
    rng = random.Random(seed)
    idx = rng.sample(range(len(data)), n)
    return [data[i] for i in idx]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="4b", choices=list(config.MODEL_REGISTRY.keys()))
    parser.add_argument("--ab-n", type=int, default=32)
    parser.add_argument("--eval-n", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=config.EVAL_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=51)
    parser.add_argument("--out", default="results/ab_and_heldout_eval.json")
    args = parser.parse_args()

    print(f"=== Loading model '{args.model}' ({config.MODEL_REGISTRY[args.model]['model_name']}) ===")
    t0 = time.perf_counter()
    model, tokenizer = load_model(args.model)
    print(f"Model loaded in {time.perf_counter() - t0:.1f}s")

    # ------------------------------------------------------------------
    # Part A: A/B Speedup & Parity Benchmark on MedQA
    # ------------------------------------------------------------------
    medqa_full, medqa_split = safe_load_split("medqa", ("test", "validation", "train"))
    ab_samples = sample_subset(medqa_full, args.ab_n, seed=args.seed)
    ab_prompt = BASELINE_PROMPTS["expert"]

    print(f"\n=== PART A: A/B Check on {len(ab_samples)} MedQA samples (split='{medqa_split}') ===")
    t_old = time.perf_counter()
    old_res = [
        scorer.score_sample(model, tokenizer, ab_prompt, s, cot=False, max_new_tokens=256)
        for s in ab_samples
    ]
    old_time = time.perf_counter() - t_old
    old_scores = [r[0] for r in old_res]
    old_preds = [r[1] for r in old_res]

    t_new = time.perf_counter()
    new_res = []
    for i in range(0, len(ab_samples), args.batch_size):
        new_res.extend(
            scorer.score_batch(
                model,
                tokenizer,
                ab_prompt,
                ab_samples[i : i + args.batch_size],
                cot=False,
                max_new_tokens=config.MAX_NEW_TOKENS_EVAL,
            )
        )
    new_time = time.perf_counter() - t_new
    new_scores = [r[0] for r in new_res]
    new_preds = [r[1] for r in new_res]

    agree = sum(1 for o, n in zip(old_preds, new_preds) if o == n) / len(ab_samples)
    speedup = old_time / new_time if new_time > 0 else 0.0
    ab_report = {
        "dataset": "medqa",
        "split": medqa_split,
        "n": len(ab_samples),
        "batch_size": args.batch_size,
        "old_time_s": round(old_time, 2),
        "new_time_s": round(new_time, 2),
        "speedup_x": round(speedup, 2),
        "old_acc": round(sum(old_scores) / len(old_scores), 4),
        "new_acc": round(sum(new_scores) / len(new_scores), 4),
        "prediction_agreement": round(agree, 4),
    }
    print(json.dumps(ab_report, indent=2))

    # ------------------------------------------------------------------
    # Part B: Held-Out Multi-Dataset Evaluation (Accuracy + SE + Macro F1)
    # ------------------------------------------------------------------
    print(f"\n=== PART B: Held-Out Eval (n={args.eval_n}/dataset, batch_size={args.batch_size}) ===")
    datasets_map = {}
    for ds_name, splits in (
        ("medqa", ("test", "validation", "train")),
        ("pubmedqa", ("validation", "test", "train")),
        ("medmcqa", ("validation", "test", "train")),
    ):
        full, sp = safe_load_split(ds_name, splits)
        if ds_name == "pubmedqa" and sp == "train":
            # Keep tail slice disjoint from the first-100 train evolution subset
            sub = full[-args.eval_n :] if len(full) >= args.eval_n * 2 else sample_subset(full, args.eval_n, seed=args.seed + 999)
            sp_label = "train_tail_disjoint"
        else:
            sub = sample_subset(full, args.eval_n, seed=args.seed)
            sp_label = sp
        datasets_map[ds_name] = (sub, sp_label)
        print(f"  Loaded {ds_name}: n={len(sub)} (split='{sp_label}', total_avail={len(full)})")

    prompts_to_eval = {
        "expert": BASELINE_PROMPTS["expert"],
        "board_exam": BASELINE_PROMPTS["board_exam"],
        "hfpo_gen5_elite": (
            "Identify the option that best represents the clinical judgment of an experienced "
            "practitioner, emphasizing evidence-based decision-making and the avoidance of "
            "misleading or irrelevant choices."
        ),
        "hfpo_gen6_crossover": (
            "Select the option that best reflects current clinical guidelines and provides "
            "the most direct, evidence-based response to the question."
        ),
    }

    eval_results: dict[str, Any] = {}
    for p_name, p_text in prompts_to_eval.items():
        print(f"\n--- Evaluating prompt: {p_name} ---")
        eval_results[p_name] = {}
        accs = []
        f1s = []
        t_p = time.perf_counter()
        for ds_name, (samples, sp_label) in datasets_map.items():
            res = []
            for i in range(0, len(samples), args.batch_size):
                res.extend(
                    scorer.score_batch(
                        model,
                        tokenizer,
                        p_text,
                        samples[i : i + args.batch_size],
                        cot=False,
                        max_new_tokens=config.MAX_NEW_TOKENS_EVAL,
                    )
                )
            scores = [r[0] for r in res]
            preds = [r[1] for r in res]
            golds = [s["answer"] for s in samples]
            m = compute_metrics(scores, preds, golds)
            m["split"] = sp_label
            eval_results[p_name][ds_name] = m
            accs.append(m["accuracy"])
            f1s.append(m["macro_f1"])
            print(
                f"  {ds_name:<9} | Acc={m['accuracy']*100:5.2f}% (±{m['ci95']*100:.2f}% 95% CI) "
                f"| MacroF1={m['macro_f1']*100:5.2f}% | n={m['n']} ({sp_label})"
            )
        macro_acc = round(sum(accs) / len(accs), 4)
        macro_f1 = round(sum(f1s) / len(f1s), 4)
        elapsed = round(time.perf_counter() - t_p, 2)
        eval_results[p_name]["macro_avg"] = {
            "accuracy": macro_acc,
            "macro_f1": macro_f1,
            "elapsed_s": elapsed,
        }
        print(
            f"  MACRO AVG | Acc={macro_acc*100:5.2f}% | MacroF1={macro_f1*100:5.2f}% | time={elapsed:.1f}s"
        )

    output = {
        "model_key": args.model,
        "model_name": config.MODEL_REGISTRY[args.model]["model_name"],
        "batch_size": args.batch_size,
        "max_new_tokens_eval": config.MAX_NEW_TOKENS_EVAL,
        "ab_benchmark": ab_report,
        "heldout_eval": eval_results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved full results to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
