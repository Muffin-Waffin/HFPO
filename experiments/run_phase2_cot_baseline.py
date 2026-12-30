#!/usr/bin/env python3
"""
Phase 2 — Run 1: Held-Out Zero-Shot CONCISE_COT_1024 Baseline.

Evaluates BASELINE_PROMPTS['cot'] with cot=True, enable_thinking=False,
max_new_tokens=1024, batch_size=16 across MedQA (test), PubMedQA
(train_tail_disjoint), and MedMCQA (validation).

Saves Accuracy, SE, 95% CI, Macro F1, unparsed count, finished-only
accuracy, and timing to results/phase2_run1_cot1024_baseline.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.evaluation import scorer
from src.llms.loader import load_model
from src.prompts.baseline import BASELINE_PROMPTS
from experiments.benchmark_batch_eval import (
    compute_metrics,
    safe_load_split,
    sample_subset,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="4b")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=51)
    parser.add_argument("--out", default="results/phase2_run1_cot1024_baseline.json")
    args = parser.parse_args()

    print(f"=== Phase 2 Run 1: CONCISE_COT_{args.max_tokens} Baseline (model={args.model}, n={args.n}/dataset) ===")
    model, tok = load_model(args.model)
    prompt_text = BASELINE_PROMPTS["cot"]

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
            samples = full[-args.n :]
            sp_label = "train_tail_disjoint"
        else:
            samples = sample_subset(full, args.n, seed=args.seed)
            sp_label = sp

        print(f"\n--- {ds_name} (n={len(samples)}, split='{sp_label}') ---")
        t0 = time.perf_counter()
        raw = []
        for i in range(0, len(samples), args.batch_size):
            chunk = samples[i : i + args.batch_size]
            raw.extend(
                scorer.score_batch(
                    model,
                    tok,
                    prompt_text,
                    chunk,
                    cot=True,
                    max_new_tokens=args.max_tokens,
                    enable_thinking=False,
                )
            )
            done = min(i + args.batch_size, len(samples))
            print(f"  progress: {done}/{len(samples)} ({time.perf_counter() - t0:.1f}s)")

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
            f"| fin_acc={fin_acc*100:.2f}% | {m['elapsed_s']}s"
        )

    macro = {
        "accuracy": round(sum(accs) / len(accs), 4),
        "macro_f1": round(sum(f1s) / len(f1s), 4),
        "total_elapsed_s": round(time.perf_counter() - t_total, 1),
    }
    output = {
        "experiment": "phase2_run1_cot1024_baseline",
        "model_key": args.model,
        "cot": True,
        "enable_thinking": False,
        "max_new_tokens": args.max_tokens,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "datasets": results,
        "macro_avg": macro,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\n=== MACRO AVG: Acc={macro['accuracy']*100:.2f}% | MacroF1={macro['macro_f1']*100:.2f}% | total={macro['total_elapsed_s']}s ===")
    print(f"SAVED: {out_path.resolve()}")


if __name__ == "__main__":
    main()
