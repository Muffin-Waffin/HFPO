#!/usr/bin/env python3
"""
Phase 2 — Multi-Seed HFPO v2+DE Runner (CONCISE_COT_1024).

Uses an independent evolution seed (--seed, e.g. 102 or 203) while evaluating
the winning prompt on the EXACT SAME held-out n=200/dataset set (eval_seed=51)
as Runs 1–4 for clean mean +/- std and paired McNemar comparisons.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from configs import config
from experiments import run_evolution
from experiments.run_phase2_random_search import _run_heldout_eval
from src.llms.loader import load_model


def _find_best_prompt(out_dir: Path) -> tuple[str, float, str]:
    best_score = -1.0
    best_text = ""
    best_id = ""
    for ckpt in sorted(out_dir.rglob("population_checkpoint_*.json")):
        data = json.loads(ckpt.read_text(encoding="utf-8"))
        candidates = data if isinstance(data, list) else data.get("candidates", data.get("population", []))
        for c in candidates:
            fit = c.get("fitness")
            if fit is None:
                continue
            if isinstance(fit, dict):
                vals = [v for v in fit.values() if isinstance(v, (int, float))]
                if not vals:
                    continue
                score = sum(vals) / len(vals)
            else:
                score = float(fit)
            if score > best_score:
                best_score = score
                best_text = c.get("text", "")
                best_id = str(c.get("id", ""))[:8]
    return best_text, best_score, best_id


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True, help="Evolution random seed (e.g. 102, 203)")
    parser.add_argument("--eval-seed", type=int, default=51, help="Held-out eval seed (keep 51 to match Runs 1-4)")
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--pop-size", type=int, default=8)
    parser.add_argument("--subset-size", type=int, default=32)
    parser.add_argument("--heldout-n", type=int, default=200)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    out_dir = Path(args.output_dir or f"results/phase2_hfpo_v2_de_cot1024_s{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Set evolution seed + ensure HFPO v2+DE flags are all ON
    config.RANDOM_SEED = args.seed
    config.USE_FITNESS_FEEDBACK = True
    config.USE_DE_CROSSOVER = True
    config.USE_ELITIST_SURVIVOR_POOL = True
    # Also update module-level constants already imported inside run_evolution
    run_evolution.RANDOM_SEED = args.seed
    run_evolution.TOURNAMENT_RANDOM_SEED = args.seed

    print(
        f"=== Phase 2 HFPO v2+DE Seed {args.seed} "
        f"(pop={args.pop_size}, gens={args.generations}, subset={args.subset_size}, "
        f"bs={config.EVAL_BATCH_SIZE}, CONCISE_COT_{config.MAX_NEW_TOKENS_COT}, "
        f"eval_seed={args.eval_seed}) ===",
        flush=True,
    )

    sys.argv = [
        "run_evolution",
        "--generations", str(args.generations),
        "--pop-size", str(args.pop_size),
        "--subset-size", str(args.subset_size),
        "--output-dir", str(out_dir),
    ]
    run_evolution.main()

    best_text, best_score, best_id = _find_best_prompt(out_dir)
    if not best_text:
        raise RuntimeError(f"Could not find evaluated winning prompt under {out_dir}")

    print(
        f"\n=== Seed {args.seed} Best: id={best_id} | search_fit={best_score:.4f} | "
        f"words={len(best_text.split())} ===\n{best_text}\n",
        flush=True,
    )

    model, tokenizer = load_model(config.DEFAULT_MODEL)
    _run_heldout_eval(
        model=model,
        tokenizer=tokenizer,
        prompt_text=best_text,
        n=args.heldout_n,
        batch_size=config.EVAL_BATCH_SIZE,
        max_tokens=config.MAX_NEW_TOKENS_COT,
        seed=args.eval_seed,
        out_path=out_dir / "heldout_eval_n200.json",
    )


if __name__ == "__main__":
    main()
