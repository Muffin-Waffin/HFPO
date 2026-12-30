#!/usr/bin/env python3
"""
Phase 2 — Run 4: Local EvoPrompt-GA Baseline (CONCISE_COT_1024, Seed 51).

Exact same compute budget as Phase 2 Run 2 (HFPO v2 + DE):
  - pop=8, elite=2, gens=3, subset=32/hospital (medqa, pubmedqa, medmcqa)
  - EVAL_BATCH_SIZE=8, cot=True, enable_thinking=False, max_new_tokens=1024
  - Disables HFPO v2 + DE upgrades:
      USE_FITNESS_FEEDBACK = False
      USE_DE_CROSSOVER = False
      USE_ELITIST_SURVIVOR_POOL = False
  - Automatically evaluates the winning prompt on held-out n=200/dataset splits.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from configs import config
from experiments import run_evolution
from experiments.run_phase2_random_search import _run_heldout_eval
from src.llms.loader import load_model

OUT_DIR = Path("results/phase2_run4_evoprompt_ga_cot1024_s51")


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
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Classic EvoPrompt-GA: NO FitnessVector feedback, NO DE crossover, NO (N+N)->N survivor pool
    config.USE_FITNESS_FEEDBACK = False
    config.USE_DE_CROSSOVER = False
    config.USE_ELITIST_SURVIVOR_POOL = False

    print(
        "=== Phase 2 Run 4: Local EvoPrompt-GA Baseline "
        f"(pop=8, gens=3, subset=32, bs={config.EVAL_BATCH_SIZE}, CONCISE_COT_{config.MAX_NEW_TOKENS_COT}, "
        f"seed={config.RANDOM_SEED}) ===",
        flush=True,
    )
    print(
        f"Flags: USE_FITNESS_FEEDBACK={config.USE_FITNESS_FEEDBACK}, "
        f"USE_DE_CROSSOVER={config.USE_DE_CROSSOVER}, "
        f"USE_ELITIST_SURVIVOR_POOL={config.USE_ELITIST_SURVIVOR_POOL}",
        flush=True,
    )

    sys.argv = [
        "run_evolution",
        "--generations", "3",
        "--pop-size", "8",
        "--subset-size", "32",
        "--output-dir", str(OUT_DIR),
    ]
    run_evolution.main()

    best_text, best_score, best_id = _find_best_prompt(OUT_DIR)
    if not best_text:
        raise RuntimeError(f"Could not find evaluated winning prompt under {OUT_DIR}")

    print(
        f"\n=== EvoPrompt-GA Best: id={best_id} | search_fit={best_score:.4f} | "
        f"words={len(best_text.split())} ===\n{best_text}\n",
        flush=True,
    )

    model, tokenizer = load_model(config.DEFAULT_MODEL)
    _run_heldout_eval(
        model=model,
        tokenizer=tokenizer,
        prompt_text=best_text,
        n=200,
        batch_size=config.EVAL_BATCH_SIZE,
        max_tokens=config.MAX_NEW_TOKENS_COT,
        seed=config.RANDOM_SEED,
        out_path=OUT_DIR / "heldout_eval_n200.json",
    )


if __name__ == "__main__":
    main()
