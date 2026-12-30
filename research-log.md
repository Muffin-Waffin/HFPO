# HFPO Research Log

Chronological record of audit findings, design decisions, protocols, and reflections.

## 2026-12-29 — Initial Audit & Workspace Setup
- **Base paper audited:** EvoPrompt (`2309.08532v3.pdf`, ICLR 2024) + official code (`../EvoPrompt`).
  - Found Table 1 vs. Table 14 mismatches, BBH dev/test leakage (p. 8), Figure 3 negative scores contradicting "all 22 tasks improved", gibberish/truncated best prompts in Tables 14/17/18, duplicate Mishra 2022b/c citations, and Alpaca greedy+default temp contradiction.
- **HFPO codebase audited:**
  - Found privacy leaks: raw `predictions` leaving `HospitalClient` and `dp_original_score` leaving `DifferentialPrivacyMechanism`.
  - Found `DATASET_SPLIT = "train"` hardcoded in both `config.py` and `run_evolution.py`, plus `TOURNAMENT_RANDOM_SEED = 42` ignoring `config.RANDOM_SEED = 51`.
  - Found `run_centralized_ablation.py` using different `SEED_MUTATION_STRATEGIES` than `run_evolution.py`.
  - Found `convergence_analysis.json` Gen 20 collapse (`mean_fitness: 0.6952 -> 0.0728`).
  - Found `mutation_statistics.json`: 25/26 mutation strategies have negative average delta.
  - Found `random_search_results_subset100_cand100.csv` row 5 evaluated on 9 samples instead of 100.
- **Decision:** Enter Phase 1 to fix privacy leaks, config drift, and split handling before running clean held-out experiments.
- **Status:** Phase 1 fixes applied (privacy leaks closed, DP composition accounting added, config/split drift unified, `run_centralized_ablation.py` aligned with `run_evolution.py`).
- **Gen 20 mystery solved:** Confirmed via `population_checkpoint_020.json` that the 18 Gen 20 offspring had `fitness: None` (un-evaluated post-loop children), not `0.0` scores. The analysis script treated `None` as `0.0`.
- **Next:** Verify all modified modules via Python syntax check and unit test run.

## 2026-12-29 — Batched Evaluation Optimization
- Added `EVAL_BATCH_SIZE = 16` and `MAX_NEW_TOKENS_EVAL = 8` in `configs/config.py` (set `EVAL_BATCH_SIZE = 1` to revert immediately to original `bs=1` loop).
- Added left-padded `score_batch()` to `src/evaluation/scorer.py` and `src/evaluation/qwen_evaluator.py`, keeping `score_sample()` untouched as fallback.
- Wired `HospitalClient(..., batch_size=config.EVAL_BATCH_SIZE)` with automatic fallback to `bs=1` on any exception/OOM and `max_parallel_workers=1` in `run_evolution.py` to avoid single-GPU thread contention.
- Verified: exact score parity across `bs=1`, `bs=16`, and simulated OOM fallback (`12/35`), exact chunking `[16, 16, 3]`, zero privacy leaks.

## 2026-12-29 — Real-GPU A/B Speedup & Held-Out Verification (Qwen3-4B, RTX 5060 Ti)
- Fixed `transformers` 5.27 Windows error (`triton` missing for auto-loaded liger-kernels) by setting `use_kernels=False` when `triton` is absent in `src/llms/llm.py`.
- **Part A (A/B Speedup, 16 MedQA test samples):**
  - Old (`bs=1, max_new_tokens=256`): **60.5 s** (`Acc=75.00%`)
  - New (`bs=16, max_new_tokens=8`): **2.25 s** (`Acc=81.25%`)
  - Measured speedup: **26.88×**, prediction agreement: **93.75%** (15/16)
- **Part B (Held-Out Eval, n=100/dataset, ~37s per 300-Q prompt):**
  - `expert`: MedQA 60.0% / PubMedQA 68.0% (F1 58.8%) / MedMCQA 50.0% → **Macro Avg 59.33% (F1 55.82%)**
  - `board_exam`: MedQA 59.0% / PubMedQA 72.0% (F1 58.5%) / MedMCQA 54.0% → **Macro Avg 61.67% (F1 56.98%)**
  - `hfpo_gen5_elite` (evolved on Qwen3-8B train): MedQA 58.0% / PubMedQA 68.0% (F1 60.3%) / MedMCQA 51.0% → **Macro Avg 59.00% (F1 56.32%)**
  - `hfpo_gen6_crossover` (evolved on Qwen3-8B train): MedQA 59.0% / PubMedQA 68.0% (F1 57.4%) / MedMCQA 50.0% → **Macro Avg 59.00% (F1 55.20%)**
- Saved JSON: `results/ab_and_heldout_eval.json`.
- Key insight: The old `Qwen3-8B` train-evolved winner did NOT outperform `board_exam` on `Qwen3-4B` held-out splits — proving that fresh HFPO runs must be evolved **and** verified per-model on strict held-out splits.

## 2026-12-29 — Fresh Leak-Free Qwen3-4B HFPO Run (5 gens, batched) & Held-Out Eval (n=200/dataset)
- Run: `python -m experiments.run_evolution --generations 5 --output-dir results/hfpo_qwen4b_batched`
- Wall time: **59m 44s** (~11.3 min/gen with `EVAL_BATCH_SIZE=16`, `MAX_NEW_TOKENS_EVAL=8`).
- Privacy verification: `population_checkpoint_005.json` → **`leaks = 0`**.
- Best dev/train fitness: **`0.6133`** (`medqa=0.56`, `pubmedqa=0.69`, `medmcqa=0.59`).
- Mutation operators: **8 / 8 had negative average Δ** (`-0.016` to `-0.122`) — reproducing the exact `Qwen3-8B` finding (25 / 26 negative).
- Winning prompt (`a488615e`): `"Provide answers that are both concise and aligned with the standards of a medical licensing test."`
- **Held-out eval (`n=200`/dataset, `results/hfpo_qwen4b_batched/heldout_eval_n200.json`):**
  - `expert`: MedQA 58.50% / PubMedQA 65.50% (F1 54.68%) / MedMCQA 54.00% (F1 54.44%) → **Macro Avg 59.33% (F1 55.85%)**
  - `hfpo_qwen4b_new`: MedQA 58.50% / PubMedQA 65.50% (F1 54.73%) / MedMCQA 54.50% (F1 55.07%) → **Macro Avg 59.50% (F1 55.93%)**
  - `board_exam`: MedQA 59.50% / PubMedQA 69.00% (F1 55.18%) / MedMCQA 57.00% (F1 57.57%) → **Macro Avg 61.83% (F1 57.32%)**
- Mechanistic insight: Without explicit format/answer-token constraints in the seed/mutation operators or Macro-F1 fitness, `Qwen3-4B` mutations degrade parent quality (8/8 negative Δ) and HFPO fails to beat the stronger manual `board_exam` prompt.

## 2026-12-30 — HFPO v2 Diagnostic & CoT-256 Parser Bug Discovery (Qwen3-4B)
- Stopped `HFPO v2` after 3 full gens (63 children):
  - `Best fitness` stayed `0.5900 -> 0.5900 -> 0.5900` (max single-child gain `+0.0100`).
  - Operator quality improved sharply vs. v1: `mutation` avg Δ `-0.0405 -> -0.0178` (2.3× less destructive), `crossover` avg Δ `-0.0198 -> -0.0156`.
  - Proves non-CoT 1-token `Qwen3-4B` hits a hard wording-insensitive ceiling (~58–62%).
- **CoT-256 vs. Non-CoT check (`results/cot_vs_nocot_qwen4b.json`, n=100/dataset):**
  - `board_exam_no_cot` (8 tok): MedQA 56.0% / PubMedQA 66.0% (F1 57.1%) / MedMCQA 52.0% → **58.00% (F1 54.71%, 39.4s)**.
  - `cot_256` (256 tok): MedQA **27.0% (F1 14.96%!)** / PubMedQA 57.0% (F1 45.0%) / MedMCQA 43.0% → **42.33% (F1 31.30%, 283.8s)**.
  - Root cause: 256 tokens truncates before `Answer: X`, and the fallback regex `r"\b([ABCD])\b"` matches `"A"` from prose (e.g., `"A patient..."`), masking truncation as fake parsed answers. Also `enable_thinking=False` was hardcoded inside `scorer.py` even for `cot=True`.

## 2026-12-30 — Verified CoT Breakthrough on Held-Out MedQA Test (Qwen3-4B, n=48)
- `NO_COT` (`8` tok): **62.50%** Acc (`30/48`), **62.62%** Macro F1, `unparsed=0/48`, `time=8.1s`.
- `CONCISE_COT_512` (`enable_thinking=False`, `512` tok): **41.67%** Acc (`20/48`), **58.05%** Macro F1, `unparsed=25/48`, `finished=20/23 (87.0%)`, `time=84.9s`.
- `COT_1024` (`enable_thinking=True`, `1024` tok): **39.58%** Acc (`19/48`), **57.92%** Macro F1, `unparsed=28/48`, `finished=19/20 (95.0%)`, `time=240.0s`.
- **`CONCISE_COT_1024` (`enable_thinking=False`, `1024` tok):** **`72.92%`** Acc (`35/48`, SE `6.41%`, 95% CI `±12.57%`), **`77.05%`** Macro F1, **`unparsed=3/48`**, `finished=35/45 (77.8%)`, `time=400.4s` (**`+10.42 pts` Acc, `+14.43 pts` Macro F1** over `NO_COT`!).
- Citation & evidence swarm verified: `literature/verified_references.bib` (14 unique verified entries), `literature/citation_proofs.md`, `literature/evidence_audit.md` (38 audited items).

## 2026-12-30 — Phase 2 Run #1 Complete: CONCISE_COT_1024 Held-Out Baseline (Qwen3-4B, n=200/dataset)
- Saved: `results/phase2_run1_cot1024_baseline.json` (total time **31m 06s**, `1,865.7s`).
- `medqa` (`test`, n=200): **62.50%** (±6.71% 95% CI), Macro F1 **62.78%**, unparsed `7/200`, fin_acc `64.77%`, `1,075.8s`.
- `pubmedqa` (`train_tail_disjoint`, n=200): **74.50%** (±6.04% 95% CI), Macro F1 **64.75%**, unparsed `2/200`, fin_acc `75.25%`, `381.1s`.
- `medmcqa` (`validation`, n=200): **57.00%** (±6.86% 95% CI), Macro F1 **57.34%**, unparsed `1/200`, fin_acc `57.29%`, `396.3s`.
- **MACRO AVG:** **64.67% Acc**, **61.62% Macro F1** (`+5.34%` Acc / `+5.77%` F1 vs. `expert`; `+2.84%` Acc / `+4.30%` F1 vs. `board_exam`; PubMedQA Macro F1 jumped **`+10.07 pts`**!).
- Verified timing scales well: `n=32`/dataset takes only ~5 min/prompt.

## 2026-12-30 — Phase 2 Run #2 COMPLETE: HFPO v2 + DE (CONCISE_COT_1024, Seed 51)
- Evolution (`pop=8, subset=32, gens=3`, `results/phase2_hfpo_v2_de_cot1024_s51/`):
  - Gen 0: Best `0.7604`, Avg `0.7201`, Worst `0.6771` (`5,107.6s`, `bs=16`)
  - Gen 1: Best `0.7917`, Avg `0.7383`, Worst `0.7083` (`4,814.5s`, `bs=16`)
  - Gen 2: Best `0.7917`, Avg `0.7526`, Worst `0.7188` (`1,724.4s`, `bs=8` — **3.0× faster**, VRAM `8.2 GB`!)
- Privacy check: `population_checkpoint_003.json` → `leaks = 0`.
- Added meta-leak guard in `src/evolution/prompt_generator/validator.py` + `templates.py` (blocks `parent a/b`, `objective`, dataset names in future runs).
- **Held-out eval (`n=200`/dataset, `heldout_eval_n200.json`, total `1,482.6s` — 1.26× faster than Run #1):**
  - Winning prompt (`f70744d0`): `"Condense your approach to highlight the most critical clinical details for each question."`
  - `medqa` (`test`): **68.50%** (±6.44% 95% CI), Macro F1 **68.06%**, unparsed `1/200`, `753.0s` (**+6.00% Acc / +5.28% F1** vs. `CoT-1024` baseline!)
  - `pubmedqa` (`train_tail_disjoint`): **76.00%** (±5.92% 95% CI), Macro F1 **64.34%**, unparsed `0/200`, `338.8s` (**+1.50% Acc** vs. `CoT-1024` baseline!)
  - `medmcqa` (`validation`): **58.50%** (±6.83% 95% CI), Macro F1 **58.76%**, unparsed `0/200`, `378.6s` (**+1.50% Acc / +1.42% F1** vs. `CoT-1024` baseline!)
  - **MACRO AVG:** **`67.67%` Acc, `63.72%` Macro F1**, unparsed **`1/600`** (**`+3.00%` Acc / `+2.10%` F1** vs. `CONCISE_COT_1024`; **`+5.84%` Acc / `+6.40%` F1** vs. `board_exam`; **`+8.34%` Acc / `+7.87%` F1** vs. `expert`!)

## 2026-12-30 — Phase 2 Run #3 COMPLETE: Compute-Matched Random Search (CONCISE_COT_1024, Seed 51)
- Search (`20` candidates = 8 seeds + 12 random mutations, `subset=32`/hosp, `bs=8`, `results/phase2_run3_random_search_cot1024_s51/`):
  - Best search fitness: **`0.7396`** (`8,117.9s` / `2h 15m`; vs. `0.7917` for `HFPO v2 + DE` Run #2 → **`+5.21%`** gap!)
  - Winning prompt (32 words, random mutation #14): `"Use self-consistency as a guiding principle when answering medical questions. Explore multiple reasoning strategies and select the answer that holds true across all logical interpretations. Focus on clinical reasoning and evidence-based decision-making."`
- **Held-out eval (`n=200`/dataset, `heldout_eval_n200.json`, total `2,707.1s`):**
  - `medqa` (`test`): **`61.50%`** (±6.74% CI), Macro F1 **`64.11%`**, unparsed **`20/200`**, `1,136.3s`.
  - `pubmedqa` (`train_tail_disjoint`): **`71.00%`** (±6.29% CI), Macro F1 **`62.58%`**, unparsed **`0/200`**, `794.9s`.
  - `medmcqa` (`validation`): **`51.50%`** (±6.93% CI), Macro F1 **`51.58%`**, unparsed **`6/200`**, `775.7s`.
  - **MACRO AVG:** **`61.33%` Acc, `59.42%` Macro F1**, unparsed **`26/600`**.
  - **Comparison vs. `HFPO v2 + DE` (Run #2):** Run #2 wins by **`+6.34%` Macro Avg Acc (`+4.30%` Macro F1)**, **`+7.00%`** MedQA, **`+5.00%`** PubMedQA, **`+7.00%`** MedMCQA, **`26×` fewer unparsed** (`1/600` vs. `26/600`), and **`1.83×` faster inference** (`1,482.6s` vs. `2,707.1s`).

## 2026-12-30 — Phase 2 Run #4 COMPLETE: Local EvoPrompt-GA Baseline (CONCISE_COT_1024, Seed 51)
- Evolution (`pop=8, elite=2, gens=3, subset=32/hosp, bs=8`, `USE_FITNESS_FEEDBACK=False`, `USE_DE_CROSSOVER=False`, `USE_ELITIST_SURVIVOR_POOL=False`, `results/phase2_run4_evoprompt_ga_cot1024_s51/`):
  - Best search fitness: **`0.7604`**, `leaks = 0` (vs. `0.7917` for `HFPO v2 + DE` Run #2 → **`+3.13%`** gap!)
  - Winning prompt (31 words): `"Approach the question by first identifying the key clinical elements. Then, assess each option against these elements to determine which one is most consistent with standard medical knowledge and clinical observations."`
- **Held-out eval (`n=200`/dataset, `heldout_eval_n200.json`, total `2,752.7s`):**
  - `medqa` (`test`): **`59.00%`** (±6.82% CI), Macro F1 **`62.68%`**, unparsed **`25/200`**, `1,186.8s`.
  - `pubmedqa` (`train_tail_disjoint`): **`66.00%`** (±6.57% CI), Macro F1 **`57.84%`**, unparsed **`0/200`**, `759.6s`.
  - `medmcqa` (`validation`): **`58.00%`** (±6.84% CI), Macro F1 **`58.40%`**, unparsed **`4/200`**, `806.0s`.
  - **MACRO AVG:** **`61.00%` Acc, `59.64%` Macro F1**, unparsed **`29/600`**.
  - **Comparison vs. `HFPO v2 + DE` (Run #2):** Run #2 wins by **`+6.67%` Macro Avg Acc (`+4.08%` Macro F1)**, **`+9.50%`** MedQA, **`+10.00%`** PubMedQA, **`+0.50%`** MedMCQA, **`29×` fewer unparsed** (`1/600` vs. `29/600`), and **`1.86×` faster inference** (`1,482.6s` vs. `2,752.7s`).
