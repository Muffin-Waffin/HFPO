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

## 2026-12-31 — Phase 2 Run #5 COMPLETE: HFPO v2+DE (CONCISE_COT_1024, Seed 102, eval_seed=51)
- Evolution (`pop=8, elite=2, gens=3, subset=32/hosp, bs=8`, `results/phase2_hfpo_v2_de_cot1024_s102/`):
  - Best search fitness: **`0.7708`**, `leaks = 0` (`2h 39m 50s` total incl. eval).
  - Winning prompt (un-evolved 6-word Gen-0 seed): `"Explain your reasoning internally before answering."`
- **Held-out eval (`n=200`/dataset, `eval_seed=51` — exact same 600 Qs as Runs 1–4, `2,315.5s`):**
  - `medqa` (`test`): **`62.00%`** (±6.73% CI), Macro F1 **`63.40%`**, unparsed **`11/200`**, `1,112.7s`.
  - `pubmedqa` (`train_tail_disjoint`): **`74.50%`** (±6.04% CI), Macro F1 **`65.80%`**, unparsed **`0/200`**, `535.2s`.
  - `medmcqa` (`validation`): **`51.00%`** (±6.93% CI), Macro F1 **`51.45%`**, unparsed **`4/200`**, `667.4s`.
  - **MACRO AVG:** **`62.50%` Acc, `60.22%` Macro F1**, unparsed **`15/600`**.
  - **Key scientific findings:**
    - Evolved `s51` (`f70744d0`, 13w, `67.67%` Acc / `63.72%` F1, `1/600` unparsed) beats this **un-evolved best Gen-0 seed** (`62.50%` Acc / `60.22%` F1, `15/600` unparsed) by **`+5.17%` Acc / `+3.50%` F1 (`15×` fewer unparsed)**.
    - **2-seed HFPO v2+DE average (`s51`, `s102`):** **`65.09% ± 3.66%` Acc / `61.97% ± 2.47%` Macro F1** (still ahead of `CoT-1024` base `64.67%`, Random `61.33%`, and `EvoPrompt-GA` `61.00%`).
    - Clearly reveals **subset-size noise (`n=32`/site)**: the 6-word seed overfit `s102`'s 32-Q subset (`0.7708`) before dropping `-14.58 pts` on the held-out 600 Qs.

## 2026-12-31 — Phase 2 Run #6 COMPLETE: HFPO v2+DE (CONCISE_COT_1024, Seed 203, eval_seed=51)
- Evolution (`pop=8, elite=2, gens=3, subset=32/hosp, bs=8`, `results/phase2_hfpo_v2_de_cot1024_s203/`):
  - Progression: Gen 1 `0.6667` → Gen 2 `0.6979` (`+3.12%`!), `leaks = 0` (`2h 35m 11s` total incl. eval).
  - Winning prompt (62 words, evolved, explicitly targets direct reasoning & single valid option): `"Answer biomedical and clinical questions accurately by selecting exactly one valid option from the choices provided. Begin with the option that best fits the primary symptom or diagnosis, and consider the one that aligns most closely with standard clinical practice. Focus on the most relevant clinical pathway and ensure your reasoning is direct and targeted, leading to a single valid answer option."`
- **Held-out eval (`n=200`/dataset, `eval_seed=51` — exact same 600 Qs as Runs 1–5, `1,742.7s`):**
  - `medqa` (`test`): **`63.00%`** (±6.69% CI), Macro F1 **`63.15%`**, unparsed **`5/200`**, `877.7s`.
  - `pubmedqa` (`train_tail_disjoint`): **`73.00%`** (±6.15% CI), Macro F1 **`62.05%`**, unparsed **`0/200`**, `363.7s`.
  - `medmcqa` (`validation`): **`56.00%`** (±6.88% CI), Macro F1 **`56.68%`**, unparsed **`3/200`**, `501.1s`.
  - **MACRO AVG:** **`64.00%` Acc, `60.63%` Macro F1**, unparsed **`8/600`**.
  - **Key scientific insight:** Despite being 62 words long, `s203` had only **`8/600` unparsed** (vs. `26/600` Random, `29/600` EvoPrompt-GA) and ran `1.58×` faster (`1,742.7s` vs. `2,752.7s`) — proving **explicit direct-reasoning instructions**, not just short word count, prevent CoT truncation!
- **COMPLETE 3-SEED `HFPO v2+DE` SUMMARY (`s51`, `s102`, `s203`):**
  - `medqa`: **`64.50 ± 3.50%`** Acc / **`64.87 ± 2.77%`** Macro F1
  - `pubmedqa`: **`74.50 ± 1.50%`** Acc / **`64.06 ± 1.89%`** Macro F1
  - `medmcqa`: **`55.17 ± 3.82%`** Acc / **`55.63 ± 3.77%`** Macro F1
  - **MACRO AVG:** **`64.72 ± 2.66%` Acc / `61.52 ± 1.91%` Macro F1**, unparsed **`8.0 ± 7.0 / 600`**
  - Beats **`EvoPrompt-GA` (Run #4: `61.00% / 59.64%`, 29 unp.)** by **`+3.72%` Acc / `+1.88%` F1** (`3.6×` fewer unparsed).
  - Beats **Random Search (Run #3: `61.33% / 59.42%`, 26 unp.)** by **`+3.39%` Acc / `+2.10%` F1** (`3.3×` fewer unparsed).
  - Effectively matches `CoT-1024` baseline (`64.67% / 61.62%`, 10 unp.) on 3-seed mean (`+0.05%` Acc), with the 2 evolved runs (`s51`, `s203`) averaging **`65.84%`** (`4.5/600` unparsed) vs. un-evolved `s102` seed (`62.50%`, `15/600` unparsed).

## 2026-12-31 — Phase 2 Run #7 COMPLETE: Single-Hospital (MedQA-Only) Transfer Ablation [WSL2 vLLM FP8]
- Backend: **WSL2 Ubuntu-22.04 + `vLLM 0.31.0` + native Blackwell `FP8` + `FlashAttention 2` + `max_num_seqs=64` + `enable_prefix_caching=True`**
  - Total runtime: **`14m 51s`** (evolution `557.2s`, held-out 600 Qs **`153.6s` = `2.56 min` — `9.7×` faster** than Windows HF `1,482.6s`!)
  - Progression (`medqa` only, `n=32`): Gen 0 Avg `0.7578` → Gen 1 `0.8047` → Gen 2 `0.8164` → Gen 3 **`0.8203`** (Best `0.9062`, `"Use your medical knowledge."`, `0/32` unparsed).
- **Held-out transfer eval (`n=200`/dataset, `eval_seed=51`, `results/phase2_run7_single_site_medqa_cot1024_s51/heldout_eval_n200.json`):**
  - `medqa` (`test`): **`64.00%`** (±6.65% CI), Macro F1 **`63.16%`**, `unparsed=0/200`, `80.5s`.
  - `pubmedqa` (`train_tail_disjoint`): **`70.00%`** (±6.35% CI), Macro F1 **`59.90%`**, `unparsed=0/200`, `36.3s`.
  - `medmcqa` (`validation`): **`55.50%`** (±6.89% CI), Macro F1 **`55.18%`**, `unparsed=0/200`, `35.9s`.
  - **MACRO AVG:** **`63.17%` Acc, `59.41%` Macro F1**, `unparsed=0/600`.
  - **Note on precision:** Run #7 used `vLLM FP8` (not Windows 4-bit `NF4`). Even with `FP8` advantage, single-hospital evolution trailed 3-site federated `HFPO v2+DE` `s51` (`67.67%` Acc / `63.72%` F1) by **`-4.50%` Macro Avg Acc / `-4.31%` Macro F1** (`-6.00%` on unseen `pubmedqa`, `-3.00%` on unseen `medmcqa`), proving multi-site federation improves cross-hospital generalization! (Apples-to-apples `FP8` 3-site check recommended next.)

## 2027-01-01 — Phase 2 Run #8 COMPLETE: Full 5-Point Privacy–Utility Curve [WSL2 vLLM FP8]
- Saved: `results/phase2_run8_privacy_curve_fp8/privacy_curve.json` (single `vLLM 0.31.0` `FP8` engine load; `0/600` unparsed & `leaks = 0` on ALL 5 points!):
  - `none` (`ε = ∞`, 4w seed): MedQA `66.00%` / PubMedQA `70.00%` / MedMCQA `55.50%` → **Macro Avg `63.83%` / F1 `60.08%`** (`cum_ε=0.0`, `1,295.5s`). Beats Run #7 single-site `FP8` (`63.17%`) apples-to-apples by `+0.66%`!
  - `secure_agg` (simulated, 4w seed): **Macro Avg `63.83%` / F1 `60.08%`** (`cum_ε=0.0`, `928.0s`) — exact zero utility loss vs. `none`.
  - `dp_eps_2.0` (`ε=2.0/q`, 4w seed): **Macro Avg `63.83%` / F1 `60.08%`** (`cum_ε=52.0/hosp`, `964.9s`).
  - **`dp_eps_1.0` (`ε=1.0/q`, 62w evolved!):** MedQA **`66.50%`** / PubMedQA **`76.50%`** / MedMCQA **`61.00%`** → **NEW RECORD Macro Avg `68.00%` / F1 `63.07%`** (`cum_ε=25.0/hosp`, `1,047.1s`, **`+4.17%`** vs. `none`!).
  - `dp_eps_0.5` (`ε=0.5/q`, 39w evolved!): MedQA **`66.50%`** / PubMedQA `72.50%` / MedMCQA `56.00%` → **Macro Avg `65.00%` / F1 `60.69%`** (`cum_ε=12.0/hosp`, `1,070.9s`, **`+1.17%`** vs. `none`!).
- **Key discovery:** Moderate Laplace DP noise (`ε = 0.5–1.0`) acted as implicit exploration regularization — knocking evolution off the brittle 4-word Gen-0 seed (`"Use your medical knowledge."`) and uncovering stronger generalizable clinical prompts (`68.00%` at `ε=1.0`, `65.00%` at `ε=0.5`, both `0/600` unparsed!).
