# HFPO Evidence & Arithmetic Audit

**Auditor:** `@data-auditor`  
**Date:** 2026-12-30  
**Scope:** Read-only verification of all empirical numbers, speedup claims, privacy claims, failure-mode claims, and arithmetic across `D:\hfpo\HFPO\`.  
**Status Legend:**
- **VERIFIED** — Matches raw output/source file exactly (within normal rounding) and arithmetic independently recomputed with Python.
- **PRELIMINARY** — Numerically accurate in the source file, but requires an explicit caveat (e.g., train split, single seed, small `n`, simulated trusted coordinator, external citation not checked here, or stale summary doc).
- **UNSUPPORTED** — Contradicts the underlying data/source file, contains a math error, or is missing backing evidence; **must fix or remove** before drafting the paper.

---

## Executive Summary

| Category | Count | Highlights |
|---|---|---|
| **VERIFIED** | 29 | All `ab_and_heldout_eval.json`, `heldout_eval_n200.json`, and `cot_vs_nocot_qwen4b.json` accuracies, Macro F1s, SEs, 95% CIs, and speedup (`26.88×`); Gen 20 `None→0.0` root cause; Seed 51 `25/26` negative mutation strategies; Qwen3-4B v1 `8/8` negative mutation strategies; privacy leak fixes (`leaks = 0` in `population_checkpoint_005.json`). |
| **PRELIMINARY** | 12 | Qwen3-8B Seed 51 results (train split, 1 seed, `n=100`/hospital); `baseline_results.csv` (train split); `SecureAggregationCoordinator` uses in-process `random.Random` (trusted-coordinator simulation, not cryptographic MPC); DP budget tracking reports cumulative `ε` without hard-stopping; `MedPRMBench` external reference (`~74.2%`). |
| **UNSUPPORTED** | 6 | (1) `HFPO_results_tracker.md` Exp 2 Random Search table (`0.71/0.78/0.64`, agg `0.6812`, `n=100` candidates) contradicts `random_search_results.csv` (17 rows, maxes `0.70/0.78/0.65`, best single prompt `0.6733`, mean of maxes `0.7100`); (2) `random_search_results_subset100_cand100.csv` row 5 evaluated on `n=9` not `n=100`; (3) `HFPO_results_tracker.md` lines 91 & 226 claim `~2.2 hours per generation` average (actual mean of the 20 logged times is **`52.7 min` / `0.88 hours`**, sum `17.58 hours`); (4) `HFPO_results_tracker.md` line 74 Gen 8 row actually displays Gen 19's stats (`0.6952`, `0.6567`, `2275.2s`); (5) `research-log.md` line 56 states v1 operator avg Δ as `mutation -0.0405 (2.3×)` and `crossover -0.0198` (actual recomputed from `parent_child_diagnostics.jsonl`: **`mutation -0.0386` (2.17×)** and **`crossover -0.0202`**); (6) `research-state.yaml` is stale (`status: phase_1_code_fixes`, lists already-fixed privacy leaks as `known_blockers`). |

---

## 1. Zero-Shot Baselines & Answering Engine

| # | Exact Claim | Exact Verified Value | Source File & Key/Line | Status |
|---|---|---|---|---|
| 1 | Qwen3-8B `expert` baseline (n=300/dataset): MedQA 60.00%, PubMedQA 61.33%, MedMCQA 64.00%, Macro Avg **61.78%** | MedQA `0.600000`, PubMedQA `0.613333`, MedMCQA `0.640000`, Macro Avg **`0.617778` (61.78%)**, naive pooled SE (`n=900`) `±0.0162` (95% CI `±0.0317`) | `results/baseline_results.csv` L2, L4, L6; `HFPO_results_tracker.md` L16–19; `research-state.yaml` L60 | **PRELIMINARY** *(math verified; evaluated on `train` split per `research-state.yaml` L59–60 — do not report as test)* |
| 2 | Qwen3-8B `cot` baseline (n=300/dataset): MedQA 67.33%, PubMedQA 69.67%, MedMCQA 68.33%, Macro Avg **68.44%** | MedQA `0.673333`, PubMedQA `0.696667`, MedMCQA `0.683333`, Macro Avg **`0.684444` (68.44%)**, naive pooled SE (`n=900`) `±0.0155` (95% CI `±0.0304`) | `results/baseline_results.csv` L3, L5, L7; `HFPO_results_tracker.md` L16–19; `research-state.yaml` L58–60 | **PRELIMINARY** *(math verified; `train` split; fallback rate at n=300 not re-confirmed per tracker L23)* |
| 3 | CoT beats `expert` on all 3 datasets (+4.3 to +8.3 pts) | MedQA `+7.33 pp`, PubMedQA `+8.33 pp`, MedMCQA `+4.33 pp` | Derived from `results/baseline_results.csv` L2–7; `HFPO_results_tracker.md` L22 | **VERIFIED** *(same train-split caveat as #1–2)* |
| 4 | External comparison: Qwen3-8B zero-shot MedQA `~74.2%` (`MedPRMBench`) | Not present in local workspace data files | `HFPO_results_tracker.md` L24 | **PRELIMINARY** *(external citation must be verified separately by `@lit-verifier` before citing)* |
| 5 | Answering engine PubMedQA class imbalance: `0.7450` accuracy vs. `0.5839` Macro F1 | Accuracy `0.7450`, Precision `0.5830`, Recall `0.5898`, Macro F1 `0.5839`, gap = **`16.11 pp`**, `N=1000` | `results/answering_engine/report.txt` L9; `findings.md` L15 | **VERIFIED** |
| 6 | Answering engine full report: MedQA `0.6112` (F1 `0.6072`, N=1273), MedMCQA `0.5410` (F1 `0.5316`, N=4183), avg acc `0.6324`, total N=`6456` | Macro avg acc **`0.6324`**, macro avg F1 **`0.5742`**, sum N=`6456`, micro/weighted acc **`0.5864`** | `results/answering_engine/report.txt` L8–14 | **VERIFIED** *(note: `0.6324` is unweighted macro average across datasets, not micro average)* |

---

## 2. Random Search Baselines

| # | Exact Claim | Exact Verified Value | Source File & Key/Line | Status |
|---|---|---|---|---|
| 7 | Tracker Exp 2: Random Search `MedQA 0.71`, `PubMedQA 0.78`, `MedMCQA 0.64`, `Aggregate 0.6812`, `n=100` candidates | `random_search_results.csv` has **17 rows** (not 100). Maxes: `medqa=0.7000`, `pubmedqa=0.7800`, `medmcqa=0.6500` (mean of maxes = **`0.7100`**). Best single prompt: row 6 (`0.70/0.70/0.62`, fitness **`0.6733`**). | `HFPO_results_tracker.md` L33–38 vs. `results/random_search_results.csv` L1–18 | **UNSUPPORTED** *(must fix or remove — row count, MedQA, MedMCQA, and Aggregate all mismatch CSV)* |
| 8 | `random_search_results_subset100_cand100.csv` row 5 evaluated on 9 samples instead of 100 | Row 5: `medqa=0.8889` (`8/9`), `pubmedqa=0.7778` (`7/9`), `medmcqa=0.6667` (`6/9`), `fitness=0.7778`. Rows 1–4 are multiples of `0.01` (`n=100`). Only **5 rows** total. | `results/random_search_results_subset100_cand100.csv` L2–6; `research-log.md` L14 | **VERIFIED (as known data bug)** *(exclude row 5 from any paper table/comparison)* |

---

## 3. Legacy Qwen3-8B HFPO Run (Seed 51)

| # | Exact Claim | Exact Verified Value | Source File & Key/Line | Status |
|---|---|---|---|---|
| 9 | Best fitness improved from `0.6867` (Gen 0) to `0.7300` (Gen 5), plateaued through Gen 19 | Gen 0 `0.686667` → Gen 1 `0.716667` → Gen 3 `0.726667` → Gen 5 `0.73` → Gen 19 `0.73` | `results/hfpo_run/convergence_analysis.json` L5, L22, L56, L90, L328; `findings.md` L12 | **PRELIMINARY** *(math verified; train split, 1 seed, `n=100`/hospital)* |
| 10 | Seed 51 final elite per-hospital scores: MedQA `68.0%`, PubMedQA `87.0%`, MedMCQA `64.0%`, Aggregate `73.0%` | `c6f01b71` (gen 5, `crossover`): `{'medqa': 0.68, 'pubmedqa': 0.87, 'medmcqa': 0.64}`, mean = **`0.7300`** | `results/hfpo_run/checkpoints/population_checkpoint_020.json` (`candidates`); `HFPO_results_tracker.md` L51, L99–102, L234–237 | **PRELIMINARY** *(math verified; train split, 1 seed, `n=100`/hospital)* |
| 11 | Mean pairwise similarity rose `0.261` (Gen 0) → `0.577` (Gen 5) → `0.629` (Gen 20) | Gen 0 `0.2606`, Gen 5 `0.5766`, Gen 20 `0.6295` | `results/hfpo_run/convergence_analysis.json` L8, L93, L348; `findings.md` L13 | **VERIFIED** *(same single-seed train caveat)* |
| 12 | Gen 20 collapse (`0.6952 → 0.0728`) was a bug treating `fitness: None` as `0.0` | `population_checkpoint_020.json` has `2` evaluated elites (`c6f01b71`: mean `0.7300`; `45eda1f7`: `0.67/0.83/0.68`, mean `0.7267`) and `18` unevaluated Gen 20 offspring (`fitness: None`). `(0.7300 + 0.726667) / 20 = 0.072833`. Evaluated-only mean = **`0.7283`**. | `results/hfpo_run/checkpoints/population_checkpoint_020.json`; `results/hfpo_run/convergence_analysis.json` L327, L344; `findings.md` L25 | **VERIFIED** |
| 13 | Seed 51 mutation statistics: 25/26 strategies had negative avg Δ; only 1 (`d9d13a4e`, n=3) was positive (`+0.0167`) | 26 strategies total; **25 negative**, **1 positive** (`d9d13a4e`, `uses=3`, `avg_delta=+0.016667`, `best_delta=+0.043333`, `pos=2, neg=1`). Overall across `125` uses: `pos=20, neg=101, neu=4`, success rate **`16.0%`**, use-weighted avg Δ **`-0.0297`**. | `results/hfpo_run/mutation_statistics.json` L1–236; `findings.md` L14 | **VERIFIED** |
| 14 | Tracker line 74 Gen 8 row: `0.7300 / 0.6952 / 0.6567 / 2275.2s` | Those are **Gen 19**'s values! True Gen 8 values: `mean=0.6728`, `worst=0.5767`, `time=1785.7s` (correctly listed in Exp 12 L209 & commented L75). | `HFPO_results_tracker.md` L74 vs. L209 & `convergence_analysis.json` L139–143 | **UNSUPPORTED** *(copy-paste error in tracker summary table — must fix)* |
| 15 | Tracker wall-clock: `~2.2 hours per generation average (varies 30 min – 3.3 hrs)` | Sum of all 20 gen times in Exp 12 = `63,278.0 s` (**`17.58 hours`**). Actual mean = **`3,163.9 s` = `52.7 min` = `0.88 hours` / gen** (min `1,776.6 s` = `29.6 min`, max `12,073.2 s` = `3.35 hrs`). | `HFPO_results_tracker.md` L91, L226 vs. L201–220 | **UNSUPPORTED** *(math error: `0.88 hrs`, NOT `2.2 hrs` — must fix)* |

---

## 4. Batched Evaluation Speedup & Held-Out Qwen3-4B Verification (`n=100`)

| # | Exact Claim | Exact Verified Value | Source File & Key/Line | Status |
|---|---|---|---|---|
| 16 | A/B Speedup (`n=16` MedQA test, Qwen3-4B): old `60.5 s` (`75.00%`) vs. new `2.25 s` (`81.25%`), speedup **`26.88×`**, agreement **`93.75%`** (15/16) | `60.5 / 2.25 = 26.8889×` (reported `26.88×`); `old_acc=0.75`, `new_acc=0.8125`, `prediction_agreement=0.9375` | `results/ab_and_heldout_eval.json` L6–17; `research-log.md` L29–31 | **VERIFIED** *(caveat: measured on single `n=16` MedQA test batch; state `n=16` explicitly)* |
| 17 | Held-out `n=100`/dataset `expert`: MedQA 60.0% / PubMedQA 68.0% (F1 58.8%) / MedMCQA 50.0% → Macro **59.33%** (F1 **55.82%**) | MedQA `0.60` (F1 `0.5957`), PubMedQA `0.68` (F1 `0.5879`), MedMCQA `0.50` (F1 `0.4910`), Macro Acc **`0.5933`** (SE `±0.0280`, 95% CI `±0.0550`), Macro F1 **`0.5582`**, elapsed `37.06 s` | `results/ab_and_heldout_eval.json` L19–49; `research-log.md` L33 | **VERIFIED** |
| 18 | Held-out `n=100`/dataset `board_exam`: MedQA 59.0% / PubMedQA 72.0% (F1 58.5%) / MedMCQA 54.0% → Macro **61.67%** (F1 **56.98%**) | MedQA `0.59` (F1 `0.5911`), PubMedQA `0.72` (F1 `0.5853`), MedMCQA `0.54` (F1 `0.5330`), Macro Acc **`0.6167`** (SE `±0.0277`, 95% CI `±0.0543`), Macro F1 **`0.5698`**, elapsed `35.79 s` | `results/ab_and_heldout_eval.json` L50–80; `research-log.md` L34 | **VERIFIED** |
| 19 | Held-out `n=100`/dataset `hfpo_gen5_elite`: MedQA 58.0% / PubMedQA 68.0% (F1 60.3%) / MedMCQA 51.0% → Macro **59.00%** (F1 **56.32%**) | MedQA `0.58` (F1 `0.5790`), PubMedQA `0.68` (F1 `0.6030`), MedMCQA `0.51` (F1 `0.5077`), Macro Acc **`0.5900`** (SE `±0.0281`, 95% CI `±0.0551`), Macro F1 **`0.5632`**, elapsed `39.02 s` | `results/ab_and_heldout_eval.json` L81–111; `research-log.md` L35 | **VERIFIED** *(note: cross-model transfer from Qwen3-8B train-evolved prompt)* |
| 20 | Held-out `n=100`/dataset `hfpo_gen6_crossover`: MedQA 59.0% / PubMedQA 68.0% (F1 57.4%) / MedMCQA 50.0% → Macro **59.00%** (F1 **55.20%**) | MedQA `0.59` (F1 `0.5848`), PubMedQA `0.68` (F1 `0.5735`), MedMCQA `0.50` (F1 `0.4976`), Macro Acc **`0.5900`** (SE `±0.0281`, 95% CI `±0.0550`), Macro F1 **`0.5520`**, elapsed `37.45 s` | `results/ab_and_heldout_eval.json` L112–142; `research-log.md` L36 | **VERIFIED** |

---

## 5. Fresh Leak-Free Qwen3-4B HFPO Runs (`v1` batched & `v2`)

| # | Exact Claim | Exact Verified Value | Source File & Key/Line | Status |
|---|---|---|---|---|
| 21 | `v1` privacy verification: `population_checkpoint_005.json` has `leaks = 0` | `"predictions"` occurrences = **`0`**, `"dp_original_score"` occurrences = **`0`** | `results/hfpo_qwen4b_batched/checkpoints/population_checkpoint_005.json`; `research-log.md` L43 | **VERIFIED** |
| 22 | `v1` best fitness `0.6133` (`medqa=0.56, pubmedqa=0.69, medmcqa=0.59`), winner `a488615e` (`crossover`, Gen 1) | `id=a488615e`, `gen=1`, `origin=crossover`, `fitness={'medmcqa': 0.59, 'medqa': 0.56, 'pubmedqa': 0.69}`, mean = **`0.613333`**, exact text: `"Provide answers that are both concise and aligned with the standards of a medical licensing test."` | `results/hfpo_qwen4b_batched/checkpoints/population_checkpoint_005.json`; `research-log.md` L44, L46 | **VERIFIED** |
| 23 | `v1` mutation operators: **8/8 negative avg Δ** (`-0.016` to `-0.122`) | 8 strategies, **8/8 negative**, range **`-0.1222` (`48300d34`, n=3) to `-0.0156` (`68c086e6`, n=3)** | `results/hfpo_qwen4b_batched/mutation_statistics.json`; `research-log.md` L45 | **VERIFIED** |
| 24 | Held-out `n=200`/dataset `expert`: MedQA 58.50% / PubMedQA 65.50% (F1 54.68%) / MedMCQA 54.00% (F1 54.44%) → Macro **59.33%** (F1 **55.85%**) | Exact match; Macro Acc **`0.5933`** (SE `±0.0200`, 95% CI `±0.0391`), Macro F1 **`0.5585`**, elapsed `71.2 s` | `results/hfpo_qwen4b_batched/heldout_eval_n200.json` L2–32; `research-log.md` L48 | **VERIFIED** |
| 25 | Held-out `n=200`/dataset `hfpo_qwen4b_new`: MedQA 58.50% / PubMedQA 65.50% (F1 54.73%) / MedMCQA 54.50% (F1 55.07%) → Macro **59.50%** (F1 **55.93%**) | Exact match; Macro Acc **`0.5950`** (SE `±0.0200`, 95% CI `±0.0391`), Macro F1 **`0.5593`**, elapsed `65.5 s` | `results/hfpo_qwen4b_batched/heldout_eval_n200.json` L64–94; `research-log.md` L49 | **VERIFIED** |
| 26 | Held-out `n=200`/dataset `board_exam`: MedQA 59.50% / PubMedQA 69.00% (F1 55.18%) / MedMCQA 57.00% (F1 57.57%) → Macro **61.83%** (F1 **57.32%**) | Exact match; Macro Acc **`0.6183`** (SE `±0.0197`, 95% CI `±0.0387`), Macro F1 **`0.5732`**, elapsed `65.2 s` | `results/hfpo_qwen4b_batched/heldout_eval_n200.json` L33–63; `research-log.md` L50 | **VERIFIED** |
| 27 | `v1` wall time: `59m 44s` (~11.3 min/gen) | No timestamped summary file in `results/hfpo_qwen4b_batched/` audited here (only checkpoint/jsonl files); note `59.73 / 5 ≈ 11.9 min/gen` including overhead. | `research-log.md` L42 | **PRELIMINARY** *(log-only figure; cannot independently re-verify without run stdout log)* |
| 28 | `v2` best fitness across 3 gens: `0.5900 → 0.5900 → 0.5900` (max single-child gain `+0.0100`, 63 children) | Checkpoints `001`, `002`, `003` all have max evaluated fitness **`0.5900`**; `parent_child_diagnostics.jsonl` has **`63` records**, max `fitness_delta.average` = **`+0.0100`**. | `results/hfpo_qwen4b_v2/checkpoints/population_checkpoint_001..003.json`; `results/hfpo_qwen4b_v2/parent_child_diagnostics.jsonl`; `research-log.md` L54–55 | **VERIFIED** |
| 29 | `research-log.md` L56: Operator Δ improved `mutation: -0.0405 → -0.0178 (2.3× less destructive)`, `crossover: -0.0198 → -0.0156` | **Actual recomputed from JSONL:** `v1` (123 records): `mutation` (n=29) = **`-0.038621`**, `crossover` (n=94) = **`-0.020213`**. `v2` (63 records): `mutation` (n=9) = **`-0.017778`**, `crossover` (n=54) = **`-0.015556`**. Ratio = `-0.038621 / -0.017778` = **`2.17×`**, NOT `2.3×`! | `results/hfpo_qwen4b_batched/parent_child_diagnostics.jsonl`; `results/hfpo_qwen4b_v2/parent_child_diagnostics.jsonl`; `research-log.md` L56 | **UNSUPPORTED** *(minor arithmetic mismatch — update paper to **`-0.0386 → -0.0178` (`2.17×`)** and **`-0.0202 → -0.0156`**)* |

---

## 6. CoT-256 vs. Non-CoT Failure Mode (`n=100`/dataset, Qwen3-4B)

| # | Exact Claim | Exact Verified Value | Source File & Key/Line | Status |
|---|---|---|---|---|
| 30 | `board_exam_no_cot` (8 tok): MedQA 56.0% / PubMedQA 66.0% (F1 57.1%) / MedMCQA 52.0% → Macro **58.00%** (F1 **54.71%**, `39.4 s`) | MedQA `0.56` (F1 `0.5564`), PubMedQA `0.66` (F1 `0.5711`), MedMCQA `0.52` (F1 `0.5137`), Macro Acc **`0.5800`**, Macro F1 **`0.5471`**, `unparsed=0`, `elapsed_s=39.4` | `results/cot_vs_nocot_qwen4b.json` L2–35; `research-log.md` L59 | **VERIFIED** |
| 31 | `cot_256` (256 tok): MedQA **27.0% (F1 14.96%)** / PubMedQA 57.0% (F1 45.0%) / MedMCQA 43.0% → Macro **42.33%** (F1 **31.30%**, `283.8 s`) | MedQA `0.27` (F1 `0.1496`, unparsed `2`), PubMedQA `0.57` (F1 `0.4502`, unparsed `4`), MedMCQA `0.43` (F1 `0.3391`, unparsed `3`), Macro Acc **`0.4233`**, Macro F1 **`0.3130`**, total unparsed `9`, `elapsed_s=283.8` | `results/cot_vs_nocot_qwen4b.json` L36–69; `research-log.md` L60 | **VERIFIED** |
| 32 | Root cause: truncation before `Answer: X`, regex `r"\b([ABCD])\b"` captures prose `"A"`, masking truncation as fake answers; `enable_thinking=False` hardcoded | Consistent with low `unparsed` (`2/4/3`) despite catastrophic MedQA F1 (`0.1496`). | `results/cot_vs_nocot_qwen4b.json` L42–44; `research-log.md` L61 | **PRELIMINARY** *(metric verified; scorer regex/flag line numbers outside this audit's assigned file list)* |

---

## 7. Privacy & Security Layer Claims

| # | Exact Claim | Exact Verified Code Behavior | Source File & Line | Status |
|---|---|---|---|---|
| 33 | Raw per-question predictions never leave `HospitalClient` by default | `expose_predictions: bool = False` (L102); `"predictions"` only attached if `self._expose_predictions` is `True` (L240–241). `self._privacy_mechanism.apply((record,))` invoked before returning (L253). | `src/federated/hospital_client.py` L102, L136, L240–241, L253 | **VERIFIED** *(previous leak fixed)* |
| 34 | `DifferentialPrivacyMechanism` implements Laplace(0, Δ/ε) local DP with Δ = 1/n and does NOT leak `dp_original_score` by default | `include_original_for_debug: bool = False` (L46, L163–164). Sensitivity `1.0 / num_samples` (L107–111). `scale = sensitivity / self.epsilon` (L143). Uses `secrets.SystemRandom()` by default (L71), `random.Random(random_seed)` only if seeded (L72–73). Post-processes with `[0, 1]` clipping if `clip_scores=True` (L148–149). | `src/federated/privacy/differential_privacy.py` L46, L71–73, L107–111, L143, L148–149, L163–164 | **VERIFIED** *(note edge case: if `random() == 0.0`, `math.log(0.0)` raises `ValueError` in L116)* |
| 35 | DP cumulative privacy budget accounting via basic sequential composition | `_queries_by_hospital` counts per-hospital queries (L70, L151–153); `cumulative_epsilon = count * epsilon` (L80–91, L154). `get_privacy_summary()` reports `basic_sequential` (L93–100). | `src/federated/privacy/differential_privacy.py` L70, L80–100, L151–154 | **PRELIMINARY** *(accounting is **verified**, but reporting-only — no hard budget cap enforced when `ε_cum` exceeds a threshold)* |
| 36 | `SecureAggregationMechanism` cancels pairwise masks exactly to recover true aggregate mean without exposing individual hospital scores | `apply()` computes `true_masked_value = record.score + net_mask` (L136), strips `"predictions"` & `"dp_original_score"` (L145–149). `unmask()` sums `secure_agg_masked_value` per `prompt_id` and divides by `n_hospitals` (L234–236), replacing every record's `.score` with `mean_score` (L244–252), and discards round masks (L257–258). | `src/federated/privacy/secure_aggregation.py` L133–160, L220–260 | **VERIFIED (exact cancellation)** *(must include caveat below on coordinator trust model)* |
| 37 | Secure Aggregation provides cryptographic MPC security | `SecureAggregationCoordinator` is an **in-process, lock-guarded trusted coordinator** storing all pairwise masks in memory (`_pair_masks`) and generating floats with `random.Random.uniform(-1.0, 1.0)` (L87, L142) — **NOT** `secrets`, **NOT** modular ring arithmetic, and **NOT** Bonawitz et al. cryptographic MPC over untrusted networks. | `src/federated/privacy/secure_aggregation_coordinator.py` L32–48, L84–87, L142 | **PRELIMINARY** *(must describe in paper as **simulated pairwise-masking secure aggregation with an in-process coordinator**, never as cryptographic MPC)* |
| 38 | `research-state.yaml` status & blockers | Still lists `status: phase_1_code_fixes` and lists `predictions` leak, `dp_original_score` leak, and missing DP composition as active `known_blockers` even though all three are fixed in source. | `research-state.yaml` L2, L41–44 | **UNSUPPORTED (stale metadata)** *(do not copy blocker text into paper)* |

---

## 8. Recomputed Arithmetic Summary (Python Verification)

All values below were independently recomputed using Python (`verify_audit.py` and `verify_audit2.py`).

### Held-Out Macro Averages, SEs, and 95% CIs
*(Using independent-dataset macro SE: $\text{SE}_{\text{macro}} = \frac{1}{3}\sqrt{\sum_{i=1}^{3} \frac{p_i(1-p_i)}{n_i}}$, $95\%\text{ CI} = \pm 1.96 \cdot \text{SE}_{\text{macro}}$.)*

| Eval Set | Prompt | MedQA | PubMedQA (F1) | MedMCQA (F1) | Macro Acc | ±95% CI | Macro F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| `n=100` (`ab_and_heldout_eval.json`) | `expert` | 0.600 | 0.680 (0.5879) | 0.500 (0.4910) | **0.5933** | ±0.0550 | 0.5582 |
| `n=100` (`ab_and_heldout_eval.json`) | `board_exam` | 0.590 | 0.720 (0.5853) | 0.540 (0.5330) | **0.6167** | ±0.0543 | 0.5698 |
| `n=100` (`ab_and_heldout_eval.json`) | `hfpo_gen5_elite` | 0.580 | 0.680 (0.6030) | 0.510 (0.5077) | **0.5900** | ±0.0551 | 0.5632 |
| `n=100` (`ab_and_heldout_eval.json`) | `hfpo_gen6_crossover` | 0.590 | 0.680 (0.5735) | 0.500 (0.4976) | **0.5900** | ±0.0550 | 0.5520 |
| `n=200` (`heldout_eval_n200.json`) | `expert` | 0.585 | 0.655 (0.5468) | 0.540 (0.5444) | **0.5933** | ±0.0391 | 0.5585 |
| `n=200` (`heldout_eval_n200.json`) | `hfpo_qwen4b_new` | 0.585 | 0.655 (0.5473) | 0.545 (0.5507) | **0.5950** | ±0.0391 | 0.5593 |
| `n=200` (`heldout_eval_n200.json`) | `board_exam` | 0.595 | 0.690 (0.5518) | 0.570 (0.5757) | **0.6183** | ±0.0387 | 0.5732 |

*All per-dataset `se` and `ci95` values in `ab_and_heldout_eval.json`, `heldout_eval_n200.json`, and `cot_vs_nocot_qwen4b.json` passed automated recomputation with tolerance `≤ 0.0002` (zero mismatches).*

### Parent-Child Operator Deltas (`parent_child_diagnostics.jsonl`)

| Run | Operator | `n` | Mean Δ | Min Δ | Max Δ | Pos / Neg / Neu |
|---|---|---:|---:|---:|---:|---:|
| `v1` (`hfpo_qwen4b_batched`) | `crossover` | 94 | **-0.020213** | -0.2300 | +0.0333 | 23 / 70 / 1 |
| `v1` (`hfpo_qwen4b_batched`) | `mutation` | 29 | **-0.038621** | -0.1900 | +0.0167 | 4 / 25 / 0 |
| `v2` (`hfpo_qwen4b_v2`) | `crossover` | 54 | **-0.015556** | -0.0667 | +0.0100 | 7 / 45 / 2 |
| `v2` (`hfpo_qwen4b_v2`) | `mutation` | 9 | **-0.017778** | -0.0567 | +0.0100 | 2 / 7 / 0 |

### Seed 51 Wall-Clock Check (`HFPO_results_tracker.md` Exp 12)
- Sum of 20 generations: **`63,278.0 s` (`17.58 hours`)**
- Mean per generation: **`3,163.9 s` (`52.7 min` / `0.88 hours`)**
- Min: `1,776.6 s` (`29.6 min`, Gen 14) | Max: `12,073.2 s` (`3.35 hrs`, Gen 2)

---

## 9. Required Fixes Before Paper Drafting

1. **Remove/correct** Exp 2 Random Search table values (`0.71/0.78/0.64`, agg `0.6812`, `n=100`); use only verified `random_search_results.csv` (`17` rows, best single prompt `0.6733`) or re-run a true `n=100` compute-matched random search. Never include `random_search_results_subset100_cand100.csv` row 5 (`n=9`).
2. **Fix** Seed 51 wall-clock average from `~2.2 hours/gen` to **`52.7 min` (`0.88 hours/gen`, total `17.58 hrs`)**.
3. **Fix** `HFPO_results_tracker.md` line 74 Gen 8 row (`mean=0.6728, worst=0.5767, 1785.7s`).
4. **Fix** `v1` vs `v2` operator deltas from `-0.0405 (2.3×)` / `-0.0198` to **`-0.0386 (2.17×)` / `-0.0202`**.
5. **Caveat** `SecureAggregationCoordinator` explicitly as simulated in-process pairwise masking with `random.Random`, not cryptographic MPC.
6. **Caveat** all Qwen3-8B `baseline_results.csv` and Seed 51 runs as **`train` split, single seed**.
7. **Always report** `Macro F1` alongside `Accuracy` on PubMedQA (16.11 pp gap in answering engine report).
