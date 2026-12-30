# HFPO — Detailed Professor Presentation Script
*Aligned 1-to-1 with all 4 Research Objectives (approx. 10–12 minutes spoken, demo/slide-by-slide cues included)*

---

## Opening & Context (45 sec)
> Good morning/afternoon Professor. Thank you for making time to review my progress on **HFPO — Heterogeneous Federated Prompt Optimization**.
>
> The core motivation behind this project is straightforward: hospitals want to use language models for clinical decision support, but sending raw patient vignettes to proprietary cloud APIs creates privacy, compliance, and cost barriers. At the same time, standard evolutionary prompt optimization methods assume a single centralized dataset and large cloud LLMs.
>
> So in this presentation, I will:
> 1. Walk through **how HFPO works end to end**, component by component.
> 2. Address each of our **four research objectives** in detail — showing what we designed, what bugs and limitations we uncovered, and how we validated each piece.
> 3. Present our **verified experimental results and findings** from our completed held-out evaluations on a single local consumer GPU (**RTX 5060 Ti, 16 GB VRAM**).
> 4. Be transparent about our **honest limitations, threat model, and remaining experiments** queued for conference submission.

---

## System Walkthrough: How HFPO Works End-to-End (2 min)
*(Slide / PDF cue: Show **Figure 1 — `fig_architecture.png`** and **Algorithm 1** in `HFPO_Paper_Draft.pdf`)*

> Let me walk through the pipeline from left to right.
>
> **On the left, we have three isolated hospital sites** representing genuinely heterogeneous clinical QA formats — non-IID in both topic and label space:
> - **Site 1 — MedQA** (USMLE-style 4-option clinical vignettes requiring diagnostic and management reasoning)
> - **Site 2 — PubMedQA** (biomedical research literature QA with **yes / no / maybe** labels and notable class imbalance)
> - **Site 3 — MedMCQA** (Indian medical entrance exam 4-option multiple-choice questions across clinical subjects)
>
> Each site holds its own private dataset and runs a **4-bit NF4 quantized `Qwen/Qwen3-4B`** model completely locally — **zero external API calls**, **zero raw text leaving the site**.
>
> **In the middle is the Privacy Boundary.** Before any evaluation result leaves a hospital client:
> - `HospitalClient` enforces `expose_predictions = False` by default, so **individual per-question predictions never leave the hospital**.
> - Optionally, **Laplace Differential Privacy noise** is added locally to the scalar accuracy score (`DifferentialPrivacyMechanism`), stripping the original un-noised score before transmission.
> - Optionally, **Simulated Secure Aggregation** (`SecureAggregationCoordinator`) applies zero-sum random masks across hospitals so the coordinator recovers only the aggregate cross-site mean score.
> - Every checkpoint and integration test confirms **`leaks = 0`**.
>
> **On the right is the Central Federated Server**, which runs the evolutionary loop across `G = 3` generations with population size `N = 8` and `E = 2` elites:
> 1. It aggregates each prompt's per-site scalar scores into a **`FitnessVector`**, which explicitly identifies the prompt's average fitness, strongest hospital, and weakest hospital.
> 2. Those diagnostics are injected directly into **Differential Evolution (DE) crossover** and **mutation** prompts, instructing the local generator LLM to keep what works on the strongest site while improving reasoning on the weakest site.
> 3. Every generated candidate passes through four **guards**: text cleaning, deduplication against existing prompts, a **meta-leak guard** (blocking words like `"parent a"`, `"parent b"`, `"weaker objective"`, `"medqa"`, `"pubmedqa"`, `"medmcqa"`, `"differential evolution"`, `"fitnessvector"`), and length validation.
> 4. Parents and offspring compete in a unified deduplicated **elitist `(N + N) → N` survival pool**, guaranteeing that the population never loses its best unique prompts.
> 5. Every evaluation is **cached** — so when an elite prompt survives to the next generation, it costs **zero extra compute and zero extra differential privacy budget (`0 ε`)**.
> 6. Finally, the single best prompt is evaluated once on **strictly held-out sets** (`n = 200` per dataset, `600` questions total) using our strict chain-of-thought protocol, **`CONCISE_COT_1024`**.

---

## Research Objective 1: Literature Review & Gap Analysis (1.5 min)
**RO1:** *"To study and analyze existing prompt engineering and federated learning techniques applied to large language models in the clinical domain."*

> To ground this work rigorously, we audited both our **base paper, EvoPrompt (ICLR 2024, Guo et al.)** together with its official repository, and **14 verified peer-reviewed references** spanning discrete prompt optimization, federated prompt learning, clinical benchmarks, differential privacy, and our local backbone.
>
> **First, in discrete and evolutionary prompt optimization:**
> - **APE (ICLR 2023)** showed LLMs can propose and score natural-language instructions.
> - **ProTeGi (EMNLP 2023)** introduced textual gradients and beam search.
> - **EvoPrompt (ICLR 2024)** connected LLMs to Genetic Algorithms (GA) and Differential Evolution (DE).
> - **GRACE (NeurIPS 2025)** introduced gated refinement and adaptive compression across general benchmarks including MedQA.
> - **AutoMedPrompt (2025)** applied textual gradients specifically to medical prompt optimization.
>
> **Second, in federated and privacy-preserving prompt learning:**
> - **FedDTPT (2024)** and **FDPT (ICCV 2025)** explored federated discrete prompt tuning for black-box LLMs and vision-language models.
> - **DP-FPL (ICLR 2025)** addressed personalized differentially private federated prompt learning for multimodal LLMs.
> - **POPri (ICML 2025)** studied private federated learning via preference-optimized synthetic data.
>
> **Third, what did our audit of EvoPrompt actually uncover?**
> Rather than blindly trusting the base paper, we audited its tables, prompts, and code and found concrete inconsistencies that motivated our stricter evaluation protocol:
> - **Table 1 vs. Table 14 mismatches** and minor **Table 1 average arithmetic errors** (`NI` 68.21 vs. 68.35; `APE` 73.80 vs. 73.65).
> - **Dataset count inconsistencies** ("31 datasets" vs. varying BBH task counts) and **BBH dev/test leakage** noted on page 8.
> - **Figure 3 negative scores** contradicting the claim that *"all 22 tasks improved"*, plus **truncated or gibberish best prompts** in appendix tables.
> - **Duplicate bibliography entries** (`Mishra et al. 2022b/c`) and **Alpaca decoding contradictions** (greedy vs. default temperature).
>
> **The research gap we fill:** Prior discrete optimizers assume centralized labeled data and cloud APIs, while prior federated prompt tuning methods focus on continuous/soft prompts, multimodal encoders, or synthetic data. **None combine fully local 4-bit discrete prompt evolution with per-site `FitnessVector` feedback across heterogeneous clinical QA formats under strict held-out evaluation.**
>
> Every single one of our 14 references has been verified against real publication URLs in `verified_references.bib` — zero fabricated or guessed citations.

---

## Research Objective 2: Building the Privacy-Preserving Federated System (1.5 min)
**RO2:** *"To develop a federated prompt engineering system that enables collaborative learning across healthcare institutions while preserving patient privacy."*

> When we audited our initial HFPO prototype, we found several real bugs that would have invalidated a conference submission — and we fixed every single one before running our Phase 2 experiments:
>
> 1. **Closed privacy leaks:**
>    - Previously, `HospitalClient` could expose raw per-question `predictions` in metadata, and `DifferentialPrivacyMechanism` returned `dp_original_score` alongside the noisy score.
>    - We patched both: `expose_predictions = False` is enforced by default, `dp_original_score` is stripped unless explicit debug mode is enabled, and `SecureAggregationCoordinator` strips any residual leak keys in `apply()`.
> 2. **Fixed configuration drift & split integrity:**
>    - Unified hardcoded splits, seeds (`RANDOM_SEED = 51`), `ELITE_COUNT = 2`, and `TASK_DESCRIPTION` in `configs/config.py` so `run_evolution.py` and `run_centralized_ablation.py` use identical settings.
>    - Because HuggingFace's PubMedQA release only ships a 1,000-row `train` split, we explicitly carved out the last 200 rows (`train_tail_disjoint = full[-200:]`) so held-out evaluation is strictly disjoint from evolution.
> 3. **Wired up the dead feedback loop (`HFPO v2 + DE`):**
>    - In v1, the `FitnessVector` summary was never actually injected into mutation or crossover templates — meaning evolution was flying blind!
>    - In v2+DE, both mutation and crossover receive per-site scores plus the strongest and weakest objective, DE crossover explicitly identifies differences between Parent A and Parent B and mutates only those differences toward the weaker site, and our meta-leak guard prevents copying optimizer labels or dataset names into the final prompt.
> 4. **Solved the "Gen 20 crash" artifact:**
>    - Earlier analysis showed fitness collapsing from `0.6952 → 0.0728` in Gen 20. Inspecting `population_checkpoint_020.json` proved it wasn't a model crash — 18 post-loop offspring simply had `fitness: None`, which the old script averaged as `0.0`.
> 5. **Automated verification:**
>    - All 96 Python files pass syntax checks.
>    - **`tests/test_parser.py`: 23/23 passing.**
>    - End-to-end federated integration tests across `none`, `dp`, `secure_agg`, and `dp + secure_agg` confirm **`leaks = 0`** and exact cache-hit behavior.

---

## Research Objective 3: Improving Clinical Decision-Support Accuracy (3 min)
**RO3:** *"To improve the accuracy of healthcare decision support systems by optimizing prompts for institution-specific clinical data without centralizing sensitive information."*

*(Slide / PDF cue: Show **Table 1 (`fig_main_results.png`)**, **Table 3 (`fig_dynamics_and_cot.png`)**, and **Figures 4–5**)*

> This is where the scientific story gets really interesting. We didn't just run one experiment and celebrate — we diagnosed **why** early runs stalled before finding the exact regime where evolutionary prompt optimization works on a 4-bit 4B model.
>
> **Step 1 — Diagnosing the non-CoT ceiling (`8` max tokens):**
> - Our first leak-free `Qwen3-4B` run (`HFPO v1`, 5 generations, 59m 44s, `leaks = 0`) scored **`59.50%` Macro Avg Acc / `55.93%` Macro F1** — barely above manual `expert` (`59.33%`) and *below* manual `board_exam` (`61.83%`).
> - Checking operator statistics revealed that **8 out of 8 mutation operators had negative average delta** on `Qwen3-4B` (mirroring the earlier `Qwen3-8B` finding where 25/26 were negative).
> - Even when we upgraded to `HFPO v2`, a 3-gen diagnostic (63 children) proved mutation quality improved **2.17×** (`-0.0386 → -0.0178`), yet best fitness stayed flat at `0.5900` — proving **direct 1-token answering hits a hard wording-insensitive ceiling**.
>
> **Step 2 — Catching the CoT-256 parser illusion:**
> - When we first tested CoT at 256 tokens, MedQA accuracy *collapsed* to **`27.0%` (F1 `14.96%`)**.
> - Root cause: 256 tokens truncated the reasoning before `Answer: X`, and the fallback regex `\b([ABCD])\b` matched the English article `"A"` inside prose like *"A patient presents with..."* — turning truncation into fake wrong predictions!
> - We fixed `scorer.py` so CoT mode rejects prose fallbacks and only accepts an explicit `Answer: X` label or a standalone final-line valid option.
>
> **Step 3 — The verified CoT pilot breakthrough (MedQA `test`, `n = 48`):**
> - `NO_COT` (8 tok): `62.50%` Acc / `62.62%` F1 (`0/48` unparsed, `8.1s`)
> - `CONCISE_COT_512` (`enable_thinking=False`): `41.67%` Acc (`25/48` unparsed — still truncating)
> - `COT_1024` (`enable_thinking=True`): `39.58%` Acc (`28/48` unparsed — internal `<think>` blocks blew past 1,024 tokens)
> - **`CONCISE_COT_1024` (`enable_thinking=False`, `1024` tok): `72.92%` Acc / `77.05%` F1 (`3/48` unparsed)** — a **`+10.42 pt` accuracy and `+14.43 pt` Macro F1 jump** over `NO_COT`!
>
> **Step 4 — Held-out Table 1 results (`n = 200` per dataset, `600` questions total, Seed 51):**
> - **Non-CoT `expert` (manual):** MedQA `58.50%` | PubMedQA `65.50%` (F1 `54.68%`) | MedMCQA `54.00%` → **Macro Avg `59.33%` / F1 `55.85%`**
> - **Non-CoT `board_exam` (manual):** MedQA `59.50%` | PubMedQA `69.00%` (F1 `55.18%`) | MedMCQA `57.00%` → **Macro Avg `61.83%` / F1 `57.32%`**
> - **Non-CoT `HFPO v1` (5 gen):** MedQA `58.50%` | PubMedQA `65.50%` (F1 `54.73%`) | MedMCQA `54.50%` → **Macro Avg `59.50%` / F1 `55.93%`**
> - **Run #1 — `CONCISE_COT_1024` zero-shot baseline:** MedQA `62.50%` | PubMedQA `74.50%` (F1 `64.75%`) | MedMCQA `57.00%` → **Macro Avg `64.67%` / F1 `61.62%`** (`10/600` unparsed, `1,865.7s`)
> - **Run #3 — Compute-Matched Random Search (20 candidates, 32w winner):** MedQA `61.50%` | PubMedQA `71.00%` (F1 `62.58%`) | MedMCQA `51.50%` → **Macro Avg `61.33%` / F1 `59.42%`** (`26/600` unparsed, `2,707.1s`, best search fitness `0.7396`)
> - **Run #2 — `HFPO v2+DE` (our method, 13w winner `f70744d0`):**
>   - **MedQA (`test`):** **`68.50%`** (±6.44%, F1 `68.06%`, `1/200` unparsed) — **`+6.00%` vs. CoT baseline, `+7.00%` vs. Random Search**
>   - **PubMedQA (`train_tail_disjoint`):** **`76.00%`** (±5.92%, F1 `64.34%`, `0/200` unparsed) — **`+1.50%` vs. CoT baseline, `+5.00%` vs. Random Search**
>   - **MedMCQA (`validation`):** **`58.50%`** (±6.83%, F1 `58.76%`, `0/200` unparsed) — **`+1.50%` vs. CoT baseline, `+7.00%` vs. Random Search**
>   - **Macro Avg:** **`67.67%` Acc / `63.72%` Macro F1** (**only `1/600` unparsed**, `1,482.6s`, best search fitness **`0.7917`**)
>   - That is **`+6.34%` Macro Avg Acc / `+4.30%` Macro F1 over compute-matched Random Search**, **`+3.00%` / `+2.10%` over the zero-shot CoT baseline**, **`+5.84%` over `board_exam`**, and **`+8.34%` over `expert`**.
>
> **And notice our winning evolved prompt** (`f70744d0`, 13 words, 0 meta-leaks):
> *"Condense your approach to highlight the most critical clinical details for each question."*
>
> **Two additional empirical findings we discovered:**
> 1. **Prompt-length trade-off (`fig_prompt_length_and_unparsed.png`):** When we enforced a 100-char / 20-word minimum in Run #3, longer 31–56 word prompts caused the 4B model to ramble past the 1,024-token cutoff (**`26/600` unparsed**, `20/200` on MedQA alone, and **`1.83×` slower inference**). Under a fixed CoT budget, concise, focused system prompts significantly reduce truncation and improve accuracy.
> 2. **PubMedQA imbalance (`fig_systems_and_imbalance.png`):** Accuracy is consistently **10–14 points higher than Macro F1** across all six methods — proving why reporting Accuracy alone would be misleading.
> 3. **Consumer-GPU systems optimization:** During CoT-1024 evolution, `batch_size = 16` hit `15.8 / 16.3 GB` VRAM on Windows WDDM and spilled KV-cache to system RAM (`85.1 min/gen`). Dropping to `EVAL_BATCH_SIZE = 8` cut VRAM to **`8.2 GB`** and accelerated Generation 2 to **`28.7 min/gen` (`3.0×` faster)**. (Separately, for 8-token non-CoT evaluation, left-padded batching gave a **`26.88×` internal speedup** with `93.75%` agreement on 16 MedQA questions.)
>
> **Live status of Run #4 (`EvoPrompt-GA` local baseline):** Same exact budget with `FitnessVector` feedback, DE crossover, and `(N+N) → N` survival pool all turned off. Its 3 generations of evolution just finished at **`0.7604` search fitness** (`leaks = 0`) — **`3.13%` below** our `HFPO v2+DE` (`0.7917`), and its final held-out `n = 200`/dataset evaluation is running right now.

---

## Research Objective 4: Differential Privacy & Secure Aggregation (1.25 min)
**RO4:** *"To implement and evaluate hybrid methods combining federated prompt tuning with privacy-enhancing technologies like differential privacy and secure aggregation."*

> For our fourth objective, we implemented, hardened, and tested both privacy-enhancing mechanisms in `src/federated/privacy/` across four modes: `none`, `dp`, `secure_agg`, and `dp + secure_agg`.
>
> - **Laplace Differential Privacy (`differential_privacy.py`):**
>   - Applies calibrated Laplace noise `Lap(0, Δf / ε)` locally at each hospital before any scalar score leaves the client.
>   - Clamps uniform draws to `(-0.5 + 1e-12, 0.5 - 1e-12)` to prevent `math.log(0.0)` numerical failures.
>   - Strips `dp_original_score` unless explicit debug mode is set.
>   - Tracks **sequential composition (`cumulative_epsilon()`) per hospital** — and crucially, **cached prompt evaluations spend `0` extra privacy budget**.
> - **Simulated Secure Aggregation (`secure_aggregation.py`):**
>   - Applies zero-sum random masks across participating sites so the coordinator recovers only the aggregate cross-site mean score, never an individual site's score, while stripping any residual prediction or raw-score fields.
> - **Integration verification:** Our end-to-end mock federated suite verified `none == secure_agg == 0.9000`, `dp == dp + secure_agg == 0.8622`, **`0` leaks** across all modes, and zero extra ε spent on cache hits.
>
> **Honest Threat-Model Caveats (explicitly disclosed in our paper):**
> 1. `SecureAggregationCoordinator` is currently an **in-process trusted-coordinator simulation** using zero-sum random masking — **not cryptographic MPC**.
> 2. DP sequential composition currently **logs and reports** cumulative `ε` for transparency rather than enforcing a hard stopping cutoff.
> 3. The full **empirical DP privacy–utility curve (`ε = 0.5 / 1.0 / 2.0`)** under `CONCISE_COT_1024` is queued as **Run #8** in Table 5.

---

## Summary & Remaining Roadmap (45 sec)
> To wrap up:
> - **All four research objectives** are implemented, audited, and backed by verified code and tests.
> - **Completed held-out experiments:** Run #1 (`CoT-1024` baseline), Run #2 (`HFPO v2+DE`, **`67.67%` Acc / `63.72%` F1**), Run #3 (Random Search, `61.33%` Acc / `59.42%` F1), with Run #4 (`EvoPrompt-GA` local baseline) finishing its final held-out evaluation right now.
> - **Paper deliverable ready today:** A **9-page conference paper draft (`HFPO_Paper_Draft.pdf`)** plus LaTeX/BibTeX source (`main.tex`, `references.bib`), containing **5 figures, 5 tables, Algorithm 1, Limitations/Threat Model, and 14 verified citations**.
>
> **Remaining experiments before conference submission:**
> 1. Finish **Run #4 (`EvoPrompt-GA`)** held-out eval (in progress now).
> 2. **Runs #5–6:** Two more seeds of `HFPO v2+DE` for **`mean ± std`** error bars and paired significance tests.
> 3. **Run #7:** Single-hospital (`medqa`-only) vs. federated 3-site transfer ablation.
> 4. **Run #8:** Full DP privacy–utility curve (`secure_agg`, `ε = 0.5 / 1.0 / 2.0`).
>
> Thank you, Professor — I'm happy to take any questions!

---

## Detailed Q&A Prep (Backup Answers)
- **Q: "Isn't +3.0% over baseline from a single seed too small for statistical significance?"**
  > A: Yes — we state that honestly in Section 6. At `n = 200` per dataset, each dataset's 95% CI is about `±6%`. What makes the signal compelling right now is that `HFPO v2+DE` improved on **all three datasets simultaneously**, beat compute-matched Random Search by **`+6.34%` Acc / `+4.30%` F1**, reduced truncation **26×** (`1/600` vs. `26/600`), and already beat `EvoPrompt-GA` on search fitness (`0.7917` vs. `0.7604`). Runs #5–6 will add two more seeds for `mean ± std` and paired McNemar tests across 600 questions.
- **Q: "Why didn't you test GPT-4 or larger models?"**
  > A: Our explicit goal is **zero-API, privacy-preserving local clinical deployment** on consumer hardware (RTX 5060 Ti, 16 GB VRAM). Sending hospital vignettes to GPT-4 defeats the privacy motivation. Using 4-bit `Qwen3-4B` proves federated discrete prompt optimization works under strict local compute constraints.
- **Q: "Is `PubMedQA` `train_tail_disjoint` a fair held-out split?"**
  > A: Yes — HuggingFace's `qiaojin/PubMedQA` (`pqa_labeled`) only provides a 1,000-row `train` split. We reserve the final 200 rows (`full[-200:]`) exclusively for held-out evaluation and sample evolution subsets strictly from earlier rows, disclosing this explicitly in the paper.
- **Q: "Why report both `26.88×` and `3.0×` speedups?"**
  > A: We keep them strictly separate so there is zero misleading framing: `26.88×` is our internal **non-CoT 8-token** batching ablation (MedQA `n = 16`, `93.75%` agreement), whereas `3.0×` is the **CoT-1024** speedup from dropping batch size `16 → 8` to eliminate Windows WDDM KV-cache paging (`15.8 → 8.2 GB` VRAM).
- **Q: "What is the biggest technical contribution beyond EvoPrompt?"**
  > A: Four concrete things: (1) strict **scalar-only federated privacy boundary** with DP composition tracking and zero-leak verification; (2) **per-site `FitnessVector` diagnostic feedback** driving DE crossover/mutation across heterogeneous clinical formats; (3) diagnosing and fixing the **small-model non-CoT ceiling, CoT truncation regex illusion, and prompt-length trade-off**; and (4) **fully local, API-free execution** on a single 16 GB consumer GPU.
