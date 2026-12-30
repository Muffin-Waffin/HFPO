# Research Objective 2 — Budget-Aware, Truncation-Safe Federated Prompt Evolution

**Filed:** 2026-12-30
**Status:** Proposed (companion / follow-on direction to active HFPO Paper / RO-1)
**Frameworks Applied:**
- `brainstorming-research-ideas`: F1 (Problem-First), F2 (Abstraction Ladder), F3 (Tension Hunting), F6 (Failure Analysis & Boundary Probing), F7 (Simplicity Test), F8 (Stakeholder Rotation), F10 (Explain-It Test)
- `creative-thinking-for-research`: F2 (Problem Reformulation), F4 (Constraint Manipulation), F5 (Negation & Inversion), F8 (Janusian/Dialectical Thinking)

---

## 1. Proposed Research Topic

**Title:** *Shorter, Sharper, Safer: Multi-Objective Budget-Aware Prompt Evolution for Local Clinical Reasoning LLMs*

**Short Name:** `Pareto-HFPO` (or *Truncation-Safe Federated Prompt Optimization*)

**Two-Sentence Pitch (Explain-It Test):**
> Discrete prompt optimizers for local reasoning LLMs (such as EvoPrompt and HFPO v1) optimize accuracy under a fixed token cap while ignoring induced reasoning length, parser reliability, and class imbalance—causing verbose evolved prompts to trigger truncation cliffs, 1.8×–2× slower inference, masked fallback errors, and minority-class degradation. We reformulate federated prompt optimization as a **constrained multi-objective Pareto problem** that jointly optimizes **Macro F1**, **truncation-free completion rate**, **generated-token cost**, and **cumulative DP privacy budget ($\varepsilon$)**, enabling a single local 4-bit LLM to discover shorter, faster, more reliable, and privacy-efficient clinical prompts.

**Target Venues:** ML4H, NeurIPS/ICLR/ACL Workshops on Efficiency/Health/Privacy, or main-track EMNLP/NAACL/ICLR (as a general discrete prompt optimization + reasoning-efficiency paper).

---

## 2. Research Objective

To design, formalize, and empirically validate a **budget-aware, truncation-safe multi-objective evolutionary prompt optimizer** that operates across heterogeneous, privacy-isolated clinical datasets on consumer hardware (single 4-bit quantized LLM), achieving simultaneously:
1. **Higher equitable accuracy** (Macro F1 alongside Accuracy across imbalanced tasks such as PubMedQA).
2. **Elimination of the silent truncation cliff** (minimizing unparsed/cut-off generations via explicit length-and-format feasibility constraints).
3. **Lower test-time compute & latency** (reducing average generated tokens per query rather than treating token cost as free).
4. **Higher privacy-budget efficiency** (allocating cumulative Laplace DP $\varepsilon$ away from demonstrably truncated or dominated candidate prompts).
5. **Diagnostic understanding of operator quality** (identifying why LLM-based mutation yields overwhelmingly negative fitness deltas under low token budgets and designing truncation-aware, length-preserving operators).

---

## 3. Core Empirical Motivation (From Current HFPO Logs)

This objective emerges directly from anomalies observed in [research-log.md](file:///D:/hfpo/HFPO/research-log.md) and [findings.md](file:///D:/hfpo/HFPO/findings.md):

- **The Truncation Cliff (Accuracy Is Not Smooth in Token Budget):**
  - On held-out MedQA (`Qwen3-4B`, `n=48`), `CONCISE_COT_512` yielded `41.67%` Acc (`25/48` unparsed) and `COT_1024` (`enable_thinking=True`) yielded `39.58%` Acc (`28/48` unparsed), whereas `CONCISE_COT_1024` (`enable_thinking=False`) jumped to `72.92%` Acc (`3/48` unparsed).
  - Earlier `cot_256` collapsed to `27.0%` MedQA Acc (`14.96%` Macro F1) because a fallback regex matched prose tokens (e.g., `"A patient..."`), masking truncation as valid answers.
- **The Accuracy–Latency–Reliability Alignment Signal:**
  - In Phase 2 Run #2 (`HFPO v2 + DE`, `CONCISE_COT_1024`), the winning prompt (*"Condense your approach to highlight the most critical clinical details for each question."*) achieved **`67.67%` Macro Avg Acc**, **`63.72%` Macro F1**, **`1/600` unparsed**, and **`1,482.6s`** eval time (`n=200`/dataset).
  - By contrast, compute-matched Random Search (Run #3) selected a verbose self-consistency prompt (*"Explore multiple reasoning strategies..."*) that got **`61.33%` Acc**, **`59.42%` Macro F1**, **`26/600` unparsed** (`20/200` on MedQA), and **`2,707.1s`** eval time (**1.83× slower** and **26× more unparsed**).
- **The Destructive Mutation Paradox:**
  - Under non-CoT evaluation, **25/26** mutation strategies on `Qwen3-8B` and **8/8** on `Qwen3-4B` produced **negative average fitness deltas**.
- **The Accuracy vs. Macro F1 Divergence:**
  - On imbalanced PubMedQA (`yes/no/maybe`), Run #2 improved Accuracy (`74.50% -> 76.00%`) over the CoT-1024 baseline while Macro F1 edged slightly lower (`64.75% -> 64.34%`)—demonstrating that scalar Accuracy rewards can conceal minority-class erosion.

---

## 4. Ideation Lenses Used (Key Reformulations)

| Framework | Current Paradigm (HFPO v1 / EvoPrompt) | Proposed Shift (Pareto-HFPO) |
|---|---|---|
| **Problem Reformulation** (CT-F2) | Maximize scalar accuracy $A(p)$ under fixed token cap | Maximize Pareto frontier over $(\text{Macro F1}(p),\; -\text{Tokens}(p),\; \text{CompletionRate}(p))$ subject to privacy budget $\varepsilon_{\text{total}}$ |
| **Constraint Manipulation** (CT-F4) | Soft/hidden assumption: *"token cap only prevents runaway generation"* | Expose token cap as a primary optimization constraint; enforce hard parser validity and cost accounting |
| **Negation & Inversion** (CT-F5) | *"More reasoning steps (CoT / self-consistency) always help"* | *"Under fixed local budgets, verbose prompts hurt both accuracy and latency via truncation cliffs"* |
| **Janusian Thinking** (CT-F8) | Accuracy **vs.** Efficiency as an unavoidable trade-off | Seek synthesis: concise, structured clinical instructions that *improve* accuracy while *cutting* tokens and unparsed rates |
| **Abstraction Ladder** (BR-F2) | **Up:** General law of *prompt-induced reasoning-length dynamics* under bounded compute. **Down:** Exact `MAX_NEW_TOKENS` cliff on `Qwen3-4B` clinical QA. **Sideways:** Borrow *early-stopping / bandit allocation* from hyperparameter optimization. | |
| **Stakeholder Rotation** (BR-F8) | ML engineer sees accuracy only | **Clinician:** minority-class recall (`no`/`maybe`) & no silent failures. **Hospital Operator:** GPU wall-clock & token cost. **Privacy Officer:** DP $\varepsilon$ spent per useful signal. |

---

## 5. Identified Research Gaps

### Gap 1: Unmodeled Prompt-Induced Truncation Cliffs in Discrete Prompt Optimization
- **What is missing:** Existing discrete prompt optimizers (EvoPrompt, APE, OPRO, FedDTPT, GRACE) evaluate candidate prompts using scalar accuracy under a fixed `max_new_tokens` cap, without modeling how prompt wording alters output-length distributions or truncation probability.
- **Why it matters:** A single verbose instruction can jump from `<1%` to `10–50%` truncation, causing a non-linear accuracy drop and false-positive regex parsing.
- **Research question:** *Can we characterize the prompt-induced length–truncation–accuracy phase transition and prevent optimizer selection of truncation-prone prompts?*

### Gap 2: Absence of Inference-Cost & Reliability Objectives in Federated Prompt Search
- **What is missing:** Published federated prompt optimization papers optimize task accuracy alone while treating inference latency, token count, and unparsed-output rate as free externalities.
- **Why it matters:** On edge/hospital 4-bit GPUs (where wall-clock per generation is 20–50 min), a `1.8×` token blowup directly doubles deployment cost and queue latency.
- **Research question:** *Does multi-objective Pareto selection (e.g., NSGA-II / hypervolume or scalarized Macro F1 + length penalty) dominate single-objective accuracy evolution on both held-out quality and inference speed?*

### Gap 3: Class-Imbalance Blindness in Heterogeneous Multi-Hospital Aggregation
- **What is missing:** Averaging raw accuracy across heterogeneous datasets (e.g., MedQA 4/5-way MCQ, MedMCQA 4-way MCQ, imbalanced PubMedQA yes/no/maybe) rewards prompts that exploit majority-class priors on skewed hospitals.
- **Why it matters:** In clinical triage/QA, high accuracy driven by majority-class bias can suppress recall on rare but high-stakes `no`/`maybe` findings.
- **Research question:** *How does replacing scalar Accuracy with Macro F1 (or worst-hospital-first / egalitarian aggregation) change evolved prompt semantics and cross-hospital fairness?*

### Gap 4: Privacy-Budget Waste on Uninformative / Truncated Candidates in DP Prompt Evolution
- **What is missing:** Standard Local DP mechanisms (e.g., per-evaluation Laplace noise with sequential composition) expend equal privacy budget $\varepsilon$ on every candidate prompt—even verbose/malformed prompts that fail to parse or are strictly dominated.
- **Why it matters:** Under tight cumulative $\varepsilon$ budgets, wasting queries on bad prompts destroys the privacy–utility frontier faster than necessary.
- **Research question:** *Can client-side length/format pre-screening and adaptive fidelity allocation (low-$n$ screening → high-$n$ promotion) significantly improve the $\varepsilon$–Macro F1 frontier?*

### Gap 5: The Destructive Mutation Paradox in Self-Hosted Quantized Optimizers
- **What is missing:** Most evolutionary prompt frameworks assume a frontier API optimizer (GPT-3.5/4) generates reliably better mutations. When the optimizer is the *same* 4-bit local LLM, 8/8 to 25/26 mutation strategies exhibit negative average fitness delta—yet little work diagnoses *why* or benchmarks crossover/DE vs. mutation under matched compute.
- **Why it matters:** If mutation systematically degrades strong parents, compute spent on unguided mutation slows convergence and depletes privacy budget.
- **Research question:** *Are negative deltas caused by prompt bloat, instruction drift, or loss of format constraints—and do length-constrained/DE-only operators outperform full adaptive meta-mutation?*

### Gap 6: Prompt Portability vs. Model-Specific Evolution (Quantized Reasoning Families)
- **What is missing:** Prompts evolved on `Qwen3-8B` (train split) failed to beat a manual `board_exam` prompt on `Qwen3-4B` held-out splits (`59.00%` vs `61.67%`). There is little standardized evaluation of whether *conciseness-optimized* prompts transfer better across model scales (`4B ↔ 8B ↔ 14B`) and reasoning modes (`enable_thinking=False` vs `True`) than verbose prompts.
- **Why it matters:** Hospitals upgrading or quantizing local models need to know whether evolved prompts are reusable assets or tightly overfit to one model's verbosity prior.
- **Research question:** *Do Pareto-evolved concise prompts transfer significantly better across model sizes and reasoning modes than accuracy-only evolved prompts?*

---

## 6. Candidate Ideas Explored & Filtered (Converge Phase)

| Candidate Direction | Problem-First? | Novelty | Feasibility on Current Repo | Decision |
|---|---|---|---|---|
| **A. Pareto-HFPO (Macro F1 + Completion Rate + Token Cost + DP Budget)** | Strong (backed by 4 measured failures) | High (reframes prompt evo formalism) | **High** (reuses existing evaluator & logging) | **Selected (Primary RO-2)** |
| **B. Length-Aware Prompt Mutation Operators / DE-vs-Mutation Diagnosis** | Strong | Medium-High | **High** | **Folded into RO-2 as Exp 2 & Gap 5** |
| **C. Cross-Scale Prompt Transfer (`4B ↔ 8B ↔ Llama/Phi`)** | Medium | Medium | Medium (needs extra GPU runs) | **Folded into RO-2 as Exp 4 & Gap 6** |
| **D. Federated Continuous Soft-Prompt / LoRA Tuning** | Medium | Low (crowded: DP-FPL, FedLoRA) | Low (breaks black-box/text-auditability claim) | **Rejected** |
| **E. External Verifier / Multi-Agent Debate per Hospital** | Medium | Low-Medium | Low (3×–5× slower on 16GB consumer GPU) | **Parked** |

---

## 7. Concrete Experiments & 2-Week Pilot Plan

### Core Experiments for RO-2
1. **Truncation Phase-Transition Curve:** Sweep `MAX_NEW_TOKENS ∈ {128, 256, 512, 768, 1024, 1536}` for concise vs. verbose (`self-consistency`) vs. `thinking=True` prompts across MedQA/PubMedQA/MedMCQA; plot Accuracy, Macro F1, Unparsed %, and Mean Output Tokens.
2. **Single-Objective vs. Pareto-HFPO:** Compare (a) Accuracy-only HFPO, (b) Macro-F1-only HFPO, (c) Macro-F1 + Token-Penalty + Hard Completion-Rate HFPO, and (d) DE-only vs. Mutation-heavy vs. Adaptive Meta-Mutation under matched token budgets.
3. **DP Privacy–Utility Frontier with Fidelity Gating:** Compare uniform Laplace DP vs. two-stage (small-$n$ screening / non-truncated gating) DP composition across cumulative $\varepsilon \in \{1, 2, 5, 10, \infty\}$.
4. **Cross-Scale / Cross-Hospital Transfer:** Evaluate Pareto-selected concise prompts vs. accuracy-only prompts across `Qwen3-4B`, `Qwen3-8B`, and leave-one-hospital-out transfer.

### 2-Week Feasibility Pilot
- **Week 1:** Add `mean_generated_tokens` and `unparsed_rate` to `EvaluationRecord` summary metrics (aggregate-only, zero privacy leak!). Run Experiment 1 sweep on `n=100`/dataset to map the exact truncation cliff.
- **Week 2:** Implement Pareto/scalarized fitness `F(p) = MacroF1(p) - λ * norm_tokens(p) - μ * unparsed_rate(p)` and run a 3-gen comparison against Run #2 (`HFPO v2 + DE`, Seed 51) at `subset=32, bs=8` (~2.5h per run on RTX 5060 Ti).

### Strongest Anticipated Objection & Response
- **Objection:** *"Adding a length penalty to prompt optimization is a simple reward-shaping trick—why is this a research contribution?"*
- **Response:** The contribution is not merely adding `-λ * length`. First, we empirically expose and quantify the **non-linear truncation cliff and silent parser-masking failure** in discrete prompt optimization for local reasoning LLMs (showing a `26×` unparsed spike and `6.34%` drop). Second, we show the counter-intuitive **win–win synthesis** (concise evolved prompts can simultaneously beat verbose ones on accuracy *and* cut inference cost ~1.8×). Third, we connect prompt-length feasibility directly to **cumulative DP privacy-budget efficiency** in heterogeneous federated settings.
