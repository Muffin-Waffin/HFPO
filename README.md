# HFPO: Heterogeneous Federated Prompt Optimization

**Privacy-Preserving Federated Prompt Optimization for Local Clinical Reasoning with Small Language Models.**

HFPO evolves discrete system prompts across multiple isolated clinical institutions (**MedQA**, **PubMedQA**, **MedMCQA**) using a **100% local, API-free 4-bit `Qwen/Qwen3-4B`** model on a single consumer GPU (RTX 5060 Ti, 16 GB VRAM) — without centralizing raw patient-style text or per-example predictions.

---

## Key Results (Held-Out, `n = 200` / Dataset, 600 Questions Total)

All Phase 2 evaluations run locally on 4-bit NF4 `Qwen/Qwen3-4B` under the strict `CONCISE_COT_1024` protocol (`enable_thinking=False`, `max_new_tokens=1024`, strict labeled/final-line parser, `RANDOM_SEED=51`, `leaks=0`):

| Method | Mode | MedQA (`test`) | PubMedQA (`train_tail_disjoint`) | MedMCQA (`validation`) | **Macro Avg (Acc / F1)** | Unparsed | Eval Time |
|---|---|---:|---:|---:|---:|---:|---:|
| `expert` (manual) | Non-CoT (8t) | 58.50% / 58.43% | 65.50% / 54.68% | 54.00% / 54.44% | 59.33% / 55.85% | — | 71.2s |
| `board_exam` (manual) | Non-CoT (8t) | 59.50% / 59.22% | 69.00% / 55.18% | 57.00% / 57.57% | 61.83% / 57.32% | — | 65.2s |
| HFPO (5 gen, non-CoT) | Non-CoT (8t) | 58.50% / 58.00% | 65.50% / 54.73% | 54.50% / 55.07% | 59.50% / 55.93% | — | 65.5s |
| `EvoPrompt-GA` local (Run 4, 31w) | CoT-1024 | 59.00% / 62.68% | 66.00% / 57.84% | 58.00% / 58.40% | 61.00% / 59.64% | 29/600 | 2,752.7s |
| Random Search (Run 3, 32w) | CoT-1024 | 61.50% / 64.11% | 71.00% / 62.58% | 51.50% / 51.58% | 61.33% / 59.42% | 26/600 | 2,707.1s |
| `cot` baseline (Run 1) | CoT-1024 | 62.50% / 62.78% | 74.50% / 64.75% | 57.00% / 57.34% | 64.67% / 61.62% | 10/600 | 1,865.7s |
| **HFPO v2+DE (Run 2, s51, 13w)** | **CoT-1024** | **68.50% / 68.06%** | **76.00% / 64.34%** | **58.50% / 58.76%** | **67.67% / 63.72%** | **1/600** | **1,482.6s** |
| HFPO v2+DE (Run 5, s102, 6w seed) | CoT-1024 | 62.00% / 63.40% | 74.50% / **65.80%** | 51.00% / 51.45% | 62.50% / 60.22% | 15/600 | 2,315.5s |
| HFPO v2+DE (Run 6, s203, 62w) | CoT-1024 | 63.00% / 63.15% | 73.00% / 62.05% | 56.00% / 56.68% | 64.00% / 60.63% | 8/600 | 1,742.7s |
| **3-seed `mean ± sd` (`s51, s102, s203`)** | **CoT-1024** | **64.50±3.5 / 64.87±2.8** | **74.50±1.5 / 64.06±1.9** | **55.17±3.8 / 55.63±3.8** | **64.72±2.7 / 61.52±1.9** | **8.0±7.0** | — |

### Transfer & Privacy–Utility Ablations (`WSL2 vLLM FP8`, `0/600` unparsed, `leaks=0`)

| Setting | MedQA (`test`) | PubMedQA (`disjoint`) | MedMCQA (`val`) | **Macro Avg (Acc / F1)** | Cum. `ε`/hosp |
|---|---:|---:|---:|---:|---:|
| Single-site `medqa`-only (Run 7) | 64.00% / 63.16% | 70.00% / 59.90% | 55.50% / 55.18% | 63.17% / 59.41% | — |
| 3-site `none` (`ε=∞`, Run 8) | 66.00% / 65.16% | 70.00% / 59.90% | 55.50% / 55.18% | 63.83% / 60.08% | `0.0` |
| Simulated `secure_agg` (Run 8) | 66.00% / 65.16% | 70.00% / 59.90% | 55.50% / 55.18% | 63.83% / 60.08% | `0.0` |
| Laplace DP `ε=2.0` (Run 8) | 66.00% / 65.16% | 70.00% / 59.90% | 55.50% / 55.18% | 63.83% / 60.08% | `52.0` |
| **Laplace DP `ε=1.0` (Run 8)** | **66.50% / 65.51%** | **76.50% / 63.12%** | **61.00% / 60.58%** | **68.00% / 63.07%** | **`25.0`** |
| Laplace DP `ε=0.5` (Run 8) | 66.50% / 65.62% | 72.50% / 60.59% | 56.00% / 55.86% | 65.00% / 60.69% | `12.0` |

### Highlights
- **+6.67% Macro Avg Acc / +4.08% Macro F1** over local **`EvoPrompt-GA`** (29× fewer unparsed, 1.86× faster inference).
- **+6.34% Macro Avg Acc / +4.30% Macro F1** over compute-matched **Random Search** (26× fewer unparsed, 1.83× faster inference).
- **+3.00% Macro Avg Acc / +2.10% Macro F1** over zero-shot **`CONCISE_COT_1024`** baseline (10× fewer unparsed, 1.26× faster inference).
- **Search fitness:** `0.7917` (HFPO v2+DE) vs. `0.7604` (EvoPrompt-GA) vs. `0.7396` (Random Search).
- **Winning prompt (`f70744d0`, 13 words, 0 meta-leaks):** `"Condense your approach to highlight the most critical clinical details for each question."`
- **Systems efficiency:** Dropping CoT-1024 batch size `16 → 8` cut Windows WDDM VRAM from `15.8 GB` to `8.2 GB` (**3.0× faster** evolution). Separately, non-CoT 8-token batching achieved a **26.88×** internal speedup (`93.75%` agreement on 16 MedQA questions).

> **Status:** All 8 Phase 2 experiments are complete (zero pending cells in Tables 1–5). WSL2 `vLLM 0.31.0` (`FP8`, FlashAttention-2, prefix caching) accelerated 600-question held-out evaluation by **9.7×** (`1,482.6s → 153.6s`) on the same RTX 5060 Ti.

---

## Architecture & Privacy Design

![HFPO Architecture](paper/fig_architecture.png)

- **Scalar-Only Client Boundary (`src/federated/hospital_client.py`):** Enforces `expose_predictions=False` by default so raw patient-style text and per-question predictions never leave any hospital.
- **Laplace Differential Privacy (`src/federated/privacy/differential_privacy.py`):** Local Laplace noise with uniform clamping, `dp_original_score` stripped before transmission, and sequential composition tracking (`cumulative_epsilon()`, **0 extra ε on cached prompts**). *Currently reporting-only (no hard budget cutoff).*
- **Simulated Secure Aggregation (`src/federated/privacy/secure_aggregation.py`):** Zero-sum masking so only the cross-site aggregate mean is recovered, stripping any residual leak keys. *Note: in-process trusted-coordinator simulation, not cryptographic MPC.*
- **HFPO v2+DE Evolution Engine (`src/evolution/`):** Injects per-site `FitnessVector` diagnostics (strongest/weakest hospital) into Differential Evolution crossover and mutation, retains an elitist deduplicated `(N+N) → N` survival pool, and blocks optimizer meta-terms/dataset names via `_validate_no_meta_leak()`.
- **Strict CoT Evaluation (`src/evaluation/scorer.py`):** Disables `<think>` bloat for `CONCISE_COT_1024`, rejects prose-article regex fallbacks, and supports left-padded batching (`EVAL_BATCH_SIZE=8`) with automatic `bs=1` fallback on OOM/error.

---

## Quick Start

### 1. Installation

```bash
git clone https://github.com/Muffin-Waffin/HFPO.git
cd HFPO
pip install -r requirements.txt
```

### 2. Run Tests

```bash
pytest tests/test_parser.py -v
```

### 3. Run Experiments

```bash
# Run HFPO v2+DE evolution
python -u -m experiments.run_evolution --generations 3 --pop-size 8 --subset-size 32

# Phase 2 Run 1: CONCISE_COT_1024 zero-shot baseline (n=200/dataset)
python -u -m experiments.run_phase2_cot_baseline

# Phase 2 Run 3: Compute-matched Random Search (20 candidates + held-out eval)
python -u -m experiments.run_phase2_random_search --candidates 20 --subset-size 32 --batch-size 8 --max-tokens 1024 --heldout-n 200 --seed 51

# Phase 2 Run 4: Local EvoPrompt-GA baseline (no FitnessVector/DE/survivor pool)
python -u -m experiments.run_phase2_evoprompt_ga
```

---

## Repository Structure

```text
HFPO/
├── configs/config.py                  # Unified experiment, model, CoT & privacy config
├── src/
│   ├── core/                          # PromptCandidate, Population, FitnessVector, EvaluationCache, LineageTracker
│   ├── data/                          # MedQA, PubMedQA, MedMCQA loaders
│   ├── evaluation/                    # Left-padded batched scorer & strict CoT parser
│   ├── evolution/                     # EvolutionEngine, DE crossover/mutation templates, meta-leak validator
│   ├── federated/                     # FederatedServer, HospitalClient, Laplace DP, simulated SecAgg
│   └── llms/                          # 4-bit NF4 model loader (with Windows triton guard)
├── experiments/                       # Evolution, baselines, CoT pilot, EvoPrompt-GA & Random Search runners
├── literature/                        # 14 verified peer-reviewed references, citation proofs & evidence audit
├── paper/                             # Conference paper draft (HFPO_Paper_Draft.pdf, main.tex, references.bib, 5 figures)
├── results/                           # Verified JSON/JSONL logs from Phase 1 & Phase 2 experiments
├── tests/test_parser.py               # Parser unit tests (23/23 passing)
└── to_human/                          # Presentation script & MP4 videos
```

---

## Paper & Presentation Deliverables

- **Draft Paper PDF:** [`paper/HFPO_Paper_Draft.pdf`](paper/HFPO_Paper_Draft.pdf) (9 pages, 5 figures, 5 tables, 14 verified references)
- **LaTeX Source (Overleaf-ready):** [`paper/main.tex`](paper/main.tex) + [`paper/references.bib`](paper/references.bib)
- **Verified Literature Audit:** [`literature/verified_references.bib`](literature/verified_references.bib), [`literature/citation_proofs.md`](literature/citation_proofs.md), [`literature/evidence_audit.md`](literature/evidence_audit.md)
- **Research Logs:** [`research-log.md`](research-log.md), [`findings.md`](findings.md), [`HFPO_results_tracker.md`](HFPO_results_tracker.md)
- **Presentation Script:** [`to_human/Professor_Presentation_Script.md`](to_human/Professor_Presentation_Script.md)

---

## Requirements

- Python 3.10+ (tested on Python 3.14.2 on Windows)
- NVIDIA GPU with CUDA (tested on RTX 5060 Ti 16 GB VRAM)
- See clean cross-platform [`requirements.txt`](requirements.txt)
