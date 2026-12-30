# Literature Survey — HFPO

## 1. EvoPrompt (Base Paper)
- **Citation:** Guo et al. (2024). *Connecting Large Language Models with Evolutionary Algorithms Yields Powerful Prompt Optimizers.* ICLR 2024. `arXiv:2309.08532v3`.
- **Local files:** `../2309.08532v3.pdf`, `../EvoPrompt/`
- **Summary:** Connects LLMs with GA and DE operators to evolve discrete prompts on a single centralized dev set. Requires an external LLM (GPT-3.5/4) to execute evolutionary operators and has no privacy mechanism.
- **Relevance & Critiques to Address in HFPO:**
  - Single-dataset, centralized, external-API assumption breaks in regulated clinical settings.
  - Known flaws in EvoPrompt paper: BBH dev/test leakage (p. 8), Table 1 vs. Table 14 numeric mismatches, negative normalized scores on some BBH tasks (Fig. 3) despite claiming improvement on all 22 tasks, truncated/corrupted "best" prompts (Tables 14, 17, 18), single-seed GPT-3.5 results, no statistical significance testing.
  - HFPO should directly improve on methodological rigor: strict dev/test split, multi-seed mean ± std, Accuracy + Macro F1, clean formal algorithm boxes, and explicit privacy accounting.

*(To be expanded with APE, APO, FedPrompt/Federated Prompt Tuning, and Local DP literature during Phase 2.)*

## 2. Related Work Discovered via Web Search (2026-12-30)
*(Note: Fetch exact BibTeX / DOIs via Semantic Scholar / CrossRef API before camera-ready — per `ml-paper-writing` anti-hallucination rule.)*

- **FedDTPT** — Federated Discrete Token Prompt Tuning for LLMs (`arxiv.org`, `[VERIFY EXACT CITATION]`).
  - Optimizes discrete tokens locally on decentralized clients; server aggregates via clustering/similarity without sharing continuous gradients.
  - **Contrast with HFPO:** HFPO evolves **human-readable natural-language clinical instructions** (not raw token IDs), runs fully locally on a single 4-bit model, adds **Local DP with cumulative `ε` tracking + pairwise-mask Secure Aggregation**, and explicitly uses **FitnessVector-guided multi-hospital feedback**.
- **FDPT** — Federated Discrete Prompt Tuning for Vision-Language Models (`thecvf.com`, `[VERIFY EXACT CITATION]`).
  - Discrete prompt optimization across decentralized clients in VLM setting.
- **DP-FPL** — Differentially Private Federated Prompt Learning (`arxiv.org`, `[VERIFY EXACT CITATION]`).
  - Applies formal DP to federated continuous/adapter prompts (low-rank factorization, decoupled global/local prompts) to address PII/PHI utility-privacy trade-offs.
  - **Contrast with HFPO:** Operates on **discrete text prompts** (zero gradient/weight access required) with per-query Laplace DP + sequential composition tracking.
- **POPri** — Policy Optimization for Private Data (`[VERIFY EXACT CITATION]`).
  - Uses private client feedback as RL/DPO reward for privacy-preserving data/prompt alignment.
- **GRACE** — Medical/clinical discrete prompt optimization benchmarked against EvoPrompt DE (`arxiv.org`, `[VERIFY EXACT CITATION]`).
  - Confirms EvoPrompt's DE operator as a standard clinical QA baseline.
- **Qwen3 Biomedical Evaluation Gap:**
  - Public leaderboards lack standardized standalone zero-shot CoT breakdowns for **Qwen3-4B / Qwen3-8B** across **MedQA + PubMedQA + MedMCQA** simultaneously — making our clean held-out **Accuracy ± SE + Macro F1** baseline table itself a useful empirical contribution!
