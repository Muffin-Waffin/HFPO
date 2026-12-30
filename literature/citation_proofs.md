# Citation Proofs — HFPO Literature Verification

All 14 entries in [verified_references.bib](file:///D:/hfpo/HFPO/literature/verified_references.bib) were verified via web search on 2026-12-30. No fabricated fields and no duplicate BibTeX keys.

---

## 1. `guo2024evoprompt` — EvoPrompt
- **Status:** VERIFIED
- **Title:** *EvoPrompt: Connecting LLMs with Evolutionary Algorithms Yields Powerful Prompt Optimizers*
- **Authors:** Qingyan Guo, Rui Wang, Junliang Guo, Bei Li, Kaitao Song, Xu Tan, Guoqing Liu, Jiang Bian, Yujiu Yang
- **Venue / Year:** ICLR 2024
- **ID / URL:** `arXiv:2309.08532` — https://arxiv.org/abs/2309.08532
- **Verified Fact (Why we cite it):** Gradient-free, parameter-free discrete prompt optimizer connecting LLMs with evolutionary algorithms (maintains a population of prompts, iteratively generates candidates via LLM-driven evolutionary operators, evaluated on a centralized dev set across 31 datasets including BIG-Bench Hard, reporting up to 25% gains on BBH). Serves as HFPO's direct centralized evolutionary base paper.

## 2. `wu2024feddtpt` — FedDTPT
- **Status:** VERIFIED (arXiv preprint; concurrent ICLR 2025 OpenReview submission history)
- **Title:** *FedDTPT: Federated Discrete and Transferable Prompt Tuning for Black-Box Large Language Models*
- **Authors:** Jiaqi Wu, Simin Chen, Yuzhe Yang, Yijiang Li, Shiyue Hou, Rui Jing, Zehua Wang, Wei Chen, Zijian Tian
- **Venue / Year:** arXiv preprint, 2024
- **ID / URL:** `arXiv:2411.00985` — https://arxiv.org/abs/2411.00985
- **Verified Fact (Why we cite it):** First federated discrete and transferable prompt tuning framework for black-box LLMs; clients perform token-level discrete optimization via accuracy feedback and the server aggregates local prompt tokens using semantic-similarity attention, elbow detection, and DBSCAN clustering—contrasting with HFPO's human-readable clinical instructions and formal DP/composition accounting.

## 3. `wu2025fdpt` — FDPT
- **Status:** VERIFIED
- **Title:** *FDPT: Federated Discrete Prompt Tuning for Black-Box Visual-Language Models*
- **Authors:** Jiaqi Wu, Simin Chen, Jing Tang, Yuzhe Yang, Yiming Chen, Lixu Wang, Song Lin, Zehua Wang, Wei Chen, Zijian Tian
- **Venue / Year:** IEEE/CVF ICCV 2025, pp. 2461–2470
- **ID / URL:** https://openaccess.thecvf.com/content/ICCV2025/html/Wu_FDPT_Federated_Discrete_Prompt_Tuning_for_Black-Box_Visual-Language_Models_ICCV_2025_paper.html
- **Verified Fact (Why we cite it):** Extends federated discrete prompt tuning to black-box vision-language models using LLM-driven textual feedback on clients and evolutionary semantic-similarity aggregation on the server without sharing vulnerable prediction logits.

## 4. `tran2025dpfpl` — DP-FPL
- **Status:** VERIFIED
- **Title:** *Privacy-Preserving Personalized Federated Prompt Learning for Multimodal Large Language Models*
- **Authors:** Linh Tran, Wei Sun, Stacy Patterson, Ana Milanova
- **Venue / Year:** ICLR 2025
- **ID / URL:** `arXiv:2501.13904` — https://arxiv.org/abs/2501.13904
- **Verified Fact (Why we cite it):** Introduces DP-FPL, which applies low-rank factorization to decouple generalizable and personalized continuous prompts and applies local DP to the two low-rank components of the local prompt and global DP to the global prompt—contrasting with HFPO's discrete text prompt setting requiring zero gradient/weight access.

## 5. `hou2025popri` — POPri
- **Status:** VERIFIED
- **Title:** *POPri: Private Federated Learning using Preference-Optimized Synthetic Data*
- **Authors:** Charlie Hou, Mei-Yu Wang, Yige Zhu, Daniel Lazar, Giulia Fanti
- **Venue / Year:** ICML 2025 (previously ICLR 2025 Workshop on Synthetic Data)
- **ID / URL:** `arXiv:2504.16438` — https://arxiv.org/abs/2504.16438
- **Verified Fact (Why we cite it):** Treats private client feedback in DP synthetic data generation as an RL reward and applies DPO to fine-tune LLMs for DP synthetic data; reports closing the gap between fully-private and non-private next-token prediction accuracy by up to 58% on LargeFedBench.

## 6. `shi2025grace` — GRACE
- **Status:** VERIFIED *(Note on framing: GRACE is a general prompt optimization framework evaluated across domain-specific benchmarks including MedQA, not a medical-only framework as briefly implied in `survey.md`.)*
- **Title:** *No Loss, No Gain: Gated Refinement and Adaptive Compression for Prompt Optimization*
- **Authors:** Wenhang Shi, Yiren Chen, Shuqing Bian, Xinyi Zhang, Kai Tang, Pengfei Hu, Zhe Zhao, Wei Lu, Xiaoyong Du
- **Venue / Year:** NeurIPS 2025
- **ID / URL:** `arXiv:2509.23387` — https://arxiv.org/abs/2509.23387
- **Verified Fact (Why we cite it):** Introduces GRACE, combining Gated Refinement (feedback regulation and update rejection gates) with Adaptive Compression to escape local optima in prompt optimization; evaluated across complex/domain-specific benchmarks including MedQA, highlighting the challenge when neither base LLM nor optimizer has specialized clinical knowledge.

## 7. `wu2025automedprompt` — AutoMedPrompt
- **Status:** VERIFIED *(Bonus verified medical prompt optimization reference discovered during verification.)*
- **Title:** *AutoMedPrompt: A New Framework for Optimizing LLM Medical Prompts Using Textual Gradients*
- **Authors:** Sean Wu, Michael Koo, Fabien Scalzo, Ira Kurtz
- **Venue / Year:** arXiv preprint, February 2025
- **ID / URL:** `arXiv:2502.15944` — https://arxiv.org/abs/2502.15944
- **Verified Fact (Why we cite it):** Specifically optimizes medical prompts for open-source LLMs (e.g., Llama 3) using textual gradients without fine-tuning, evaluated on medical QA benchmarks including MedQA, PubMedQA, and NephSAP.

## 8. `zhou2023ape` — APE
- **Status:** VERIFIED
- **Title:** *Large Language Models Are Human-Level Prompt Engineers*
- **Authors:** Yongchao Zhou, Andrei Ioan Muresanu, Ziwen Han, Keiran Paster, Silviu Pitis, Harris Chan, Jimmy Ba
- **Venue / Year:** ICLR 2023
- **ID / URL:** `arXiv:2211.01910` — https://arxiv.org/abs/2211.01910
- **Verified Fact (Why we cite it):** Foundational Automatic Prompt Engineer (APE) paper demonstrating LLM-generated and LLM-scored instruction synthesis as an alternative to manual prompt engineering.

## 9. `pryzant2023protegi` — APO / ProTeGi
- **Status:** VERIFIED
- **Title:** *Automatic Prompt Optimization with "Gradient Descent" and Beam Search*
- **Authors:** Reid Pryzant, Dan Iter, Jerry Li, Yin Tat Lee, Chenguang Zhu, Michael Zeng
- **Venue / Year:** EMNLP 2023
- **ID / URL:** `arXiv:2305.03495` / ACL Anthology — https://aclanthology.org/2023.emnlp-main.494/ (https://arxiv.org/abs/2305.03495)
- **Verified Fact (Why we cite it):** Introduces ProTeGi/APO, a non-parametric prompt optimizer using natural-language "textual gradients" from minibatch error critiques combined with beam search and multi-armed bandit selection.

## 10. `jin2021medqa` — MedQA
- **Status:** VERIFIED
- **Title:** *What Disease Does This Patient Have? A Large-Scale Open Domain Question Answering Dataset from Medical Exams*
- **Authors:** Di Jin, Eileen Pan, Nassim Oufattole, Wei-Hung Weng, Hanyi Fang, Peter Szolovits
- **Venue / Year:** *Applied Sciences*, Vol. 11, Issue 14, Article 6421, 2021
- **ID / URL:** `DOI:10.3390/app11146421` — https://doi.org/10.3390/app11146421
- **Verified Fact (Why we cite it):** Source of the MedQA medical licensing exam QA benchmark used to evaluate HFPO.

## 11. `jin2019pubmedqa` — PubMedQA
- **Status:** VERIFIED
- **Title:** *PubMedQA: A Dataset for Biomedical Research Question Answering*
- **Authors:** Qiao Jin, Bhuwan Dhingra, Zhengping Liu, William Cohen, Xinghua Lu
- **Venue / Year:** EMNLP-IJCNLP 2019
- **ID / URL:** ACL Anthology `D19-1259` — https://aclanthology.org/D19-1259/
- **Verified Fact (Why we cite it):** Source of the PubMedQA biomedical research yes/no/maybe QA benchmark used to evaluate HFPO.

## 12. `pal2022medmcqa` — MedMCQA
- **Status:** VERIFIED
- **Title:** *MedMCQA: A Large-scale Multi-Subject Multi-Choice Dataset for Medical domain Question Answering*
- **Authors:** Ankit Pal, Logesh Kumar Umapathi, Malaikannan Sankarasubbu
- **Venue / Year:** CHIL 2022, PMLR Vol. 174
- **ID / URL:** https://proceedings.mlr.press/v174/pal22a.html
- **Verified Fact (Why we cite it):** Source of the MedMCQA multi-subject multiple-choice medical QA benchmark used to evaluate HFPO.

## 13. `yang2025qwen3` — Qwen3 Technical Report
- **Status:** VERIFIED
- **Title:** *Qwen3 Technical Report*
- **Authors:** An Yang et al. (Qwen Team, Alibaba Group; all 60 authors listed in `verified_references.bib`)
- **Venue / Year:** arXiv preprint, May 2025
- **ID / URL:** `arXiv:2505.09388` — https://arxiv.org/abs/2505.09388
- **Verified Fact (Why we cite it):** Technical specification of the Qwen3 dense and MoE model family (0.6B–235B parameters, 36T pre-training tokens, Apache 2.0, unified thinking/non-thinking modes) used as HFPO's local inference/evolution backbone.

## 14. `dwork2014algorithmic` — Dwork & Roth (2014)
- **Status:** VERIFIED
- **Title:** *The Algorithmic Foundations of Differential Privacy*
- **Authors:** Cynthia Dwork, Aaron Roth
- **Venue / Year:** *Foundations and Trends in Theoretical Computer Science*, Vol. 9, No. 3–4, pp. 211–407, 2014
- **ID / URL:** `DOI:10.1561/0400000042` — https://doi.org/10.1561/0400000042
- **Verified Fact (Why we cite it):** Formal basis for HFPO's differential privacy mechanisms: **Theorem 3.6 (Laplace Mechanism)** proves that adding independent $\text{Lap}(\Delta f / \varepsilon)$ noise to a query with $\ell_1$-sensitivity $\Delta f$ preserves $(\varepsilon, 0)$-differential privacy, and **Theorem 3.16 (Basic Composition)** proves that sequentially releasing $k$ mechanisms that are each $(\varepsilon_i, \delta_i)$-DP is $(\sum_i \varepsilon_i, \sum_i \delta_i)$-DP (i.e., $(k\varepsilon, 0)$-DP for $k$ pure $\varepsilon$-DP Laplace queries).
