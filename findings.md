# HFPO Findings & Synthesis

## Current Understanding
HFPO differentiates itself from EvoPrompt (ICLR 2024) along four genuine axes:
1. **Heterogeneous federation:** Optimizes a single prompt via a `FitnessVector` across distinct clinical QA distributions (MedQA, PubMedQA, MedMCQA) rather than a single centralized dataset.
2. **Fully local 4-bit LLM:** Uses one quantized local model for both task solving and evolutionary prompt generation (zero external API calls, unlike EvoPrompt's GPT-3.5/4 requirement).
3. **Privacy layer:** Supports modular local DP (Laplace) and pairwise-mask Secure Aggregation.
4. **Adaptive meta-mutation:** Maintains a pool of mutation strategies alongside lineage tracking, diversity metrics, and evaluation caching.

## Patterns and Insights
- **Existing Seed 51 trajectory (caveat: train split, 1 seed, n=100/hospital):**
  - Best fitness improved from `0.6867` (Gen 0) to `0.7300` (Gen 5), then plateaued through Gen 19.
  - Mean pairwise similarity rose steadily from `0.261` (Gen 0) → `0.577` (Gen 5) → `0.629` (Gen 20), showing diversity collapse after Gen 5.
  - 25 of 26 mutation strategies had negative average fitness delta; only 1 (`d9d13a4e`, n=3 uses) was positive (`+0.0167`). This strongly suggests mutation either hurts strong prompts or needs a better acceptance/selection mechanism (e.g., adaptive mutation rate or ablation against crossover-only).
- **PubMedQA class imbalance:** Answering engine report shows `0.7450` accuracy vs. `0.5839` Macro F1 on PubMedQA — reporting Accuracy alone hides majority-class bias.

## Lessons and Constraints
- **Never trust privacy docs without auditing metadata:** `EvaluationRecord.metadata` carried raw `predictions` and `dp_original_score`. Both must be stripped by default (and strictly never emitted when privacy is active).
- **Never evolve on test or report on train:** Enforce strict `dev` vs. `test` separation.
- **Keep `TASK_DESCRIPTION` accurate across all hospitals:** PubMedQA is yes/no/maybe biomedical abstract QA, not a licensing exam MCQ.
- **Always report Macro F1 alongside Accuracy** on PubMedQA and multi-class medical QA.
- **Match `SEED_MUTATION_STRATEGIES` and RNG seeds** between federated and ablation scripts.

## Open Questions
- **Gen 20 mystery SOLVED:** `population_checkpoint_020.json` contains the 2 evaluated elites from Gen 5/3 (`0.64/0.68/0.87` and `0.68/0.67/0.83`) plus 18 **un-evaluated** Gen 20 offspring (`fitness: None`). The convergence script treated `None` as `0.0`, producing the illusory `0.6952 -> 0.0728` drop.
- Does a prompt evolved on one hospital fail to transfer to the other two, validating heterogeneous federation?
- Does adaptive meta-mutation help once diversity collapse and negative-delta mutations are controlled?
- What cumulative DP `ε` preserves acceptable utility (both Accuracy and Macro F1)?
