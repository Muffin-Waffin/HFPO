"""Executable entry point for one complete HFPO evolutionary optimization
experiment.

Running ``python -m experiments.run_evolution`` loads the reasoning LLM
and the medical datasets, constructs the full HFPO dependency graph
(hospitals, federated server, prompt generator, tournament selector,
elitism, output manager), builds the generation-0 population from
``src.core.seed_prompts.SEED_PROMPTS``, constructs an ``EvolutionEngine``,
and runs it to completion.

This module contains no genetic algorithm logic, no evaluation logic, no
aggregation logic, and no fitness computation of its own; every one of
those responsibilities is delegated to the existing HFPO components. Its
only original code is the small amount of "driver" glue that the rest of
the codebase does not already provide:

    * ``_QwenReasoningLLM``, an adapter satisfying the ``ReasoningLLM``
      protocol on top of the raw ``(model, tokenizer)`` pair returned by
      ``src.llms.loader.load_model()``.
    * ``_build_seed_population()``, which converts
      ``SEED_PROMPTS`` into generation-0 ``PromptCandidate`` objects.

Experiment-level settings that are not present in ``configs/config.py``
(the target datasets, elite count, evaluation-cache version, output
directory, and task description) are defined as module-level constants
below rather than by editing ``configs/config.py``.
"""

from __future__ import annotations

import argparse
import uuid
from pathlib import Path
from typing import Any

from configs import config
from src.core.lineage_tracker import LineageTracker
from src.core.evaluation_cache import EvaluationCache
from src.core.population import Population
from src.core.prompt_candidate import PromptCandidate
from src.core.mutation_prompt_candidate import MutationPromptCandidate
from src.core.mutation_prompt_manager import MutationPromptManager
from src.core.seed_prompts import SEED_PROMPTS
from src.data.loader import load_dataset
from src.evaluation.qwen_evaluator import QwenEvaluator
from src.evolution.elitism import Elitism
from src.evolution.evolution_engine import EvolutionEngine
from src.evolution.output_manager import OutputManager
from src.evolution.prompt_generator.cleaner import PromptCleaner
from src.evolution.prompt_generator.generator import PromptGenerator
from src.evolution.prompt_generator.templates import PromptTemplateBuilder
from src.evolution.prompt_generator.validator import PromptValidator
from src.evolution.tournament_selector import TournamentSelector
from src.federated.aggregator import Aggregator
from src.federated.federated_server import FederatedServer
from src.federated.hospital_client import HospitalClient
from src.federated.privacy import create_privacy_mechanism, create_secure_agg_coordinator
from src.llms.loader import load_model
from src.evolution.prompt_generator.candidate_parser import CandidateParser
from src.evolution.prompt_generator.similarity_selector import (
    PromptSimilaritySelector,
)
cleaner = PromptCleaner()
validator = PromptValidator()
import random


# ---------------------------------------------------------------------------
# Experiment-level configuration.
#
# configs/config.py defines model and GA hyperparameters (DEFAULT_MODEL,
# MAX_NEW_TOKENS, TEMPERATURE, GA_POPULATION_SIZE, GA_GENERATIONS,
# GA_TOURNAMENT_SIZE). It does not define which datasets back each
# hospital, how many hospitals participate, the elite count, the
# evaluation-cache version label, the output directory, a fixed
# tournament-selection random seed, or the task description handed to
# every PromptGenerationRequest -- those are experiment-run choices
# rather than model/GA hyperparameters, so they are defined here instead
# of by editing configs/config.py.
#
# HFPO simulates one hospital per available medical dataset
# (src.data.loader.load_dataset supports exactly "medqa", "medmcqa", and
# "pubmedqa"), which is what makes the federation heterogeneous: each
# hospital evaluates candidate prompts against a distinct question
# distribution rather than a shard of one shared dataset.
# ---------------------------------------------------------------------------
HOSPITAL_DATASET_NAMES: tuple[str, ...] = ("medqa", "pubmedqa", "medmcqa")
DATASET_SPLIT: str = config.DATASET_SPLIT
FEDERATION_DATASET_LABEL: str = "+".join(HOSPITAL_DATASET_NAMES)
ELITE_COUNT: int = config.ELITE_COUNT
EVALUATION_VERSION: str = "v1"
OUTPUT_DIRECTORY: str = "results/hfpo_run"
TOURNAMENT_RANDOM_SEED: int = config.RANDOM_SEED
TASK_DESCRIPTION: str = config.TASK_DESCRIPTION


# Seed mutation strategies (Generation 0) - (name, strategy) pairs
SEED_MUTATION_STRATEGIES: tuple[tuple[str, str], ...] = (
    ("Targeted Fix",
     "Preserve successful instructions. Modify only one aspect of the prompt that is likely responsible for poor performance."),
    ("Minimal Change",
     "Make the smallest meaningful change capable of improving the weakest objective."),
    ("Compression",
     "Compress redundant instructions while preserving behavior."),
    ("Reasoning Shift",
     "Explore a substantially different reasoning approach without changing the task."),
    ("Pattern Swap",
     "Replace one reasoning pattern with an alternative while preserving the prompt's strengths."),
    ("Clarity First",
     "Improve clarity and remove ambiguity before adding new instructions."),
    ("Reorder and Emphasize",
     "Preserve structure but experiment with instruction ordering and emphasis."),
    ("Assumption Challenge",
     "Identify assumptions made by the parent prompt and replace one with an alternative."),
)


class _QwenReasoningLLM:
    """Adapts a loaded Qwen model and tokenizer to the ReasoningLLM
    protocol.

    ``src.llms.loader.load_model()`` returns a raw ``(model, tokenizer)``
    pair; it does not itself expose a ``generate(prompt, temperature) ->
    str`` method, which is what ``PromptGenerator``'s ``ReasoningLLM``
    collaborator requires. This adapter performs exactly the
    tokenize/generate/decode steps needed to bridge the two, and nothing
    else: no prompt cleaning, no validation, no candidate construction.

    Attributes:
        _model: The loaded causal language model.
        _tokenizer: The tokenizer paired with ``_model``.
        _max_new_tokens: Maximum number of new tokens to generate per
            call.
    """

    __slots__ = ("_model", "_tokenizer", "_max_new_tokens")

    def __init__(self, model: Any, tokenizer: Any, max_new_tokens: int) -> None:
        """Initializes the adapter with a model, tokenizer, and generation
        length.

        Args:
            model: The loaded causal language model.
            tokenizer: The tokenizer paired with ``model``.
            max_new_tokens: Maximum number of new tokens to generate per
                call.
        """
        self._model = model
        self._tokenizer = tokenizer
        self._max_new_tokens = max_new_tokens

        print("=" * 80)
        print("HFPO Evolution")
        print("=" * 80)
        print(f"Model: {config.DEFAULT_MODEL}")
        print(f"Population Size: {config.GA_POPULATION_SIZE}")
        print(f"Generations: {config.GA_GENERATIONS}")
        print(f"Tournament Size: {config.GA_TOURNAMENT_SIZE}")
        print(f"Mutation Rate: {config.GA_MUTATION_RATE}")
        print(f"Crossover Rate: {config.GA_CROSSOVER_RATE}")
        if config.USE_ADAPTIVE_MUTATION:
            print(f"Adaptive Mutation: ENABLED (evolve every {config.MUTATION_EVOLUTION_INTERVAL} gens)")
        else:
            print("Adaptive Mutation: DISABLED (using fixed templates)")
        print("=" * 80)

    def generate(self, prompt: str, temperature: float) -> str:
        """Generates text from a single-turn chat-formatted prompt.

        Applies the tokenizer's chat template with
        ``enable_thinking=False`` to suppress Qwen3's reasoning-trace
        blocks, since ``PromptGenerator`` expects the raw output to
        already be the candidate prompt text rather than a
        ``<think>...</think>`` block.

        Args:
            prompt: The fully formatted instruction to present to the
                model.
            temperature: Sampling temperature. A value of 0 disables
                sampling.

        Returns:
            The newly generated text, decoded with special tokens
            removed.
        """
        messages = [{"role": "user", "content": prompt}]
        chat_text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self._tokenizer(chat_text, return_tensors="pt").to(
            self._model.device
        )

        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": self._max_new_tokens,
            "do_sample": temperature > 0,
        }
        if temperature > 0:
            generate_kwargs["temperature"] = temperature

        output_ids = self._model.generate(**inputs, **generate_kwargs)
        new_token_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        return self._tokenizer.decode(new_token_ids, skip_special_tokens=True)


def _build_seed_population(max_population_size: int) -> Population:
    """Converts ``SEED_PROMPTS`` into the generation-0 Population.

    Each seed prompt becomes one generation-0 ``PromptCandidate`` with
    ``origin="seed"``, empty ``parent_ids``, empty ``ancestry_ids``, a
    freshly generated UUID, and ``fitness=None``.

    Args:
        max_population_size: The maximum population size to configure the
            resulting Population with.

    Returns:
        A new Population containing one PromptCandidate per entry in
        SEED_PROMPTS.
    """
    seed_candidates = [
        PromptCandidate(
            id=str(uuid.uuid4()),
            text=prompt_text,
            generation=0,
            parent_ids=[],
            ancestry_ids=[],
            origin="seed",
            fitness=None,
        )
        for prompt_text in SEED_PROMPTS
    ]

    return Population(
        prompts=seed_candidates[:max_population_size],
        generation=0,
        max_population_size=max_population_size,
    )


def _build_mutation_population() -> MutationPromptManager:
    """Builds the Generation-0 mutation prompt population from seed strategies.

    Returns:
        A MutationPromptManager containing one MutationPromptCandidate per
        seed strategy.
    """
    mutation_candidates = [
        MutationPromptCandidate(
            id=str(uuid.uuid4()),
            name=name,
            strategy=strategy,
            generation=0,
            parent_ids=[],
        )
        for name, strategy in SEED_MUTATION_STRATEGIES
    ]

    return MutationPromptManager(
        candidates=mutation_candidates,
        tournament_size=config.MUTATION_TOURNAMENT_SIZE,
        elite_count=config.MUTATION_ELITE_COUNT,
        min_children_before_evolution=config.MIN_CHILDREN_FOR_RANKING,
        random_seed=config.RANDOM_SEED,
    )


def _topological_sort_candidates(candidates: list[PromptCandidate]) -> list[PromptCandidate]:
    """Sort candidates so parents come before children."""
    id_to_candidate = {c.id: c for c in candidates}
    visited = set()
    temp = set()
    result = []

    def visit(candidate_id: str):
        if candidate_id in temp:
            # Cycle detected, but shouldn't happen in valid lineage
            return
        if candidate_id in visited:
            return
        temp.add(candidate_id)
        candidate = id_to_candidate.get(candidate_id)
        if candidate:
            for parent_id in candidate.parent_ids:
                if parent_id in id_to_candidate:
                    visit(parent_id)
        temp.remove(candidate_id)
        visited.add(candidate_id)
        result.append(id_to_candidate[candidate_id])

    for candidate in candidates:
        visit(candidate.id)

    return result


def main() -> None:
    """Runs one complete HFPO evolutionary optimization experiment."""
    parser = argparse.ArgumentParser(
        description="HFPO Evolutionary Prompt Optimization"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest checkpoint instead of starting fresh.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=OUTPUT_DIRECTORY,
        help="Output directory for this run (defaults to results/hfpo_run).",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=config.GA_GENERATIONS,
        help="Number of generations to evolve (defaults to config.GA_GENERATIONS).",
    )
    parser.add_argument(
        "--pop-size",
        type=int,
        default=config.GA_POPULATION_SIZE,
        help="Population size (defaults to config.GA_POPULATION_SIZE).",
    )
    parser.add_argument(
        "--subset-size",
        type=int,
        default=config.EVALUATION_SUBSET_SIZE,
        help="Evaluation samples per hospital (defaults to config.EVALUATION_SUBSET_SIZE).",
    )
    args = parser.parse_args()

    model, tokenizer = load_model()

    llm = _QwenReasoningLLM(
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=config.MAX_NEW_TOKENS,
    )

    # Create privacy mechanisms from config
    privacy_mode = getattr(config, "PRIVACY_MODE", "none")
    dp_epsilon = getattr(config, "DP_EPSILON", 1.0)
    dp_sensitivity = getattr(config, "DP_SENSITIVITY", None)
    secure_agg_seed = getattr(config, "SECURE_AGG_RANDOM_SEED", None)

    # Detect if mode includes secure_agg (reuse combined-mode logic)
    def _mode_includes_secure_agg(mode: str) -> bool:
        mode = mode.lower().strip().replace(" ", "")
        parts = []
        if "+" in mode or "," in mode:
            sep = "+" if "+" in mode else ","
            parts = [p.strip() for p in mode.split(sep) if p.strip()]
        else:
            parts = [mode]
        return any(p in ("secure_agg", "secure_aggregation", "secureagg", "sa") for p in parts)

    # Shared coordinator for secure_agg modes (created once per run)
    coordinator = None
    if _mode_includes_secure_agg(privacy_mode):
        coordinator = create_secure_agg_coordinator(
            HOSPITAL_DATASET_NAMES,
            random_seed=secure_agg_seed,
        )

    print(f"Privacy mode: {privacy_mode}")
    if privacy_mode == "dp":
        print(f"  DP epsilon: {dp_epsilon}, sensitivity: {dp_sensitivity or 'auto (1/subset_size)'}")
    elif _mode_includes_secure_agg(privacy_mode):
        print(f"  SecureAgg: enabled (coordinator shared across {len(HOSPITAL_DATASET_NAMES)} hospitals)")

    import random
    hospitals = []

    for dataset_name in HOSPITAL_DATASET_NAMES:
        dataset = load_dataset(dataset_name, split=DATASET_SPLIT)

        if len(dataset) > args.subset_size:
            random.seed(config.RANDOM_SEED)

            indices = random.sample(
                range(len(dataset)),
                args.subset_size,
            )

            if hasattr(dataset, "select"):
                dataset = dataset.select(indices)
            else:
                dataset = [dataset[i] for i in indices]

        print(f"{dataset_name}: using {len(dataset)} evaluation samples")

        # Per-hospital privacy mechanism (shares coordinator for secure_agg modes)
        hospital_privacy = create_privacy_mechanism(
            privacy_mode,
            epsilon=dp_epsilon,
            sensitivity=dp_sensitivity,
            random_seed=config.RANDOM_SEED,
            coordinator=coordinator,
            hospital_id=dataset_name,
        )

        hospitals.append(
            HospitalClient(
                hospital_id=dataset_name,
                dataset=dataset,
                evaluator=QwenEvaluator(
                    model=model,
                    tokenizer=tokenizer,
                    cot=config.USE_COT_EVAL,
                    max_new_tokens=config.MAX_NEW_TOKENS_COT if config.USE_COT_EVAL else config.MAX_NEW_TOKENS_EVAL,
                    enable_thinking=config.ENABLE_THINKING_COT if config.USE_COT_EVAL else False,
                ),
                privacy_mechanism=hospital_privacy,
                batch_size=config.EVAL_BATCH_SIZE,
            )
        )

    aggregator = Aggregator()
    evaluation_cache = EvaluationCache()
    lineage_tracker = LineageTracker()

    # Server-side privacy mechanism (shares coordinator for secure_agg modes)
    server_privacy = create_privacy_mechanism(
        privacy_mode,
        epsilon=dp_epsilon,
        sensitivity=dp_sensitivity,
        random_seed=secure_agg_seed,
        coordinator=coordinator,
        hospital_id=None,
    )

    federated_server = FederatedServer(
        hospitals=hospitals,
        aggregator=aggregator,
        evaluation_cache=evaluation_cache,
        lineage_tracker=lineage_tracker,
        model_name=config.DEFAULT_MODEL,
        dataset_name=FEDERATION_DATASET_LABEL,
        evaluation_version=EVALUATION_VERSION,
        privacy_mechanism=server_privacy,
        max_parallel_workers=1 if config.EVAL_BATCH_SIZE > 1 else None,
        diagnostics_path=Path(args.output_dir) / "parent_child_diagnostics.jsonl",
    )

    output_manager = OutputManager(output_directory=args.output_dir)

    start_generation = 0

    if args.resume:
        latest_gen = output_manager.find_latest_population_checkpoint()
        if latest_gen is None:
            print("No checkpoint found. Starting from scratch.")
        else:
            print(f"Found checkpoint for generation {latest_gen}.")
            
            # Load all available generations to get full lineage
            all_candidates = []
            for gen in range(latest_gen + 1):
                try:
                    gen_population = output_manager.load_population_checkpoint(gen)
                    all_candidates.extend(gen_population)
                except ValueError:
                    # Checkpoint doesn't exist for this generation (e.g., gen 0)
                    if gen == 0:
                        # Build seed population for generation 0
                        seed_population = _build_seed_population(config.GA_POPULATION_SIZE)
                        all_candidates.extend(seed_population)
                    else:
                        # Skip missing generations
                        pass
            
            print(f"Loaded {len(all_candidates)} candidates from generations 0 to {latest_gen}")
            
            population = output_manager.load_population_checkpoint(latest_gen)
            print(
                f"Current population: {len(population)} candidates, "
                f"generation {population.generation}"
            )

            # Check if evolution is already complete
            if latest_gen >= config.GA_GENERATIONS:
                print(f"Evolution already complete (ran {config.GA_GENERATIONS} generations, "
                      f"checkpoint at generation {latest_gen}). Printing final results.")
                
                # Sort all candidates topologically so parents are registered before children
                candidates_sorted = _topological_sort_candidates(all_candidates)
                for candidate in candidates_sorted:
                    lineage_tracker.register(candidate, allow_missing_parents=True)

                for candidate in population:
                    if candidate.fitness is not None:
                        evaluation_cache.set(
                            candidate.text,
                            config.DEFAULT_MODEL,
                            FEDERATION_DATASET_LABEL,
                            EVALUATION_VERSION,
                            candidate.fitness,
                        )

                # Print final results and exit
                evaluated_candidates = [
                    candidate for candidate in population if candidate.fitness is not None
                ]

                print("HFPO evolutionary run complete.")
                print(f"Generations run: {config.GA_GENERATIONS}")
                print(f"Final population size: {len(population)}")

                if evaluated_candidates:
                    best_candidate = max(
                        evaluated_candidates,
                        key=lambda candidate: candidate.fitness.average(),
                    )
                    print(
                        "Best known candidate (an elite carried into the final "
                        f"population): {best_candidate.id}"
                    )
                    print(
                        f"Best known average fitness: {best_candidate.fitness.average():.4f}"
                    )
                    print("Best known prompt:")
                    print(best_candidate.text)
                else:
                    print(
                        "No evaluated candidates remain in the final population; see "
                        "per-generation snapshots and best-prompt reports under "
                        f"'{OUTPUT_DIRECTORY}' for the full evolutionary history."
                    )

                print(
                    "Full per-generation snapshots and best-prompt reports were "
                    f"written under '{OUTPUT_DIRECTORY}'."
                )
                return

            # Sort all candidates topologically so parents are registered before children
            candidates_sorted = _topological_sort_candidates(all_candidates)
            for candidate in candidates_sorted:
                lineage_tracker.register(candidate, allow_missing_parents=True)

            for candidate in population:
                if candidate.fitness is not None:
                    evaluation_cache.set(
                        candidate.text,
                        config.DEFAULT_MODEL,
                        FEDERATION_DATASET_LABEL,
                        EVALUATION_VERSION,
                        candidate.fitness,
                    )

            start_generation = population.generation
            print(f"Resuming from generation {start_generation + 1}.")
    else:
        population = _build_seed_population(args.pop_size)
        for candidate in population:
            lineage_tracker.register(candidate)

    # Build mutation prompt population (or None if adaptive mutation disabled)
    mutation_manager = None
    if config.USE_ADAPTIVE_MUTATION:
        mutation_manager = _build_mutation_population()
        print(f"Initialized mutation population with {len(mutation_manager.candidates)} strategies")

    template_builder = PromptTemplateBuilder(mutation_manager=mutation_manager)

    prompt_generator = PromptGenerator(
        llm=llm,
        template_builder=template_builder,
        candidate_parser=CandidateParser(),
        similarity_selector=PromptSimilaritySelector(),
        cleaner=cleaner,
        validator=validator,
        lineage_tracker=lineage_tracker,
    )

    tournament_selector = TournamentSelector(
        tournament_size=config.GA_TOURNAMENT_SIZE,
        ranking_strategy="average",
        random_seed=TOURNAMENT_RANDOM_SEED,
    )

    elitism = Elitism(
        elite_count=ELITE_COUNT,
        ranking_strategy="average",
    )

    engine = EvolutionEngine(
        population=population,
        federated_server=federated_server,
        tournament_selector=tournament_selector,
        elitism=elitism,
        prompt_generator=prompt_generator,
        output_manager=output_manager,
        num_generations=args.generations,
        task_description=TASK_DESCRIPTION,
        temperature=config.TEMPERATURE,
        mutation_rate=config.GA_MUTATION_RATE,
        crossover_rate=config.GA_CROSSOVER_RATE,
        start_generation=start_generation,
        mutation_manager=mutation_manager,
        mutation_evolution_interval=config.MUTATION_EVOLUTION_INTERVAL,
        min_children_for_evolution=config.MIN_CHILDREN_FOR_RANKING,
    )

    final_population = engine.run()

    evaluated_candidates = [
        candidate for candidate in final_population if candidate.fitness is not None
    ]

    print("HFPO evolutionary run complete.")
    print(f"Generations run: {config.GA_GENERATIONS}")
    print(f"Final population size: {len(final_population)}")

    if evaluated_candidates:
        best_candidate = max(
            evaluated_candidates,
            key=lambda candidate: candidate.fitness.average(),
        )
        print(
            "Best known candidate (an elite carried into the final "
            f"population): {best_candidate.id}"
        )
        print(
            f"Best known average fitness: {best_candidate.fitness.average():.4f}"
        )
        print("Best known prompt:")
        print(best_candidate.text)
    else:
        print(
            "No evaluated candidates remain in the final population; see "
            "per-generation snapshots and best-prompt reports under "
            f"'{OUTPUT_DIRECTORY}' for the full evolutionary history."
        )

    print(
        "Full per-generation snapshots and best-prompt reports were "
        f"written under '{OUTPUT_DIRECTORY}'."
    )


if __name__ == "__main__":
    main()