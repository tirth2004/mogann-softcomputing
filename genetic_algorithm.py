"""
genetic_algorithm.py
Multi-Objective Genetic Algorithm using NSGA-II style Pareto selection.

Population  : list of chromosomes
Objectives  : (obj1=1-minority_F1, obj2=log10(params))  — both minimized
Selection   : Non-dominated sorting + crowding distance (NSGA-II)
Crossover   : Uniform crossover on chromosome keys
Mutation    : Random gene replacement from search space
"""

import numpy as np
from copy import deepcopy
from typing import Callable

from model import SEARCH_SPACE, random_chromosome, chromosome_to_str


# ─────────────────────────────────────────────────────────────────────────────
# Pareto / NSGA-II utilities
# ─────────────────────────────────────────────────────────────────────────────

def dominates(a: tuple, b: tuple) -> bool:
    """Returns True if solution `a` dominates solution `b` (both objectives minimized)."""
    return all(ai <= bi for ai, bi in zip(a, b)) and any(ai < bi for ai, bi in zip(a, b))


def non_dominated_sort(objectives: list[tuple]) -> list[list[int]]:
    """
    Fast non-dominated sort.
    Returns a list of fronts; each front is a list of indices into `objectives`.
    Front 0 = Pareto-optimal set.
    """
    n = len(objectives)
    domination_count = [0] * n          # how many solutions dominate i
    dominated_by     = [[] for _ in range(n)]  # solutions i dominates
    fronts           = [[]]

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if dominates(objectives[i], objectives[j]):
                dominated_by[i].append(j)
            elif dominates(objectives[j], objectives[i]):
                domination_count[i] += 1
        if domination_count[i] == 0:
            fronts[0].append(i)

    current_front = 0
    while fronts[current_front]:
        next_front = []
        for i in fronts[current_front]:
            for j in dominated_by[i]:
                domination_count[j] -= 1
                if domination_count[j] == 0:
                    next_front.append(j)
        current_front += 1
        fronts.append(next_front)

    return [f for f in fronts if f]   # remove empty last front


def crowding_distance(objectives: list[tuple], front: list[int]) -> dict[int, float]:
    """
    Computes crowding distance for individuals in a front.
    Higher = more isolated (preferred to maintain diversity).
    """
    distances = {i: 0.0 for i in front}
    n_obj = len(objectives[0])

    for m in range(n_obj):
        sorted_front = sorted(front, key=lambda i: objectives[i][m])
        obj_min = objectives[sorted_front[0]][m]
        obj_max = objectives[sorted_front[-1]][m]
        obj_range = obj_max - obj_min if obj_max != obj_min else 1e-9

        distances[sorted_front[0]]  = float('inf')
        distances[sorted_front[-1]] = float('inf')

        for k in range(1, len(sorted_front) - 1):
            distances[sorted_front[k]] += (
                (objectives[sorted_front[k+1]][m] - objectives[sorted_front[k-1]][m])
                / obj_range
            )
    return distances


# ─────────────────────────────────────────────────────────────────────────────
# Genetic operators
# ─────────────────────────────────────────────────────────────────────────────

def crossover(parent1: dict, parent2: dict, rng: np.random.Generator) -> tuple[dict, dict]:
    """Uniform crossover: each gene is independently swapped with p=0.5."""
    child1, child2 = deepcopy(parent1), deepcopy(parent2)
    for key in SEARCH_SPACE:
        if rng.random() < 0.5:
            child1[key], child2[key] = child2[key], child1[key]
    return child1, child2


def mutate(chromosome: dict, rng: np.random.Generator, mutation_rate: float = 0.2) -> dict:
    """Each gene mutates independently with probability `mutation_rate`."""
    child = deepcopy(chromosome)
    for key, values in SEARCH_SPACE.items():
        if rng.random() < mutation_rate:
            child[key] = rng.choice(values).item()
    return child


def tournament_select(population: list, objectives: list[tuple],
                       rng: np.random.Generator, k: int = 3) -> dict:
    """
    Binary tournament selection based on Pareto rank and crowding distance.
    Selects the best among k randomly chosen individuals.
    """
    fronts = non_dominated_sort(objectives)
    rank   = {}
    for r, front in enumerate(fronts):
        for idx in front:
            rank[idx] = r

    all_distances: dict[int, float] = {}
    for front in fronts:
        d = crowding_distance(objectives, front)
        all_distances.update(d)

    candidates = rng.choice(len(population), size=k, replace=False)

    def crowded_compare(a, b):
        if rank[a] < rank[b]:
            return a
        elif rank[b] < rank[a]:
            return b
        else:
            return a if all_distances.get(a, 0) > all_distances.get(b, 0) else b

    best = candidates[0]
    for c in candidates[1:]:
        best = crowded_compare(best, c)

    return deepcopy(population[best])


# ─────────────────────────────────────────────────────────────────────────────
# Main MOGA loop
# ─────────────────────────────────────────────────────────────────────────────

def run_moga(
    fitness_fn: Callable[[dict], tuple[float, float]],
    pop_size:   int = 20,
    n_gen:      int = 15,
    mutation_rate: float = 0.2,
    seed:       int = 42,
    verbose:    bool = True
) -> tuple[list[dict], list[tuple], list[dict]]:
    """
    Runs the Multi-Objective Genetic Algorithm.

    Args:
        fitness_fn    : function(chromosome) -> (obj1, obj2)
        pop_size      : number of individuals per generation
        n_gen         : number of generations
        mutation_rate : per-gene mutation probability
        seed          : RNG seed for reproducibility
        verbose       : print generation summaries

    Returns:
        pareto_front_chromosomes : list of Pareto-optimal chromosomes
        pareto_front_objectives  : corresponding (obj1, obj2) tuples
        history                  : per-generation stats for plotting
    """
    rng = np.random.default_rng(seed)
    history = []

    # ── Initialize population ────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  MOGA  |  pop={pop_size}  gens={n_gen}  mut={mutation_rate}")
    print(f"{'='*60}")
    print("Initializing population...")

    population  = [random_chromosome(rng) for _ in range(pop_size)]
    objectives  = [fitness_fn(c) for c in population]

    if verbose:
        _print_gen_summary(0, objectives)

    # ── Evolution loop ───────────────────────────────────────────────────
    for gen in range(1, n_gen + 1):
        # Generate offspring
        offspring     = []
        off_objectives = []

        while len(offspring) < pop_size:
            p1 = tournament_select(population, objectives, rng)
            p2 = tournament_select(population, objectives, rng)
            c1, c2 = crossover(p1, p2, rng)
            c1 = mutate(c1, rng, mutation_rate)
            c2 = mutate(c2, rng, mutation_rate)

            for child in [c1, c2]:
                if len(offspring) < pop_size:
                    obj = fitness_fn(child)
                    offspring.append(child)
                    off_objectives.append(obj)

        # Combine parent + offspring pool (NSGA-II elitism)
        combined_pop = population + offspring
        combined_obj = objectives + off_objectives

        # Non-dominated sort → select top pop_size individuals
        fronts = non_dominated_sort(combined_obj)
        new_population = []
        new_objectives = []

        for front in fronts:
            if len(new_population) + len(front) <= pop_size:
                for idx in front:
                    new_population.append(combined_pop[idx])
                    new_objectives.append(combined_obj[idx])
            else:
                # Fill remaining slots using crowding distance
                remaining = pop_size - len(new_population)
                distances = crowding_distance(combined_obj, front)
                sorted_front = sorted(front, key=lambda i: distances[i], reverse=True)
                for idx in sorted_front[:remaining]:
                    new_population.append(combined_pop[idx])
                    new_objectives.append(combined_obj[idx])
                break

        population = new_population
        objectives = new_objectives

        # Log history
        pareto_indices = non_dominated_sort(objectives)[0]
        gen_stats = {
            'generation':    gen,
            'pareto_size':   len(pareto_indices),
            'best_f1':       1 - min(objectives[i][0] for i in pareto_indices),
            'best_params':   10 ** min(objectives[i][1] for i in pareto_indices),
        }
        history.append(gen_stats)

        if verbose:
            _print_gen_summary(gen, objectives)

    # ── Extract final Pareto front ────────────────────────────────────────
    final_fronts   = non_dominated_sort(objectives)
    pareto_indices = final_fronts[0]

    pareto_chromosomes = [population[i]  for i in pareto_indices]
    pareto_objectives  = [objectives[i]  for i in pareto_indices]

    print(f"\n✓ MOGA complete. Pareto front size: {len(pareto_indices)}")
    return pareto_chromosomes, pareto_objectives, history


def _print_gen_summary(gen: int, objectives: list[tuple]):
    best_f1     = 1 - min(o[0] for o in objectives)
    avg_f1      = 1 - np.mean([o[0] for o in objectives])
    best_params = int(10 ** min(o[1] for o in objectives))
    label = "Init" if gen == 0 else f"Gen {gen:>3}"
    print(f"  [{label}]  best_F1={best_f1:.4f}  avg_F1={avg_f1:.4f}  "
          f"min_params={best_params:,}")


def select_from_pareto(
    pareto_chromosomes: list[dict],
    pareto_objectives:  list[tuple],
    strategy: str = 'balanced'
) -> dict:
    """
    Picks one chromosome from the Pareto front.

    strategy options:
        'best_f1'       : maximise minority F1 regardless of complexity
        'lightest'      : minimise parameter count regardless of F1
        'balanced'      : best F1 among models whose param count is in the
                          lower 50% of the Pareto front (good default)
    """
    if strategy == 'best_f1':
        idx = int(np.argmin([o[0] for o in pareto_objectives]))

    elif strategy == 'lightest':
        idx = int(np.argmin([o[1] for o in pareto_objectives]))

    elif strategy == 'balanced':
        param_vals = [o[1] for o in pareto_objectives]
        threshold  = np.median(param_vals)
        candidates = [i for i, o in enumerate(pareto_objectives) if o[1] <= threshold]
        if not candidates:
            candidates = list(range(len(pareto_objectives)))
        idx = candidates[int(np.argmin([pareto_objectives[i][0] for i in candidates]))]

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    chosen = pareto_chromosomes[idx]
    print(f"\n[Selection strategy='{strategy}']")
    print(f"  Chromosome : {chromosome_to_str(chosen)}")
    print(f"  Objectives : F1={1-pareto_objectives[idx][0]:.4f}, "
          f"params≈{int(10**pareto_objectives[idx][1]):,}")
    return chosen
