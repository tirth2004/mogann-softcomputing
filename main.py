"""
main.py
Entry point for the MOGA Neural Network Optimization project.

Usage:
    python main.py --data path/to/hcvdat0.csv

Dataset download:
    https://archive.ics.uci.edu/dataset/571/hcv+data
    File is usually named: hcvdat0.csv
"""

import argparse
import json
import numpy as np
import os

from preprocessing    import load_and_preprocess
from model            import chromosome_to_str
from evaluate         import evaluate_chromosome, final_evaluation
from genetic_algorithm import run_moga, select_from_pareto
from visualize        import (
    plot_pareto_front,
    plot_evolution,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_metrics_summary
)

os.makedirs("results", exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description="MOGA Neural Network Optimizer")
    parser.add_argument('--data',          type=str,   required=True,
                        help='Path to hcvdat0.csv')
    parser.add_argument('--pop_size',      type=int,   default=20,
                        help='GA population size (default: 20)')
    parser.add_argument('--n_gen',         type=int,   default=15,
                        help='Number of generations (default: 15)')
    parser.add_argument('--mutation_rate', type=float, default=0.20,
                        help='Per-gene mutation probability (default: 0.20)')
    parser.add_argument('--strategy',      type=str,   default='balanced',
                        choices=['best_f1', 'lightest', 'balanced'],
                        help='Pareto selection strategy (default: balanced)')
    parser.add_argument('--seed',          type=int,   default=42)
    args = parser.parse_args()

    # ── 1. Preprocessing ──────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 1 — Data Preprocessing")
    print("="*60)

    (X_train, X_val, X_test,
     y_train, y_val, y_test,
     class_weights, input_dim) = load_and_preprocess(args.data, random_state=args.seed)

    # ── 2. Define fitness function (closure over data) ─────────────────────
    all_evaluated_objectives = []  # track every evaluation for plotting

    def fitness_fn(chromosome: dict) -> tuple[float, float]:
        obj = evaluate_chromosome(
            chromosome, X_train, y_train, X_val, y_val,
            class_weights, input_dim, verbose=0
        )
        all_evaluated_objectives.append(obj)
        return obj

    # ── 3. Run MOGA ────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 2 — Running Multi-Objective Genetic Algorithm")
    print("="*60)

    pareto_chromosomes, pareto_objectives, history = run_moga(
        fitness_fn    = fitness_fn,
        pop_size      = args.pop_size,
        n_gen         = args.n_gen,
        mutation_rate = args.mutation_rate,
        seed          = args.seed,
        verbose       = True
    )

    # ── 4. Show Pareto front ───────────────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 3 — Pareto Front Summary")
    print("="*60)
    print(f"\n{'#':>3}  {'F1':>7}  {'Params':>10}  Chromosome")
    print("-" * 70)
    for i, (c, o) in enumerate(zip(pareto_chromosomes, pareto_objectives)):
        print(f"{i+1:>3}  {1-o[0]:>7.4f}  {int(10**o[1]):>10,}  {chromosome_to_str(c)}")

    # ── 5. Select best chromosome from Pareto front ───────────────────────
    print("\n" + "="*60)
    print("  STEP 4 — Selecting Final Model")
    print("="*60)

    chosen = select_from_pareto(pareto_chromosomes, pareto_objectives, strategy=args.strategy)

    # ── 6. Final evaluation on test set ───────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 5 — Final Test Set Evaluation")
    print("="*60)

    results = final_evaluation(
        chosen, X_train, y_train, X_val, y_val, X_test, y_test,
        class_weights, input_dim
    )

    print(f"\n  Macro F1          : {results['macro_f1']:.4f}")
    print(f"  Minority F1       : {results['minority_f1']:.4f}")
    print(f"  Minority Recall   : {results['minority_recall']:.4f}")
    print(f"  Balanced Accuracy : {results['balanced_accuracy']:.4f}")
    print(f"  Parameter Count   : {results['param_count']:,}")
    print(f"\n{results['report']}")

    # ── 7. Plots ───────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  STEP 6 — Generating Plots")
    print("="*60)

    plot_pareto_front(pareto_objectives, all_evaluated_objectives)
    plot_evolution(history)
    plot_confusion_matrix(results['confusion_matrix'])
    plot_roc_curve(results['y_test'], results['y_prob'])
    plot_metrics_summary(results)

    # ── 8. Save results ────────────────────────────────────────────────────
    summary = {
        'chosen_chromosome':  chosen,
        'test_macro_f1':      results['macro_f1'],
        'test_minority_f1':   results['minority_f1'],
        'test_recall':        results['minority_recall'],
        'test_balanced_acc':  results['balanced_accuracy'],
        'param_count':        results['param_count'],
        'pareto_front_size':  len(pareto_chromosomes),
        'generations':        args.n_gen,
        'pop_size':           args.pop_size,
    }
    with open("results/summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n✅ All results saved to results/")
    print("="*60)


if __name__ == "__main__":
    main()
