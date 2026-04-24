"""
visualize.py
All plotting utilities for the MOGA project.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import roc_curve, auc
import os

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

plt.rcParams.update({
    'figure.facecolor': '#0f0f1a',
    'axes.facecolor':   '#161625',
    'axes.edgecolor':   '#3a3a5c',
    'axes.labelcolor':  '#c8c8e8',
    'xtick.color':      '#c8c8e8',
    'ytick.color':      '#c8c8e8',
    'text.color':       '#e8e8ff',
    'grid.color':       '#2a2a42',
    'grid.linestyle':   '--',
    'grid.alpha':       0.5,
    'font.family':      'monospace',
    'figure.dpi':       120,
})

ACCENT1 = '#7b68ee'   # medium slate blue  — F1 / performance axis
ACCENT2 = '#ff6b9d'   # hot pink           — complexity axis
GOLD    = '#ffd700'
WHITE   = '#e8e8ff'


# ─────────────────────────────────────────────────────────────────────────────

def plot_pareto_front(pareto_objectives: list[tuple], all_objectives: list[tuple],
                      save: bool = True):
    """Scatter plot: all evaluated solutions + Pareto front highlighted."""
    fig, ax = plt.subplots(figsize=(9, 6))

    # All solutions
    x_all = [1 - o[0] for o in all_objectives]
    y_all = [10 ** o[1] for o in all_objectives]
    ax.scatter(x_all, y_all, c='#3a3a6c', s=40, alpha=0.6, label='All solutions', zorder=2)

    # Pareto front
    x_p = [1 - o[0] for o in pareto_objectives]
    y_p = [10 ** o[1] for o in pareto_objectives]

    # Sort by F1 for line
    order = np.argsort(x_p)
    ax.plot(np.array(x_p)[order], np.array(y_p)[order],
            color=ACCENT1, linewidth=1.5, linestyle='--', alpha=0.7, zorder=3)
    ax.scatter(x_p, y_p, c=GOLD, s=90, edgecolors=ACCENT2, linewidths=1.5,
               label='Pareto front', zorder=4)

    ax.set_xlabel('Minority Class F1-Score  →  higher is better', fontsize=11)
    ax.set_ylabel('Parameter Count  →  lower is better', fontsize=11)
    ax.set_yscale('log')
    ax.set_title('Pareto Front: F1-Score vs Model Complexity', fontsize=13, pad=12)
    ax.legend(framealpha=0.3)
    ax.grid(True)

    plt.tight_layout()
    if save:
        plt.savefig(f"{RESULTS_DIR}/pareto_front.png", bbox_inches='tight')
    plt.show()
    print(f"[Plot saved] {RESULTS_DIR}/pareto_front.png")


def plot_evolution(history: list[dict], save: bool = True):
    """Line chart showing best F1 and Pareto front size per generation."""
    gens   = [h['generation'] for h in history]
    f1s    = [h['best_f1']    for h in history]
    psizes = [h['pareto_size'] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(gens, f1s, color=ACCENT1, linewidth=2.5, marker='o', markersize=5)
    ax1.fill_between(gens, f1s, alpha=0.15, color=ACCENT1)
    ax1.set_xlabel('Generation', fontsize=11)
    ax1.set_ylabel('Best Minority F1', fontsize=11)
    ax1.set_title('F1-Score Evolution', fontsize=12)
    ax1.grid(True)

    ax2.bar(gens, psizes, color=ACCENT2, alpha=0.8, width=0.7)
    ax2.set_xlabel('Generation', fontsize=11)
    ax2.set_ylabel('Pareto Front Size', fontsize=11)
    ax2.set_title('Pareto Front Size per Generation', fontsize=12)
    ax2.grid(True, axis='y')

    plt.suptitle('MOGA Evolution Progress', fontsize=14, y=1.02)
    plt.tight_layout()
    if save:
        plt.savefig(f"{RESULTS_DIR}/evolution.png", bbox_inches='tight')
    plt.show()
    print(f"[Plot saved] {RESULTS_DIR}/evolution.png")


def plot_confusion_matrix(cm: np.ndarray, save: bool = True):
    """Heatmap of the confusion matrix."""
    fig, ax = plt.subplots(figsize=(6, 5))

    sns.heatmap(
        cm, annot=True, fmt='d', cmap='YlOrRd',
        xticklabels=['Healthy', 'Diseased'],
        yticklabels=['Healthy', 'Diseased'],
        linewidths=1, linecolor='#0f0f1a',
        ax=ax, cbar=False,
        annot_kws={'size': 16, 'weight': 'bold', 'color': WHITE}
    )
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('Actual',    fontsize=12)
    ax.set_title('Confusion Matrix (Test Set)', fontsize=13, pad=12)

    plt.tight_layout()
    if save:
        plt.savefig(f"{RESULTS_DIR}/confusion_matrix.png", bbox_inches='tight')
    plt.show()
    print(f"[Plot saved] {RESULTS_DIR}/confusion_matrix.png")


def plot_roc_curve(y_test: np.ndarray, y_prob: np.ndarray, save: bool = True):
    """ROC curve with AUC."""
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color=ACCENT1, lw=2.5, label=f'ROC (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], color='#555577', lw=1.5, linestyle='--', label='Random classifier')
    ax.fill_between(fpr, tpr, alpha=0.1, color=ACCENT1)

    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate',  fontsize=12)
    ax.set_title('ROC Curve – Minority Class Detection', fontsize=13, pad=12)
    ax.legend(loc='lower right', framealpha=0.3)
    ax.grid(True)

    plt.tight_layout()
    if save:
        plt.savefig(f"{RESULTS_DIR}/roc_curve.png", bbox_inches='tight')
    plt.show()
    print(f"[Plot saved] {RESULTS_DIR}/roc_curve.png")


def plot_metrics_summary(results: dict, save: bool = True):
    """Horizontal bar chart of key test metrics."""
    metrics = {
        'Macro F1':          results['macro_f1'],
        'Minority F1':       results['minority_f1'],
        'Minority Recall':   results['minority_recall'],
        'Balanced Accuracy': results['balanced_accuracy'],
    }

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = [ACCENT1, GOLD, ACCENT2, '#66cdaa']
    bars = ax.barh(list(metrics.keys()), list(metrics.values()),
                   color=colors, height=0.55, edgecolor='#0f0f1a')

    for bar, val in zip(bars, metrics.values()):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f'{val:.4f}', va='center', fontsize=11, color=WHITE)

    ax.set_xlim(0, 1.15)
    ax.set_xlabel('Score', fontsize=11)
    ax.set_title(f'Test Set Metrics  |  Params: {results["param_count"]:,}', fontsize=13, pad=12)
    ax.grid(True, axis='x')
    ax.axvline(0.5, color='#555577', linestyle='--', linewidth=1, alpha=0.7)

    plt.tight_layout()
    if save:
        plt.savefig(f"{RESULTS_DIR}/metrics_summary.png", bbox_inches='tight')
    plt.show()
    print(f"[Plot saved] {RESULTS_DIR}/metrics_summary.png")
