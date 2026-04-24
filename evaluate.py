"""
evaluate.py
Fitness function + final test-set evaluation utilities.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import (
    f1_score, recall_score, balanced_accuracy_score,
    confusion_matrix, classification_report
)
import warnings
warnings.filterwarnings('ignore')

from model import build_model, count_parameters


def evaluate_chromosome(
    chromosome: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   np.ndarray,
    y_val:   np.ndarray,
    class_weights: dict,
    input_dim: int,
    verbose: int = 0
) -> tuple[float, float]:
    """
    Trains a model defined by `chromosome` and returns two objective values:

        obj1 = 1 - minority_F1   (minimize → maximize F1)
        obj2 = log10(param_count) (minimize → keep model small)

    Returns:
        (obj1, obj2) : tuple of floats
    """
    # Suppress TF output
    tf.get_logger().setLevel('ERROR')

    model = build_model(chromosome, input_dim, class_weights)
    param_count = count_parameters(model)

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=5, restore_best_weights=True, verbose=0
        )
    ]

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=chromosome['epochs'],
        batch_size=chromosome['batch_size'],
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=verbose
    )

    # Predict on validation set
    y_prob = model.predict(X_val, verbose=0).flatten()
    y_pred = (y_prob >= 0.5).astype(int)

    minority_f1 = f1_score(y_val, y_pred, pos_label=1, zero_division=0)

    obj1 = 1.0 - minority_f1                      # minimise
    obj2 = float(np.log10(max(param_count, 1)))    # minimise (log scale keeps values comparable)

    # Clean up GPU memory
    del model
    keras.backend.clear_session()

    return obj1, obj2


def final_evaluation(
    chromosome: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   np.ndarray,
    y_val:   np.ndarray,
    X_test:  np.ndarray,
    y_test:  np.ndarray,
    class_weights: dict,
    input_dim: int
) -> dict:
    """
    Retrains the selected Pareto-optimal chromosome on train+val
    and evaluates on the held-out test set.
    """
    tf.get_logger().setLevel('ERROR')

    X_full = np.concatenate([X_train, X_val], axis=0)
    y_full = np.concatenate([y_train, y_val], axis=0)

    model = build_model(chromosome, input_dim, class_weights)

    model.fit(
        X_full, y_full,
        epochs=chromosome['epochs'],
        batch_size=chromosome['batch_size'],
        class_weight=class_weights,
        verbose=0
    )

    y_prob = model.predict(X_test, verbose=0).flatten()
    y_pred = (y_prob >= 0.5).astype(int)

    results = {
        'macro_f1':          f1_score(y_test, y_pred, average='macro',   zero_division=0),
        'minority_f1':       f1_score(y_test, y_pred, pos_label=1,       zero_division=0),
        'minority_recall':   recall_score(y_test, y_pred, pos_label=1,   zero_division=0),
        'balanced_accuracy': balanced_accuracy_score(y_test, y_pred),
        'confusion_matrix':  confusion_matrix(y_test, y_pred),
        'param_count':       count_parameters(model),
        'y_pred':            y_pred,
        'y_prob':            y_prob,
        'y_test':            y_test,
        'report':            classification_report(y_test, y_pred,
                                 target_names=['Healthy', 'Diseased'],
                                 zero_division=0)
    }

    del model
    keras.backend.clear_session()

    return results
