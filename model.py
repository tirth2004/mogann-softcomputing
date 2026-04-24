"""
model.py
Builds a Keras MLP from a GA chromosome dictionary.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers


def build_model(chromosome: dict, input_dim: int, class_weights: dict) -> keras.Model:
    """
    Constructs and compiles a feedforward MLP based on the chromosome.

    Chromosome keys:
        num_layers   : int   — number of hidden layers (1–4)
        neurons      : int   — neurons per hidden layer (from allowed list)
        dropout      : float — dropout rate (0.0 – 0.5)
        learning_rate: float — Adam learning rate
        batch_size   : int   — (used externally during training)
        epochs       : int   — (used externally during training)
    """
    model = keras.Sequential(name="MLP")

    model.add(layers.Input(shape=(input_dim,)))

    for i in range(chromosome['num_layers']):
        model.add(layers.Dense(
            chromosome['neurons'],
            activation='relu',
            kernel_regularizer=regularizers.l2(1e-4),
            name=f"hidden_{i+1}"
        ))
        if chromosome['dropout'] > 0.0:
            model.add(layers.Dropout(chromosome['dropout'], name=f"dropout_{i+1}"))

    model.add(layers.Dense(1, activation='sigmoid', name="output"))

    # Class-weight-aware loss via pos_weight proxy
    # We use standard binary_crossentropy; class weights are passed during fit()
    optimizer = keras.optimizers.Adam(learning_rate=chromosome['learning_rate'])

    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=[
            keras.metrics.AUC(name='auc'),
            keras.metrics.Recall(name='recall')
        ]
    )
    return model


def count_parameters(model: keras.Model) -> int:
    """Returns total number of trainable parameters."""
    return int(np.sum([np.prod(v.shape) for v in model.trainable_variables]))


# ── Chromosome search space ───────────────────────────────────────────────────

SEARCH_SPACE = {
    'num_layers':    [1, 2, 3, 4],
    'neurons':       [16, 32, 64, 128, 256],
    'dropout':       [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
    'learning_rate': [1e-4, 5e-4, 1e-3, 5e-3, 1e-2],
    'batch_size':    [16, 32, 64],
    'epochs':        [20, 30, 50]
}


def random_chromosome(rng: np.random.Generator) -> dict:
    """Samples a random chromosome from the search space."""
    return {key: rng.choice(values).item() for key, values in SEARCH_SPACE.items()}


def chromosome_to_str(c: dict) -> str:
    return (f"layers={c['num_layers']} neurons={c['neurons']} "
            f"dropout={c['dropout']} lr={c['learning_rate']:.0e} "
            f"bs={c['batch_size']} ep={c['epochs']}")
