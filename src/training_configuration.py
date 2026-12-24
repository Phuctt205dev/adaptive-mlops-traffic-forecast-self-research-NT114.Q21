"""Shared holdout sizing, seeding and defaults of the trainings."""
import math
import random

# LSTM and GRU (experiment E11). One epoch reads every training day once.
NEURAL_EPOCHS = 40
NEURAL_BATCH_DAYS = 32


def final_test_size(total_rows, ratio=0.15):
    if not math.isfinite(ratio) or not 0 < ratio < 0.5:
        raise ValueError("final_test_ratio must be greater than 0 and less than 0.5.")
    size = max(1, int(round(total_rows * ratio)))
    if total_rows - size <= 1:
        raise ValueError("The training window is too short for development and final test data.")
    return size


def seed_global_generators(random_state):
    """Seed Python's and NumPy's global generators at a training entry point.

    Estimators still receive ``random_state`` explicitly; this only covers code
    that draws from the global generators. TensorFlow is seeded per fit by
    ``src.neural_utils.configure_reproducibility``, so TensorFlow is not
    imported here and tree-only jobs stay light.
    """
    import numpy as np

    seed = int(random_state)
    random.seed(seed)
    np.random.seed(seed)
    return seed
