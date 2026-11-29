"""Fixed Digits split shared by the comparison workloads."""
from __future__ import annotations

import numpy as np

from .fingerprint import fingerprint

HOLDOUT_FRACTION = 0.25
SPLIT_SEED = 2026


def load_split():
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    inputs, labels = load_digits(return_X_y=True)
    train, held_out = train_test_split(
        np.arange(len(labels)), test_size=HOLDOUT_FRACTION,
        random_state=SPLIT_SEED, stratify=labels,
    )
    return inputs, labels, train, held_out


def split_fingerprint(inputs, labels, train, held_out):
    return fingerprint({
        "inputs": inputs, "labels": labels, "train_rows": train, "held_out_rows": held_out,
    })
