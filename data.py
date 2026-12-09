"""Fixed 3-class "checkerboard" dataset for the tuning challenge — do not modify.

Nine Gaussian blobs on a 3x3 grid. Each row and each column contains one blob
of every class, so no single straight line separates the classes: you need at
least one hidden layer.
"""
import numpy as np
import torch

# Class of the blob at each grid position (row by row).
GRID_LABELS = [
    [0, 1, 2],
    [1, 2, 0],
    [2, 0, 1],
]


def get_data(seed: int = 0):
    rng = np.random.default_rng(seed)
    per_blob = 100
    X_parts, y_parts = [], []
    for row in range(3):
        for col in range(3):
            centre = np.array([(col - 1) * 4.0, (row - 1) * 4.0])
            X_parts.append(rng.normal(loc=centre, scale=0.9, size=(per_blob, 2)))
            y_parts.append(np.full(per_blob, GRID_LABELS[row][col]))
    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    X = (X - X.mean(axis=0)) / X.std(axis=0)  # standardise both features

    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]
    n_test = len(X) // 4  # 25% held out
    X_test, y_test = X[:n_test], y[:n_test]
    X_train, y_train = X[n_test:], y[n_test:]
    return (
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long),
    )
