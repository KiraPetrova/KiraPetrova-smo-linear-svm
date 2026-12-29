"""Linear soft-margin SVM with a two-coordinate SMO update."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Model:
    weights: np.ndarray
    bias: float
    alpha: np.ndarray
    steps: int
    gap: float

    def predict(self, X):
        return np.where(np.asarray(X) @ self.weights + self.bias >= 0, 1, -1)


def fit(X, y, C=0.5, tol=1e-6, max_steps=200_000):
    """Fit a binary classifier. Rows are observations, labels must be -1 and +1."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or y.shape != (len(X),) or not np.isfinite(X).all():
        raise ValueError("Expected finite 2D features and one label per row")
    if set(y) != {-1, 1}:
        raise ValueError("Both classes (-1, +1) are required")
    if not (0 < C < np.inf and 0 < tol < np.inf and max_steps > 0):
        raise ValueError("C, tolerance and step limit must be positive")

    u = np.zeros(len(X))
    w = np.zeros(X.shape[1])
    pos = y > 0
    for step in range(max_steps + 1):
        g = X @ w - y
        # The two sets contain coordinates that can move in opposite directions.
        up = np.flatnonzero(np.where(pos, u < C, u > 0))
        down = np.flatnonzero(np.where(pos, u > 0, u < C))
        i = up[g[up].argmin()]
        j = down[g[down].argmax()]
        gap = g[j] - g[i]
        if gap <= tol:
            eps = min(1e-8, C / 4)
            free = (u > eps) & (u < C - eps)
            # If no free support vector exists, use the KKT interval midpoint.
            bias = -g[free].mean() if free.any() else -(g[i] + g[j]) / 2
            return Model(w, float(bias), u, step, float(gap))
        if step == max_steps:
            break

        direction = X[i] - X[j]
        curvature = direction @ direction
        limit_i = C - u[i] if pos[i] else u[i]
        limit_j = u[j] if pos[j] else C - u[j]
        # Coincident points give a linear objective along this segment.
        size = min(limit_i, limit_j)
        if curvature > 0:
            size = min(size, gap / curvature)
        u[i] = min(C, max(0, u[i] + y[i] * size))
        u[j] = min(C, max(0, u[j] - y[j] * size))
        w += size * direction

    raise RuntimeError(f"Reached {max_steps} updates with KKT gap {gap:.4g}")
