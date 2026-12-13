"""Ridge regression in pure Python (normal equations + Gaussian elimination).

No numpy/scikit-learn dependency: the feature count is small (~30), so
solving the regularised normal equations directly is fast, exact and
keeps CI and Docker images tiny. Features are standardised before
fitting so the ridge penalty treats every feature fairly and the
coefficients double as comparable importance scores.
"""

from __future__ import annotations

import math


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve a x = b by Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            raise ValueError("singular matrix; increase ridge_lambda")
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(col + 1, n):
            factor = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= factor * m[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (m[i][n] - sum(m[i][j] * x[j] for j in range(i + 1, n))) / m[i][i]
    return x


class RidgeRegressor:
    """Ridge regression on standardised features with an unpenalised intercept."""

    def __init__(self, ridge_lambda: float = 1.0) -> None:
        if ridge_lambda < 0:
            raise ValueError("ridge_lambda must be >= 0")
        self.ridge_lambda = ridge_lambda
        self.means: list[float] = []
        self.stds: list[float] = []
        self.weights: list[float] = []
        self.intercept: float = 0.0
        self.residual_std: float = 0.0

    def fit(self, x: list[list[float]], y: list[float]) -> "RidgeRegressor":
        if not x or len(x) != len(y):
            raise ValueError("x and y must be non-empty and the same length")
        n, p = len(x), len(x[0])
        if any(len(row) != p for row in x):
            raise ValueError("all feature rows must have the same length")
        self.means = [sum(row[j] for row in x) / n for j in range(p)]
        self.stds = []
        for j in range(p):
            var = sum((row[j] - self.means[j]) ** 2 for row in x) / n
            self.stds.append(math.sqrt(var) or 1.0)
        z = [[(row[j] - self.means[j]) / self.stds[j] for j in range(p)] for row in x]
        y_mean = sum(y) / n
        # Normal equations: (Z^T Z + lambda I) w = Z^T (y - y_mean)
        a = [[sum(z[k][i] * z[k][j] for k in range(n)) for j in range(p)] for i in range(p)]
        for i in range(p):
            a[i][i] += self.ridge_lambda
        b = [sum(z[k][i] * (y[k] - y_mean) for k in range(n)) for i in range(p)]
        self.weights = _solve(a, b)
        self.intercept = y_mean
        residuals = [y[k] - self.predict(x[k]) for k in range(n)]
        self.residual_std = math.sqrt(sum(r * r for r in residuals) / max(1, n - p - 1))
        return self

    def _standardise(self, row: list[float]) -> list[float]:
        if len(row) != len(self.weights):
            raise ValueError(f"expected {len(self.weights)} features, got {len(row)}")
        return [(row[j] - self.means[j]) / self.stds[j] for j in range(len(row))]

    def predict(self, row: list[float]) -> float:
        z = self._standardise(row)
        return self.intercept + sum(w * v for w, v in zip(self.weights, z))

    def contributions(self, row: list[float]) -> list[float]:
        """Per-feature contribution to the prediction (same units as y)."""
        z = self._standardise(row)
        return [w * v for w, v in zip(self.weights, z)]
