"""Regression metrics used by evaluation and tests."""

from __future__ import annotations

import math
import statistics


def _check(y_true: list[float], y_pred: list[float]) -> None:
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and the same length")


def mae(y_true: list[float], y_pred: list[float]) -> float:
    _check(y_true, y_pred)
    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / len(y_true)


def rmse(y_true: list[float], y_pred: list[float]) -> float:
    _check(y_true, y_pred)
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true))


def r2(y_true: list[float], y_pred: list[float]) -> float:
    _check(y_true, y_pred)
    mean = sum(y_true) / len(y_true)
    ss_tot = sum((a - mean) ** 2 for a in y_true)
    if ss_tot == 0:
        return 1.0 if all(a == b for a, b in zip(y_true, y_pred)) else 0.0
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    return 1.0 - ss_res / ss_tot


def mape(y_true: list[float], y_pred: list[float]) -> float:
    """Mean absolute percentage error, as a fraction (0.08 = 8%)."""
    _check(y_true, y_pred)
    if any(a == 0 for a in y_true):
        raise ValueError("mape is undefined when a true value is 0")
    return sum(abs(a - b) / abs(a) for a, b in zip(y_true, y_pred)) / len(y_true)


def median_ape(y_true: list[float], y_pred: list[float]) -> float:
    _check(y_true, y_pred)
    if any(a == 0 for a in y_true):
        raise ValueError("median_ape is undefined when a true value is 0")
    return statistics.median(abs(a - b) / abs(a) for a, b in zip(y_true, y_pred))
