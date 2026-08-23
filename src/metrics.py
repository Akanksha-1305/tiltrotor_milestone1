"""
metrics.py

Small, reusable error-metric functions used to quantify agreement
between BEMT predictions and experimental data (brief Section 3:
"Quantify error using at least two metrics").

Kept deliberately tiny and dependency-free (just numpy) so they can be
unit tested in isolation and reused anywhere a BEMT-vs-experiment
comparison is needed (currently: studies/validation.py).
"""

import numpy as np


def rmse(y_pred, y_true):
    """
    Root Mean Square Error between predicted and true (experimental)
    values. Same units as the quantity being compared. Penalizes large
    individual errors more than MAE does.
    """
    y_pred = np.asarray(y_pred, dtype=float)
    y_true = np.asarray(y_true, dtype=float)
    if y_pred.shape != y_true.shape:
        raise ValueError("y_pred and y_true must have the same shape")
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def mae(y_pred, y_true):
    """
    Mean Absolute Error between predicted and true (experimental)
    values. Same units as the quantity being compared. Less sensitive
    to outliers than RMSE.
    """
    y_pred = np.asarray(y_pred, dtype=float)
    y_true = np.asarray(y_true, dtype=float)
    if y_pred.shape != y_true.shape:
        raise ValueError("y_pred and y_true must have the same shape")
    return float(np.mean(np.abs(y_pred - y_true)))


def mape(y_pred, y_true, eps=1e-12):
    """
    Mean Absolute Percentage Error, in percent. ONLY mathematically
    meaningful when y_true is bounded well away from zero everywhere
    (per the brief: "MAPE where mathematically appropriate") -- e.g.
    thrust/power coefficients that cross zero or sit very close to zero
    over part of the sweep will produce misleadingly huge or unstable
    MAPE values. Callers should check the data range before trusting
    this metric; a small denominator floor (eps) only guards against a
    literal division by zero, it does NOT make MAPE meaningful for
    near-zero true values.
    """
    y_pred = np.asarray(y_pred, dtype=float)
    y_true = np.asarray(y_true, dtype=float)
    if y_pred.shape != y_true.shape:
        raise ValueError("y_pred and y_true must have the same shape")
    denom = np.where(np.abs(y_true) < eps, eps, y_true)
    return float(np.mean(np.abs((y_pred - y_true) / denom)) * 100.0)


if __name__ == "__main__":
    # Quick manual sanity check.
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.1, 1.9, 3.2, 3.8])

    r = rmse(y_pred, y_true)
    m = mae(y_pred, y_true)
    p = mape(y_pred, y_true)
    print(f"RMSE = {r:.4f}")
    print(f"MAE  = {m:.4f}")
    print(f"MAPE = {p:.4f} %")

    assert abs(rmse(y_true, y_true)) < 1e-12, "RMSE of identical arrays should be 0"
    assert abs(mae(y_true, y_true)) < 1e-12, "MAE of identical arrays should be 0"
    assert r >= m, "RMSE should be >= MAE for the same error distribution"
