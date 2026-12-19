"""Split-conformal absolute-residual intervals for a held-out calibration set.

Requires exchangeability for nominal marginal coverage; chronological marine
observations violate this assumption in general. Not a safety guarantee.
"""
import math
import numpy as np


def conformal_radius(y_cal, pred_cal, alpha=0.1):
    y = np.asarray(y_cal, dtype=float)
    p = np.asarray(pred_cal, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or y.size == 0:
        raise ValueError("Calibration targets and predictions must be nonempty matching vectors")
    if not (0 < alpha < 1) or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Invalid alpha or non-finite calibration values")
    errors = np.sort(np.abs(y - p))
    k = math.ceil((len(errors) + 1) * (1 - alpha))
    return float(errors[min(k, len(errors)) - 1]) if k <= len(errors) else float("inf")


def intervals(pred, radius, lower_bound=0.0):
    p = np.asarray(pred, dtype=float)
    if radius < 0 or not np.isfinite(p).all():
        raise ValueError("Invalid radius or prediction")
    return np.maximum(lower_bound, p - radius), p + radius


def evaluate_intervals(y, lower, upper):
    y, lo, hi = (np.asarray(x, dtype=float) for x in (y, lower, upper))
    if not (y.shape == lo.shape == hi.shape) or y.size == 0 or np.any(lo > hi):
        raise ValueError("Invalid interval shapes or bounds")
    return {"empirical_coverage": float(np.mean((y >= lo) & (y <= hi))),
            "mean_width": float(np.mean(hi - lo)), "n": int(y.size)}
