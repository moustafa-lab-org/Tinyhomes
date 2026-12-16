"""Scoring and fixing confidence: does '90% sure' mean right 90% of the time?"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def brier(p: list[float], y: list[int]) -> float:
    p_arr, y_arr = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    return float(np.mean((p_arr - y_arr) ** 2))


def ece(p: list[float], y: list[int], bins: int = 10) -> float:
    """Expected calibration error of the predicted class (confidence vs accuracy, equal-width bins)."""
    p_arr, y_arr = np.asarray(p, dtype=float), np.asarray(y, dtype=int)
    if p_arr.size == 0:
        return float("nan")
    predicted = (p_arr >= 0.5).astype(int)
    confidence = np.where(predicted == 1, p_arr, 1 - p_arr)
    correct = (predicted == y_arr).astype(float)
    edges = np.linspace(0.5, 1.0, bins + 1)
    total = 0.0
    for index in range(bins):
        low, high = edges[index], edges[index + 1]
        mask = (confidence >= low) & ((confidence < high) if index < bins - 1 else (confidence <= high))
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(total)


def auroc(p: list[float], y: list[int]) -> float:
    """Area under the ROC curve (probability a random 'proceed' case scores above a random 'stop' case)."""
    p_arr, y_arr = np.asarray(p, dtype=float), np.asarray(y, dtype=int)
    pos, neg = p_arr[y_arr == 1], p_arr[y_arr == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    order = np.argsort(p_arr, kind="mergesort")
    ranks = np.empty(p_arr.size, dtype=float)
    sorted_p = p_arr[order]
    start = 0
    while start < p_arr.size:  # average ranks over ties
        end = start
        while end + 1 < p_arr.size and sorted_p[end + 1] == sorted_p[start]:
            end += 1
        ranks[order[start:end + 1]] = (start + end) / 2.0 + 1.0
        start = end + 1
    rank_sum = ranks[y_arr == 1].sum()
    return float((rank_sum - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1.0, centre: np.ndarray | None = None,
                 iterations: int = 100) -> np.ndarray:
    """Logistic regression weights by damped Newton steps. The last column of `x` is the intercept.

    The L2 penalty pulls each weight towards `centre` (zeros by default); the intercept is
    never penalised. Steps are halved until the loss goes down, so the fit cannot run away
    on well-separated data.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    width = x.shape[1]
    centre = np.zeros(width) if centre is None else np.asarray(centre, dtype=float)
    penalty = np.full(width, float(l2))
    penalty[-1] = 0.0

    def loss(w: np.ndarray) -> float:
        z = x @ w
        return float(np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * np.sum(penalty * (w - centre) ** 2))

    w = centre.copy()
    current = loss(w)
    for _ in range(iterations):
        q = 1.0 / (1.0 + np.exp(-np.clip(x @ w, -35, 35)))
        gradient = x.T @ (q - y) + penalty * (w - centre)
        hessian = x.T @ (x * (q * (1 - q))[:, None]) + np.diag(penalty) + np.eye(width) * 1e-8
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            break
        scale, improved = 1.0, False
        while scale > 1e-6:
            candidate = w - scale * step
            value = loss(candidate)
            if value <= current:
                improved = True
                break
            scale /= 2.0
        if not improved:
            break
        moved = float(np.abs(candidate - w).max())
        w, current = candidate, value
        if moved < 1e-9:
            break
    return w


def fit_platt(p: list[float], y: list[int], l2: float = 1e-3) -> tuple[float, float]:
    """Fit p' = sigmoid(a * logit(p) + b) to labelled cases. Returns (a, b); (1, 0) when it cannot be fitted."""
    x, t = _logit(np.asarray(p, dtype=float)), np.asarray(y, dtype=float)
    if x.size < 10 or len(set(t.tolist())) < 2:
        return 1.0, 0.0
    design = np.column_stack([x, np.ones_like(x)])
    a, b = fit_logistic(design, t, l2=l2, centre=np.array([1.0, 0.0]))
    if not (math.isfinite(a) and math.isfinite(b)):
        return 1.0, 0.0
    return float(a), float(b)


def apply_platt(p: float, a: float, b: float) -> float:
    z = a * float(_logit(np.asarray([p]))[0]) + b
    return float(1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, z)))))


def load_calibration(home: Path) -> dict:
    path = Path(home) / "calibration.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def save_calibration(home: Path, key: str, a: float, b: float, n: int) -> Path:
    data = load_calibration(home)
    data[key] = {"a": a, "b": b, "n": n}
    path = Path(home) / "calibration.json"
    path.write_text(json.dumps(data, indent=1))
    return path
