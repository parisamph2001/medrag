"""Calibrated abstention: answer only when retrieval confidence is high enough.

A threshold on a confidence score is chosen on a calibration set so that, among the
questions we do answer, precision of the top passage is at least ``target`` with a
Clopper-Pearson lower confidence bound. Questions below the threshold are routed to a
human ("I don't know, please ask a clinician") instead of getting a possibly wrong answer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import beta


def clopper_pearson_lower(successes: int, n: int, confidence: float = 0.9) -> float:
    if n == 0:
        return 0.0
    if successes == 0:
        return 0.0
    return float(beta.ppf(1 - confidence, successes, n - successes + 1))


def confidence_score(scores: list[float]) -> float:
    """Relative margin between the first and second retrieved score, in [0, 1]."""
    if not scores:
        return 0.0
    s1 = scores[0]
    s2 = scores[1] if len(scores) > 1 else 0.0
    if s1 <= 0:
        return 0.0
    return float((s1 - s2) / s1)


@dataclass
class Abstainer:
    target: float = 0.8
    confidence: float = 0.9
    threshold: float = float("inf")  # inf = always abstain until calibrated

    def fit(self, conf: np.ndarray, correct: np.ndarray) -> Abstainer:
        conf, correct = np.asarray(conf, float), np.asarray(correct, bool)
        best = float("inf")
        for tau in np.unique(conf):
            answered = conf >= tau
            n, k = int(answered.sum()), int(correct[answered].sum())
            if n and clopper_pearson_lower(k, n, self.confidence) >= self.target:
                best = min(best, float(tau))
        self.threshold = best
        return self

    def answer_mask(self, conf: np.ndarray) -> np.ndarray:
        return np.asarray(conf, float) >= self.threshold


def risk_coverage(conf: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Selective-prediction curve; returns coverage, selective risk and the area under it."""
    order = np.argsort(-np.asarray(conf, float))
    c = np.asarray(correct, float)[order]
    n = np.arange(1, len(c) + 1)
    risk = 1 - np.cumsum(c) / n
    coverage = n / len(c)
    return coverage, risk, float(np.mean(risk))
