"""Évaluation orientée métier : combien coûte une décision de seuil ?"""
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class CostReport:
    threshold: float
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    fraud_amount_total: float
    fraud_amount_caught: float
    total_cost: float
    baseline_cost: float
    savings: float
    savings_pct: float

    def to_dict(self) -> dict:
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def cost_report(y_true, scores, amounts, threshold: float, review_cost: float) -> CostReport:
    """Coût total d'un seuil.

    - Fraude ratée (FN) : on perd le montant de la transaction.
    - Alerte (TP ou FP) : coût de vérification `review_cost`.
    - Référence (« sans modèle ») : on perd toutes les fraudes.
    """
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(scores)
    a = np.asarray(amounts, dtype=float)
    alert = s >= threshold

    tp = int((alert & y).sum())
    fp = int((alert & ~y).sum())
    fn = int((~alert & y).sum())
    tn = int((~alert & ~y).sum())

    fraud_total = float(a[y].sum())
    caught = float(a[alert & y].sum())
    cost = float(a[~alert & y].sum() + review_cost * alert.sum())
    savings = fraud_total - cost

    return CostReport(
        threshold=float(threshold),
        tp=tp, fp=fp, fn=fn, tn=tn,
        precision=tp / (tp + fp) if tp + fp else 0.0,
        recall=tp / (tp + fn) if tp + fn else 0.0,
        fraud_amount_total=fraud_total,
        fraud_amount_caught=caught,
        total_cost=cost,
        baseline_cost=fraud_total,
        savings=savings,
        savings_pct=savings / fraud_total if fraud_total else 0.0,
    )


def candidate_thresholds(scores, n: int = 400) -> np.ndarray:
    """Seuils candidats répartis sur les quantiles hauts des scores (là où sont les fraudes)."""
    s = np.asarray(scores)
    qs = np.concatenate([np.linspace(0.90, 0.999, n // 2), np.linspace(0.999, 0.99999, n // 2)])
    return np.unique(np.quantile(s, qs))


def best_threshold(y_true, scores, amounts, review_cost: float) -> CostReport:
    """Seuil qui minimise le coût total (choisi sur la validation, jamais sur le test)."""
    reports = [cost_report(y_true, scores, amounts, t, review_cost) for t in candidate_thresholds(scores)]
    return min(reports, key=lambda r: r.total_cost)
