"""Chargement du modèle de production, notation et explication des transactions."""
import json
from functools import cached_property
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .config import MODEL_DIR
from .features import build_features

FEATURE_LABELS = {
    "log_amount": "montant (log)",
    "hour_sin": "heure (sin)",
    "hour_cos": "heure (cos)",
}


class FraudPredictor:
    def __init__(self, model_dir: Path | str = MODEL_DIR):
        model_dir = Path(model_dir)
        self.model = joblib.load(model_dir / "model.joblib")
        self.meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        self.threshold = float(self.meta["threshold"])
        self.features = self.meta["features"]

    @cached_property
    def explainer(self):
        import shap

        return shap.TreeExplainer(self.model)

    def score(self, raw: pd.DataFrame) -> np.ndarray:
        """Probabilité de fraude pour chaque transaction brute."""
        X = build_features(raw)[self.features]
        return self.model.predict_proba(X)[:, 1]

    def explain(self, raw: pd.DataFrame, top_k: int = 5) -> list[list[dict]]:
        """Pour chaque transaction, les `top_k` variables qui ont le plus pesé (valeurs SHAP)."""
        X = build_features(raw)[self.features]
        sv = self.explainer.shap_values(X)
        if isinstance(sv, list):  # anciennes versions : une matrice par classe
            sv = sv[1]
        sv = np.asarray(sv)
        out = []
        for i in range(len(X)):
            order = np.argsort(-np.abs(sv[i]))[:top_k]
            out.append([
                {
                    "feature": self.features[j],
                    "label": FEATURE_LABELS.get(self.features[j], self.features[j]),
                    "value": round(float(X.iloc[i, j]), 4),
                    "impact": round(float(sv[i, j]), 4),
                    "direction": "vers fraude" if sv[i, j] > 0 else "vers normal",
                }
                for j in order
            ])
        return out
