"""Préparation des variables du modèle."""
import numpy as np
import pandas as pd

PCA_COLS = [f"V{i}" for i in range(1, 29)]
RAW_COLS = ["Time", *PCA_COLS, "Amount"]
FEATURES = [*PCA_COLS, "log_amount", "hour_sin", "hour_cos"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transforme les colonnes brutes (Time, V1..V28, Amount) en variables du modèle.

    - Amount est très asymétrique : on utilise log(1 + montant).
    - Time est en secondes depuis la première transaction : on en tire l'heure
      de la journée, encodée de façon cyclique (23 h est proche de 0 h).
    """
    missing = [c for c in RAW_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")
    out = df[PCA_COLS].astype("float32").copy()
    out["log_amount"] = np.log1p(df["Amount"].clip(lower=0)).astype("float32")
    hour = (df["Time"] % 86400) / 3600.0
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24).astype("float32")
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24).astype("float32")
    return out[FEATURES]
