"""Chemins et hypothèses métier du projet.

Les coûts sont exprimés dans la même unité que la colonne Amount (euros).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = Path(os.getenv("FRAUD_DATA_PATH", ROOT / "data" / "creditcard.csv"))
MODEL_DIR = Path(os.getenv("FRAUD_MODEL_DIR", ROOT / "models"))
REPORT_DIR = Path(os.getenv("FRAUD_REPORT_DIR", ROOT / "reports"))
FIG_DIR = REPORT_DIR / "figures"

# Hypothèses de coût (modifiables) :
# - une fraude non détectée coûte son montant à la banque ;
# - chaque alerte (vraie ou fausse) coûte une vérification par un analyste
#   et une gêne pour le client.
REVIEW_COST = float(os.getenv("FRAUD_REVIEW_COST", 5.0))

# Découpage temporel : on entraîne sur le passé, on teste sur le futur.
TRAIN_FRAC = 0.60
VAL_FRAC = 0.20  # le reste (20 %) sert de test

RANDOM_STATE = 42
