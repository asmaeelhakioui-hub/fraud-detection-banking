import json

import joblib
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from fraud.features import FEATURES, PCA_COLS, build_features


def make_raw(n=600, seed=0):
    """Transactions synthétiques au format ULB : les fraudes ont V14 très négatif."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=PCA_COLS)
    df.insert(0, "Time", rng.uniform(0, 172_800, n))
    df["Amount"] = rng.exponential(80, n)
    y = (rng.random(n) < 0.1).astype(int)
    df.loc[y == 1, "V14"] -= 6
    df["Class"] = y
    return df


@pytest.fixture(scope="session")
def raw():
    return make_raw()


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory, raw):
    """Petit modèle entraîné sur des données synthétiques : la CI n'a pas besoin du vrai jeu de données."""
    d = tmp_path_factory.mktemp("model")
    m = xgb.XGBClassifier(n_estimators=30, max_depth=3)
    m.fit(build_features(raw), raw["Class"])
    joblib.dump(m, d / "model.joblib")
    (d / "metadata.json").write_text(json.dumps({"model_name": "XGBoost", "threshold": 0.5, "review_cost": 5.0,
                                                 "features": FEATURES}))
    return d
