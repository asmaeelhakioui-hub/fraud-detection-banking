import numpy as np
import pytest

from fraud.features import FEATURES, build_features


def test_columns_and_shape(raw):
    X = build_features(raw)
    assert list(X.columns) == FEATURES
    assert len(X) == len(raw)
    assert not X.isna().any().any()


def test_hour_is_cyclic(raw):
    df = raw.head(2).copy()
    df["Time"] = [0.0, 86_400.0]  # minuit, un jour plus tard
    X = build_features(df)
    assert np.allclose(X.iloc[0][["hour_sin", "hour_cos"]], X.iloc[1][["hour_sin", "hour_cos"]])


def test_missing_column_raises(raw):
    with pytest.raises(ValueError):
        build_features(raw.drop(columns=["Amount"]))
