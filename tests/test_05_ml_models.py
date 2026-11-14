import importlib

import numpy as np
import pandas as pd
import pytest

ml = importlib.import_module("flows.05_ml_models")
ing = importlib.import_module("flows.00_ingestion")
de = importlib.import_module("flows.01_data_engineering")


@pytest.fixture
def sample_xy():
    silver = de.build_silver(ing.read_source(None))
    X = silver[ml.CANDIDATE_COLUMNS].copy()
    X["AmbientTemp_C"] = silver["AmbientTempOriginal"]
    y = silver[ml.TARGET].astype(int)
    return X, y


def test_group_temp_imputer_uses_only_train_stats():
    train = pd.DataFrame({"PlantName": ["P1", "P1", "P2"], "AmbientTemp_C": [20.0, 30.0, 40.0]})
    test = pd.DataFrame({"PlantName": ["P1", "P_NEW"], "AmbientTemp_C": [np.nan, np.nan]})
    out = ml.GroupTempImputer().fit(train).transform(test)
    assert out.loc[0, "AmbientTemp_C"] == pytest.approx(25.0)
    assert out.loc[1, "AmbientTemp_C"] == pytest.approx(30.0)


def test_save_and_load_roundtrip(tmp_path, sample_xy):
    X, y = sample_xy
    pipe = ml.train_final(X, y)
    path = ml.save_model(pipe, {"estimator": "forest", "n_train": len(X)}, name="test_m", models_dir=tmp_path)
    loaded, meta = ml.load_model(path)
    assert np.array_equal(pipe.predict(X), loaded.predict(X))
    assert meta["n_train"] == len(X)
