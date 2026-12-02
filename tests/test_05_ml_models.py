import importlib

import numpy as np
import pandas as pd
import pytest

from flows.common.paths import (
    CLUSTERING_MODEL_NAME,
    GOLD_COMPARACION_REGRESION_NAME,
    GOLD_SEGMENTACION_CLUSTERS_NAME,
    RAW,
    REGRESSION_MODEL_NAME,
    SILVER_INVERSORES_NAME,
)

ing = importlib.import_module("flows.00_ingestion")
de = importlib.import_module("flows.01_data_engineering")
ml = importlib.import_module("flows.05_ml_models")


@pytest.fixture(scope="module")
def real_silver_dir(tmp_path_factory):
    bronze_dir = tmp_path_factory.mktemp("ml_bronze")
    silver_dir = tmp_path_factory.mktemp("ml_silver")
    ing.run(raw_dir=RAW, out_dir=bronze_dir)
    de.run(in_dir=bronze_dir, out_dir=silver_dir)
    return silver_dir


def test_clustering_k3_profiles_and_silhouette(real_silver_dir):
    df_inv = pd.read_parquet(real_silver_dir / SILVER_INVERSORES_NAME)
    df_valid = df_inv[df_inv["kwp_valido"]].copy()

    pipe, assigned, summary = ml.fit_clustering(df_valid, k=3)
    assert len(assigned) == 65
    assert summary["silhouette_score"] > 0.35
    assert set(assigned["perfil_cluster"].unique()) == set(ml.CLUSTER_PROFILE_LABELS)

    means = assigned.groupby("cluster_id")["eficiencia_horaria"].mean()
    assert means.loc[0] > means.loc[1] > means.loc[2]
    assert pipe is not None


def test_group_kfold_regression_beats_dummy(real_silver_dir):
    df_inv = pd.read_parquet(real_silver_dir / SILVER_INVERSORES_NAME)
    df_sanos = df_inv[df_inv["apto_entrenamiento"]].copy()
    X = ml.build_regression_features(df_sanos)
    y = df_sanos[ml.REGRESSION_TARGET].astype(float)
    groups = df_sanos[ml.REGRESSION_GROUP_COL]

    cv_df = ml.cross_validate_regression(X, y, groups)
    dummy = cv_df[cv_df["modelo"] == "DummyRegressor"].iloc[0]
    huber = cv_df[cv_df["modelo"] == "HuberRegressor"].iloc[0]
    ridge = cv_df[cv_df["modelo"] == "Ridge(alpha=10.0)"].iloc[0]

    assert huber["r2_mean"] > dummy["r2_mean"]
    assert ridge["r2_mean"] > dummy["r2_mean"]
    assert huber["rmse_mean"] < dummy["rmse_mean"]
    assert huber["mae_mean"] < dummy["mae_mean"]


def test_run_and_model_roundtrip(tmp_path, real_silver_dir):
    gold_dir = tmp_path / "gold"
    models_dir = tmp_path / "models"
    outputs = ml.run(in_dir=real_silver_dir, gold_dir=gold_dir, models_dir=models_dir)

    assert (gold_dir / GOLD_SEGMENTACION_CLUSTERS_NAME).exists()
    assert (gold_dir / GOLD_COMPARACION_REGRESION_NAME).exists()
    assert (models_dir / f"{CLUSTERING_MODEL_NAME}.joblib").exists()
    assert (models_dir / f"{REGRESSION_MODEL_NAME}.joblib").exists()

    reg_pipe, reg_meta = ml.load_model(outputs["regression_model"])
    df_sanos = pd.read_parquet(real_silver_dir / SILVER_INVERSORES_NAME)
    df_sanos = df_sanos[df_sanos["apto_entrenamiento"]]
    X = ml.build_regression_features(df_sanos)

    preds = reg_pipe.predict(X)
    assert len(preds) == len(df_sanos)
    assert np.isfinite(preds).all()
    assert reg_meta["n_train"] == 51
    assert reg_meta["n_plants"] == 37
    assert len(reg_meta["data_sha256"]) == 64
    assert "calibration_factors" in reg_meta
