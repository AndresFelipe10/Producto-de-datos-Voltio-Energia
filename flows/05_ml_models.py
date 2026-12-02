"""Modelado ML: Silver -> Clustering K-Means y Regresión Supervisada (GroupKFold) para Voltio Energía."""
from __future__ import annotations

import json
import platform
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import HuberRegressor, LinearRegression, Ridge
from sklearn.metrics import silhouette_score
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from flows.common.config import settings
from flows.common.hashing import sha256_of
from flows.common.logging import get_logger
from flows.common.paths import (
    CLUSTERING_MODEL_NAME,
    GOLD,
    GOLD_COMPARACION_REGRESION_NAME,
    GOLD_SEGMENTACION_CLUSTERS_NAME,
    MODELS,
    REGRESSION_MODEL_NAME,
    SILVER,
    SILVER_INVERSORES_NAME,
)

log = get_logger(__name__)

CLUSTER_FEATURES = ["eficiencia_horaria", "indice_aprovechamiento_dc"]
CLUSTER_K_GRID = (2, 3, 4)
SELECTED_K = 3
CLUSTER_PROFILE_LABELS = (
    "Alto Desempeño",
    "Desempeño Intermedio / Subutilizado",
    "Crítico / Recortado",
)

REGRESSION_FEATURES = [
    "kwp",
    "duracion_conexion_h",
    "kwp_x_horas",
    "kw_nominal_ac",
    "kw_ac_x_horas",
    "es_trifasico",
]
REGRESSION_TARGET = "rendimiento_kwh"
REGRESSION_GROUP_COL = "nombre_central"
SELECTED_REGRESSION_MODEL = "HuberRegressor"


def build_clustering_pipeline(k: int = SELECTED_K, random_state: int | None = None) -> Pipeline:
    """Construye Pipeline StandardScaler + KMeans reproducible."""
    rs = settings.random_state if random_state is None else random_state
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=k, random_state=rs, n_init=20)),
        ]
    )


def evaluate_clustering_grid(
    df_valid: pd.DataFrame,
    k_values: tuple[int, ...] = CLUSTER_K_GRID,
    random_state: int | None = None,
) -> list[dict]:
    """Evalúa Silhouette Score e inercia para k en k_values sobre inversores con kWp válido."""
    X = df_valid[CLUSTER_FEATURES].copy()
    results = []
    for k in k_values:
        pipe = build_clustering_pipeline(k=k, random_state=random_state)
        labels = pipe.fit_predict(X)
        X_scaled = pipe.named_steps["scaler"].transform(X)
        sil = float(silhouette_score(X_scaled, labels))
        inertia = float(pipe.named_steps["kmeans"].inertia_)
        results.append(
            {
                "k": int(k),
                "silhouette_score": round(sil, 4),
                "inertia": round(inertia, 4),
            }
        )
    return results


def fit_clustering(
    df_valid: pd.DataFrame,
    k: int = SELECTED_K,
    random_state: int | None = None,
) -> tuple[Pipeline, pd.DataFrame, dict]:
    """Entrena K-Means (k=3) y asigna etiquetas ordenadas por eficiencia_horaria descendente."""
    X = df_valid[CLUSTER_FEATURES].copy()
    pipe = build_clustering_pipeline(k=k, random_state=random_state)
    raw_labels = pipe.fit_predict(X)
    X_scaled = pipe.named_steps["scaler"].transform(X)
    sil = float(silhouette_score(X_scaled, raw_labels))

    out = df_valid.copy()
    out["cluster_raw_id"] = raw_labels

    # Ordenar clústeres de mayor a menor eficiencia_horaria media para etiquetas interpretables
    order = (
        out.groupby("cluster_raw_id")["eficiencia_horaria"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    rank_map = {raw_id: rank for rank, raw_id in enumerate(order)}
    label_names = (
        list(CLUSTER_PROFILE_LABELS)
        if k == len(CLUSTER_PROFILE_LABELS)
        else [f"Perfil {i + 1}" for i in range(k)]
    )
    name_map = {raw_id: label_names[rank] for raw_id, rank in rank_map.items()}

    out["cluster_id"] = out["cluster_raw_id"].map(rank_map).astype(int)
    out["perfil_cluster"] = out["cluster_raw_id"].map(name_map)

    profiles = {}
    for cid, grp in out.groupby("cluster_id"):
        profiles[str(cid)] = {
            "perfil": str(grp["perfil_cluster"].iloc[0]),
            "n_inversores": len(grp),
            "n_plantas": int(grp["nombre_central"].nunique()),
            "eficiencia_horaria_media": round(float(grp["eficiencia_horaria"].mean()), 4),
            "eficiencia_horaria_mediana": round(float(grp["eficiencia_horaria"].median()), 4),
            "indice_aprovechamiento_dc_medio": round(
                float(grp["indice_aprovechamiento_dc"].mean()), 4
            ),
            "sensor_offline_pct": round(float(grp["sensor_energia_offline"].mean() * 100.0), 2),
        }

    cols_export = [
        "nombre_central",
        "nombre_dispositivo",
        "segmento_cliente",
        "modelo",
        "capacidad_kwp",
        "kw_nominal_ac",
        "rendimiento_kwh",
        "duracion_conexion_h",
        "eficiencia_horaria",
        "indice_aprovechamiento_dc",
        "indice_aprovechamiento_ac",
        "estado_dispositivo",
        "sensor_energia_offline",
        "tiene_alarma_activa",
        "posible_recorte_potencia",
        "apto_entrenamiento",
        "cluster_id",
        "perfil_cluster",
    ]
    assigned = out[[c for c in cols_export if c in out.columns]].sort_values(
        ["cluster_id", "eficiencia_horaria"], ascending=[True, False]
    ).reset_index(drop=True)

    summary = {
        "k": int(k),
        "n_samples": len(df_valid),
        "n_plantas": int(df_valid["nombre_central"].nunique()),
        "silhouette_score": round(sil, 4),
        "cluster_label_map": {str(k_id): v for k_id, v in name_map.items()},
        "profiles": profiles,
    }
    return pipe, assigned, summary


def build_regression_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construye la matriz exacta de 6 predictores físicos de generación acumulada."""
    if set(REGRESSION_FEATURES).issubset(df.columns):
        return df[REGRESSION_FEATURES].astype(float).copy()

    kwp = pd.to_numeric(df["capacidad_kwp"], errors="coerce").astype(float)
    horas = pd.to_numeric(df["duracion_conexion_h"], errors="coerce").astype(float)
    kw_ac = pd.to_numeric(df["kw_nominal_ac"], errors="coerce").astype(float)
    tri = pd.to_numeric(df["es_trifasico"], errors="coerce").astype(float)

    return pd.DataFrame(
        {
            "kwp": kwp,
            "duracion_conexion_h": horas,
            "kwp_x_horas": kwp * horas,
            "kw_nominal_ac": kw_ac,
            "kw_ac_x_horas": kw_ac * horas,
            "es_trifasico": tri,
        },
        index=df.index,
    )


def get_regression_candidates(random_state: int | None = None) -> dict:
    """Modelos candidatos de regresión supervisada para comparación sin fuga por planta."""
    rs = settings.random_state if random_state is None else random_state
    return {
        "DummyRegressor": DummyRegressor(strategy="mean"),
        "LinearRegression": LinearRegression(),
        "Ridge(alpha=10.0)": Ridge(alpha=10.0),
        "HuberRegressor": HuberRegressor(max_iter=1000),
        "RandomForestRegressor(max_depth=4)": RandomForestRegressor(
            max_depth=4, n_estimators=200, random_state=rs
        ),
    }


def build_regression_pipeline(estimator) -> Pipeline:
    """Pipeline StandardScaler + estimador de regresión."""
    return Pipeline([("scaler", StandardScaler()), ("model", estimator)])


def cross_validate_regression(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    cv_folds: int | None = None,
    random_state: int | None = None,
) -> pd.DataFrame:
    """Evalúa los candidatos con GroupKFold agrupado por nombre_central (cero fuga por planta)."""
    folds = settings.cv_folds if cv_folds is None else cv_folds
    n_groups = int(pd.Series(groups).nunique())
    n_splits = min(folds, n_groups)
    cv = GroupKFold(n_splits=n_splits)

    scoring = {
        "r2": "r2",
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
    }

    rows = []
    for name, est in get_regression_candidates(random_state=random_state).items():
        pipe = build_regression_pipeline(est)
        res = cross_validate(
            pipe,
            X,
            y,
            groups=groups,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            error_score="raise",
        )
        rmse_scores = -res["test_rmse"]
        mae_scores = -res["test_mae"]
        rows.append(
            {
                "modelo": name,
                "n_splits": int(n_splits),
                "r2_mean": round(float(np.mean(res["test_r2"])), 4),
                "r2_std": round(float(np.std(res["test_r2"])), 4),
                "rmse_mean": round(float(np.mean(rmse_scores)), 2),
                "rmse_std": round(float(np.std(rmse_scores)), 2),
                "mae_mean": round(float(np.mean(mae_scores)), 2),
                "mae_std": round(float(np.std(mae_scores)), 2),
                "train_r2_mean": round(float(np.mean(res["train_r2"])), 4),
            }
        )

    return pd.DataFrame(rows).sort_values("rmse_mean", ascending=True).reset_index(drop=True)


def train_final_regression(
    X: pd.DataFrame,
    y: pd.Series,
    model_name: str = SELECTED_REGRESSION_MODEL,
    random_state: int | None = None,
) -> Pipeline:
    """Entrena el pipeline de regresión seleccionado sobre el conjunto sano completo."""
    candidates = get_regression_candidates(random_state=random_state)
    if model_name not in candidates:
        raise ValueError(f"Modelo '{model_name}' no reconocido. Opciones: {list(candidates)}")
    pipe = build_regression_pipeline(candidates[model_name])
    return pipe.fit(X, y)


def compute_fleet_calibration_factors(
    df_sanos: pd.DataFrame,
    annual_solar_hours: float | None = None,
) -> dict:
    """Calcula factores anualizados reales de la flota sana (P25, Mediana, P75) y ratio DC/AC."""
    hrs_anual = settings.annual_solar_hours if annual_solar_hours is None else annual_solar_hours
    ef = df_sanos["eficiencia_horaria"].dropna()
    p25 = float(ef.quantile(0.25))
    med = float(ef.quantile(0.50))
    p75 = float(ef.quantile(0.75))
    mean_ef = float(ef.mean())
    ratio_dc_ac_med = float(df_sanos["ratio_dc_ac"].dropna().median())

    return {
        "annual_solar_hours": float(hrs_anual),
        "n_inversores_sanos": len(df_sanos),
        "n_plantas_sanas": int(df_sanos["nombre_central"].nunique()),
        "ratio_dc_ac_mediana": round(ratio_dc_ac_med, 4),
        "eficiencia_horaria_p25": round(p25, 6),
        "eficiencia_horaria_mediana": round(med, 6),
        "eficiencia_horaria_media": round(mean_ef, 6),
        "eficiencia_horaria_p75": round(p75, 6),
        "kwh_kwp_anio_conservador_p25": round(p25 * hrs_anual, 2),
        "kwh_kwp_anio_esperado_mediana": round(med * hrs_anual, 2),
        "kwh_kwp_anio_optimista_p75": round(p75 * hrs_anual, 2),
        "multiplicador_escenario_conservador": round(p25 / med, 4),
        "multiplicador_escenario_esperado": 1.0,
        "multiplicador_escenario_optimista": round(p75 / med, 4),
    }


def save_model(
    pipeline: Pipeline,
    metadata: dict,
    name: str,
    models_dir: Path = MODELS,
) -> Path:
    """Guarda un modelo .joblib y su archivo .metadata.json con trazabilidad SHA-256."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"{name}.joblib"
    joblib.dump(pipeline, model_path)

    meta = {
        **metadata,
        "name": name,
        "saved_at": datetime.now(UTC).isoformat(),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "model_sha256": sha256_of(model_path),
    }
    (models_dir / f"{name}.metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    log.info("Modelo guardado: %s", model_path)
    return model_path


def load_model(path: Path) -> tuple[Pipeline, dict]:
    """Carga un modelo .joblib y su diccionario de metadatos."""
    path = Path(path)
    pipeline = joblib.load(path)
    meta_path = path.with_suffix(".metadata.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("sklearn_version") != sklearn.__version__:
        log.warning(
            "Modelo entrenado con scikit-learn %s; versión actual %s",
            meta.get("sklearn_version"),
            sklearn.__version__,
        )
    return pipeline, meta


def run(
    in_dir: Path | None = None,
    gold_dir: Path = GOLD,
    models_dir: Path = MODELS,
) -> dict[str, Path]:
    """Entrena clustering K-Means y regresión GroupKFold; persiste Gold y modelos auditables."""
    silver_file = (Path(in_dir) if in_dir else SILVER) / SILVER_INVERSORES_NAME
    gold_dir = Path(gold_dir)
    gold_dir.mkdir(parents=True, exist_ok=True)
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    df_inv = pd.read_parquet(silver_file)
    silver_sha = sha256_of(silver_file)

    # 1. Clustering No Supervisado (K-Means sobre kWp > 0)
    df_valid = df_inv[df_inv["kwp_valido"]].copy()
    k_grid = evaluate_clustering_grid(df_valid)
    cluster_pipe, df_clusters, cluster_summary = fit_clustering(df_valid, k=SELECTED_K)

    clusters_gold_path = gold_dir / GOLD_SEGMENTACION_CLUSTERS_NAME
    df_clusters.to_parquet(clusters_gold_path, index=False)
    cluster_model_path = save_model(
        cluster_pipe,
        metadata={
            "task": "unsupervised_clustering",
            "algorithm": "KMeans",
            "features": CLUSTER_FEATURES,
            "k_grid_evaluation": k_grid,
            "selected_k": SELECTED_K,
            "random_state": settings.random_state,
            "data_sha256": silver_sha,
            **cluster_summary,
        },
        name=CLUSTERING_MODEL_NAME,
        models_dir=models_dir,
    )
    log.info(
        "Clustering K-Means (k=%d, n=%d): Silhouette=%.4f",
        SELECTED_K,
        len(df_valid),
        cluster_summary["silhouette_score"],
    )

    # 2. Regresión Supervisada sin Fuga por Planta (GroupKFold)
    df_sanos = df_inv[df_inv["apto_entrenamiento"]].copy()
    X = build_regression_features(df_sanos)
    y = df_sanos[REGRESSION_TARGET].astype(float)
    groups = df_sanos[REGRESSION_GROUP_COL]

    cv_table = cross_validate_regression(X, y, groups)
    cv_gold_path = gold_dir / GOLD_COMPARACION_REGRESION_NAME
    cv_table.to_parquet(cv_gold_path, index=False)

    final_reg_pipe = train_final_regression(X, y, model_name=SELECTED_REGRESSION_MODEL)
    calibration = compute_fleet_calibration_factors(df_sanos)
    selected_row = cv_table[cv_table["modelo"] == SELECTED_REGRESSION_MODEL].iloc[0].to_dict()

    reg_model_path = save_model(
        final_reg_pipe,
        metadata={
            "task": "supervised_regression",
            "selected_model": SELECTED_REGRESSION_MODEL,
            "selection_criterion": "Menor RMSE y MAE en GroupKFold(5) por planta con escalamiento físico monótono",
            "features": REGRESSION_FEATURES,
            "target": REGRESSION_TARGET,
            "group_column": REGRESSION_GROUP_COL,
            "cv_strategy": f"GroupKFold(n_splits={selected_row['n_splits']})",
            "cv_metrics_selected": selected_row,
            "cv_comparison": cv_table.to_dict(orient="records"),
            "calibration_factors": calibration,
            "n_train": len(df_sanos),
            "n_plants": int(groups.nunique()),
            "random_state": settings.random_state,
            "data_sha256": silver_sha,
        },
        name=REGRESSION_MODEL_NAME,
        models_dir=models_dir,
    )
    log.info(
        "Regresión %s (n=%d, %d plantas): R2=%.4f ± %.4f | RMSE=%.1f | MAE=%.1f",
        SELECTED_REGRESSION_MODEL,
        len(df_sanos),
        groups.nunique(),
        selected_row["r2_mean"],
        selected_row["r2_std"],
        selected_row["rmse_mean"],
        selected_row["mae_mean"],
    )

    return {
        "clustering_model": cluster_model_path,
        "regression_model": reg_model_path,
        "clusters_gold": clusters_gold_path,
        "regression_comparison_gold": cv_gold_path,
    }
