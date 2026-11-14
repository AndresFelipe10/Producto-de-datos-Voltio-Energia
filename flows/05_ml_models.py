"""Modelado ML: Silver -> modelo predictivo de caídas de rendimiento para Voltio Energía."""
from __future__ import annotations

import json
import platform
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from flows.common.config import settings
from flows.common.hashing import sha256_of
from flows.common.logging import get_logger
from flows.common.paths import MODELS, SILVER, SILVER_NAME

log = get_logger(__name__)

TARGET = "PerformanceAnomaly"
NUM_FEATURES = [
    "StringCapacity_kWp",
    "GlobalIrradiance_kWh_m2",
    "AmbientTemp_C",
    "Precipitation_mm",
    "SunHours",
    "MaxPower_kW",
    "GridConnectionHours",
]
CAT_FEATURES = ["PlantName", "NaturalRainCleaning"]
ALARM_CAT = ["AlarmSeverity"]
CANDIDATE_COLUMNS = NUM_FEATURES + CAT_FEATURES + ALARM_CAT
PRIMARY_METRIC = "roc_auc"
SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]

# Decisiones congeladas para el modelo productivo de Voltio Energía
MODEL_NAME = "voltio_anomaly_model_v1"
FINAL_ESTIMATOR = "forest"
FINAL_PARAMS = {
    "model__n_estimators": 200,
    "model__max_depth": 6,
    "model__min_samples_leaf": 2,
}
USE_ALARM_FEATURES = False
THRESHOLD = 0.5


def load_dataset(path: Path | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Lee Silver y usa AmbientTempOriginal (con NaN) para imputar dentro del Pipeline."""
    df = pd.read_parquet(Path(path) if path else SILVER / SILVER_NAME)
    X = df[CANDIDATE_COLUMNS].copy()
    X["AmbientTemp_C"] = df["AmbientTempOriginal"]
    return X, df[TARGET].astype(int)


def split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float | None = None,
    random_state: int | None = None,
):
    """División entrenamiento/prueba estratificada y reproducible."""
    ts = settings.test_size if test_size is None else test_size
    rs = settings.random_state if random_state is None else random_state
    return train_test_split(X, y, test_size=ts, random_state=rs, stratify=y)


class GroupTempImputer(BaseEstimator, TransformerMixin):
    """Imputa AmbientTemp_C con el promedio por planta aprendido SOLO en fit()."""

    def __init__(self, group_cols=("PlantName",), target="AmbientTemp_C"):
        self.group_cols = group_cols
        self.target = target

    def fit(self, X, y=None):
        cols = list(self.group_cols)
        self.group_means_ = X.groupby(cols)[self.target].mean()
        self.global_mean_ = float(X[self.target].mean())
        return self

    def transform(self, X):
        X = X.copy()
        cols = list(self.group_cols)
        means = self.group_means_.rename("_fill").reset_index()
        fill = X[cols].merge(means, on=cols, how="left")["_fill"].to_numpy(dtype=float)
        fill = np.where(np.isnan(fill), self.global_mean_, fill)
        X[self.target] = X[self.target].fillna(pd.Series(fill, index=X.index))
        return X


def build_pipeline(model, num_features=None, cat_features=None) -> Pipeline:
    """Construye el Pipeline completo: GroupTempImputer -> ColumnTransformer -> modelo."""
    num_features = NUM_FEATURES if num_features is None else num_features
    cat_features = CAT_FEATURES if cat_features is None else cat_features

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5)),
    ])
    prep = ColumnTransformer(
        [("num", num_pipe, num_features), ("cat", cat_pipe, cat_features)],
        sparse_threshold=0,
    )
    return Pipeline([
        ("temp_imputer", GroupTempImputer(group_cols=("PlantName",))),
        ("prep", prep),
        ("model", model),
    ])


def get_candidates(random_state: int = 42) -> dict:
    """Diccionario de modelos candidatos con semilla fija."""
    return {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logreg": LogisticRegression(max_iter=1000, random_state=random_state),
        "tree": DecisionTreeClassifier(max_depth=4, random_state=random_state),
        "forest": RandomForestClassifier(
            n_estimators=200, random_state=random_state, n_jobs=-1
        ),
        "hgb": HistGradientBoostingClassifier(random_state=random_state),
        "knn": KNeighborsClassifier(),
    }


def cross_validate_candidates(
    X: pd.DataFrame,
    y: pd.Series,
    num_features=None,
    cat_features=None,
    random_state: int | None = None,
    cv_folds: int | None = None,
) -> pd.DataFrame:
    """Evalúa todos los candidatos con validación cruzada estratificada."""
    rs = settings.random_state if random_state is None else random_state
    folds = settings.cv_folds if cv_folds is None else cv_folds
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=rs)

    rows = []
    for name, model in get_candidates(rs).items():
        pipe = build_pipeline(model, num_features, cat_features)
        res = cross_validate(
            pipe, X, y, cv=cv, scoring=SCORING, return_train_score=True, error_score="raise"
        )
        rows.append({
            "model": name,
            "roc_auc_mean": float(np.mean(res["test_roc_auc"])),
            "roc_auc_std": float(np.std(res["test_roc_auc"])),
            "f1_mean": float(np.mean(res["test_f1"])),
            "accuracy_mean": float(np.mean(res["test_accuracy"])),
            "train_roc_auc_mean": float(np.mean(res["train_roc_auc"])),
        })
    return pd.DataFrame(rows).sort_values(by="roc_auc_mean", ascending=False).reset_index(drop=True)


def evaluate_on_test(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, threshold: float = 0.5) -> dict:
    """Evalúa una única vez sobre el conjunto de prueba."""
    proba = pipeline.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "n_test": len(y_test),
    }


def train_final(X: pd.DataFrame, y: pd.Series) -> Pipeline:
    """Entrena el pipeline definitivo con las decisiones congeladas."""
    cat_cols = CAT_FEATURES + (ALARM_CAT if USE_ALARM_FEATURES else [])
    model = get_candidates(settings.random_state)[FINAL_ESTIMATOR]
    pipe = build_pipeline(model, NUM_FEATURES, cat_cols).set_params(**FINAL_PARAMS)
    return pipe.fit(X, y)


def save_model(
    pipeline: Pipeline,
    metadata: dict,
    name: str = MODEL_NAME,
    models_dir: Path = MODELS,
) -> Path:
    """Guarda el modelo (.joblib) junto con sus metadatos (.metadata.json)."""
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
        "model_sha256": sha256_of(model_path),
    }
    (models_dir / f"{name}.metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    log.info("Modelo guardado en %s", model_path)
    return model_path


def load_model(path: Path) -> tuple[Pipeline, dict]:
    """Carga el pipeline y verifica compatibilidad de versión de scikit-learn."""
    path = Path(path)
    pipeline = joblib.load(path)
    meta = json.loads(path.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    if meta.get("sklearn_version") != sklearn.__version__:
        log.warning(
            "Modelo entrenado con scikit-learn %s; versión actual %s",
            meta.get("sklearn_version"),
            sklearn.__version__,
        )
    return pipeline, meta


def predict(pipeline: Pipeline, X: pd.DataFrame, threshold: float = THRESHOLD) -> pd.DataFrame:
    """Devuelve DataFrame con probabilidad de anomalía y predicción binaria (0/1)."""
    proba = pipeline.predict_proba(X)[:, 1]
    return pd.DataFrame({
        "proba_anomaly": proba,
        "pred": (proba >= threshold).astype(int),
    }, index=X.index)


def run(in_dir: Path | None = None, models_dir: Path = MODELS) -> Path:
    """Ejecuta evaluación honesta en test, reentrena con todos los datos y guarda el modelo."""
    silver_file = (Path(in_dir) if in_dir else SILVER) / SILVER_NAME
    X, y = load_dataset(silver_file)
    X_tr, X_te, y_tr, y_te = split(X, y)

    pipe_eval = train_final(X_tr, y_tr)
    test_metrics = evaluate_on_test(pipe_eval, X_te, y_te, threshold=THRESHOLD)
    log.info("Métricas en conjunto de prueba: %s", test_metrics)

    final_pipe = train_final(X, y)
    metadata = {
        "estimator": FINAL_ESTIMATOR,
        "params": FINAL_PARAMS,
        "num_features": NUM_FEATURES,
        "cat_features": CAT_FEATURES + (ALARM_CAT if USE_ALARM_FEATURES else []),
        "target": TARGET,
        "threshold": THRESHOLD,
        "random_state": settings.random_state,
        "n_train": len(X),
        "data_sha256": sha256_of(silver_file),
        "test_metrics": test_metrics,
    }
    return save_model(final_pipe, metadata, models_dir=models_dir)
