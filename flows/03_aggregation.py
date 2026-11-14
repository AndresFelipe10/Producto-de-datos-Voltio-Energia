"""Agregaciones: Silver -> Gold para reportes gerenciales de Voltio Energía."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy import stats

from flows.common.logging import get_logger
from flows.common.paths import GOLD, SILVER, SILVER_NAME

log = get_logger(__name__)


def performance_by_plant(df: pd.DataFrame) -> pd.DataFrame:
    """Tasa de anomalías, Performance Ratio medio y pérdida financiera total por planta."""
    out = (
        df.groupby("PlantName")
        .agg(
            anomaly_rate=("PerformanceAnomaly", "mean"),
            avg_pr=("PerformanceRatio", "mean"),
            total_lost_cop=("UnproducedEnergyCost_COP", "sum"),
            records=("PerformanceAnomaly", "count"),
        )
        .reset_index()
    )
    out.columns = [str(c) for c in out.columns]
    return out


def anomaly_by_alarm_severity(df: pd.DataFrame) -> pd.DataFrame:
    """Tasa de anomalías y conteo según gravedad de la alarma en FusionSolar."""
    out = (
        df.groupby("AlarmSeverity")["PerformanceAnomaly"]
        .agg(["mean", "sum", "count"])
        .reset_index()
    )
    out.columns = [str(c) for c in out.columns]
    return out


def chi2_alarm_anomaly(df: pd.DataFrame) -> dict:
    """Prueba Chi-cuadrado de independencia entre AlarmSeverity y PerformanceAnomaly."""
    tabla = pd.crosstab(df["AlarmSeverity"], df["PerformanceAnomaly"])
    chi2, p_val, dof, _ = stats.chi2_contingency(tabla)
    return {"chi2": float(chi2), "p_value": float(p_val), "dof": int(dof)}


def outlier_mask_iqr(s: pd.Series) -> pd.Series:
    """Devuelve máscara booleana de valores atípicos según regla 1.5 * IQR."""
    q25, q75 = s.quantile([0.25, 0.75])
    iqr = q75 - q25
    lower = q25 - 1.5 * iqr
    upper = q75 + 1.5 * iqr
    return (s < lower) | (s > upper)


def outlier_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Resumen de atípicos en energía específica, irradiancia y costo de energía no generada."""
    cols = ["SpecificEnergy_kWh_kWp", "GlobalIrradiance_kWh_m2", "UnproducedEnergyCost_COP"]
    rows = []
    for col in cols:
        mask = outlier_mask_iqr(df[col].dropna())
        rows.append({
            "variable": col,
            "n_outliers": int(mask.sum()),
            "pct_outliers": float(round(mask.mean() * 100, 2)),
        })
    return pd.DataFrame(rows)


def run(in_dir: Path | None = None, out_dir: Path = GOLD) -> Path:
    df = pd.read_parquet((Path(in_dir) if in_dir else SILVER) / SILVER_NAME)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "performance_by_plant": performance_by_plant(df),
        "anomaly_by_alarm_severity": anomaly_by_alarm_severity(df),
        "outlier_summary": outlier_summary(df),
    }
    for name, table in tables.items():
        table.to_parquet(out_dir / f"{name}.parquet", index=False)

    (out_dir / "chi2_alarm_anomaly.json").write_text(
        json.dumps(chi2_alarm_anomaly(df), indent=2), encoding="utf-8"
    )
    log.info("Gold listo: %d tablas generadas en %s", len(tables) + 1, out_dir)
    return out_dir
