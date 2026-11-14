"""Ingeniería de datos: Bronze -> Silver para Voltio Energía.

Cada transformación es una función pura encadenada en build_silver().
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from flows.common.logging import get_logger
from flows.common.paths import (
    BRONZE,
    BRONZE_INVERTERS_NAME,
    SILVER,
    SILVER_FINAL_NAME,
    SILVER_NAME,
)

log = get_logger(__name__)

EXPECTED_COLUMNS = [
    "RecordId",
    "PlantName",
    "Date",
    "StringCapacity_kWp",
    "PVYield_kWh",
    "SpecificEnergy_kWh_kWp",
    "MaxPower_kW",
    "GridConnectionHours",
    "GlobalIrradiance_kWh_m2",
    "AmbientTemp_C",
    "Precipitation_mm",
    "SunHours",
    "AlarmSeverity",
    "InterventionType",
    "GridTariff_COP_kWh",
    "DispatchCost_COP",
    "PerformanceAnomaly",
]

ALARM_LEVELS = ["Ninguna", "Aviso", "Menor", "Grave", "Critica"]


def validate_bronze(df: pd.DataFrame) -> pd.DataFrame:
    """Verifica que existan las columnas requeridas y que no haya RecordId duplicados."""
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas en Bronze: {sorted(missing)}")
    if df["RecordId"].duplicated().any():
        raise ValueError("Existen identificadores RecordId duplicados en Bronze.")
    return df.copy()


def cast_types(df: pd.DataFrame) -> pd.DataFrame:
    """Asegura los tipos numéricos y de texto esperados."""
    out = df.copy()
    out["RecordId"] = out["RecordId"].astype(int)
    out["PerformanceAnomaly"] = out["PerformanceAnomaly"].astype(int)
    float_cols = [
        "StringCapacity_kWp",
        "PVYield_kWh",
        "SpecificEnergy_kWh_kWp",
        "MaxPower_kW",
        "GridConnectionHours",
        "GlobalIrradiance_kWh_m2",
        "AmbientTemp_C",
        "Precipitation_mm",
        "SunHours",
        "GridTariff_COP_kWh",
        "DispatchCost_COP",
    ]
    for col in float_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    return out


def add_efficiency_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula rendimiento esperado (kWh), Performance Ratio (PR) y pérdida energética."""
    out = df.copy()
    # Energía teórica esperada considerando factor estándar de sistema 0.90
    out["ExpectedYield_kWh"] = (
        out["StringCapacity_kWp"] * out["GlobalIrradiance_kWh_m2"] * 0.90
    ).round(2)
    out["PerformanceRatio"] = (
        out["SpecificEnergy_kWh_kWp"] / out["GlobalIrradiance_kWh_m2"]
    ).round(4)
    out["LostEnergy_kWh"] = np.maximum(0.0, out["ExpectedYield_kWh"] - out["PVYield_kWh"]).round(2)
    return out


def add_financial_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula el costo de energía no generada (COP) y si justifica despacho técnico."""
    out = df.copy()
    out["UnproducedEnergyCost_COP"] = (out["LostEnergy_kWh"] * out["GridTariff_COP_kWh"]).round(2)
    out["RequiresDispatch"] = np.where(
        out["UnproducedEnergyCost_COP"] >= (out["DispatchCost_COP"] * 0.25),
        "Dispatch",
        "Monitor",
    )
    return out


def add_cleaning_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clasifica si hubo limpieza natural por lluvia (precipitación >= 5 mm)."""
    out = df.copy()
    out["NaturalRainCleaning"] = np.where(out["Precipitation_mm"] >= 5.0, "RainCleaned", "Dry")
    return out


def impute_ambient_temp(df: pd.DataFrame) -> pd.DataFrame:
    """Imputa AmbientTemp_C por promedio de cada planta para EDA; conserva AmbientTempOriginal."""
    out = df.copy()
    out["AmbientTempOriginal"] = out["AmbientTemp_C"]
    out["TempImputada"] = out["AmbientTemp_C"].isna()
    plant_means = out.groupby("PlantName")["AmbientTemp_C"].transform("mean")
    global_mean = out["AmbientTemp_C"].mean()
    out["AmbientTemp_C"] = out["AmbientTemp_C"].fillna(plant_means).fillna(global_mean)
    return out


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Codifica severidad de alarma y estado de lluvia con mapas fijos."""
    out = df.copy()
    alarm_map = {lvl: idx for idx, lvl in enumerate(ALARM_LEVELS)}
    out["NAlarmSeverity"] = out["AlarmSeverity"].map(alarm_map).fillna(0).astype(int)
    out["NRainCleaning"] = out["NaturalRainCleaning"].map({"Dry": 0, "RainCleaned": 1}).astype(int)
    return out


def drop_original_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Devuelve una copia solo numérica eliminando columnas de texto originales."""
    cols_to_drop = [
        "PlantName",
        "Date",
        "AlarmSeverity",
        "InterventionType",
        "RequiresDispatch",
        "NaturalRainCleaning",
    ]
    existing = [c for c in cols_to_drop if c in df.columns]
    return df.drop(columns=existing).copy()


def validate_silver(df: pd.DataFrame) -> pd.DataFrame:
    """Valida que las columnas críticas de Silver no tengan valores nulos."""
    required_non_null = [
        "RecordId",
        "PlantName",
        "StringCapacity_kWp",
        "PVYield_kWh",
        "SpecificEnergy_kWh_kWp",
        "GlobalIrradiance_kWh_m2",
        "AmbientTemp_C",
        "PerformanceRatio",
        "UnproducedEnergyCost_COP",
        "PerformanceAnomaly",
    ]
    for col in required_non_null:
        if df[col].isna().any():
            raise ValueError(f"La columna '{col}' contiene valores nulos en Silver.")
    return df


def build_silver(bronze: pd.DataFrame) -> pd.DataFrame:
    """Cadena completa de ingeniería de datos de Bronze a Silver."""
    return (
        bronze.pipe(validate_bronze)
        .pipe(cast_types)
        .pipe(add_efficiency_features)
        .pipe(add_financial_features)
        .pipe(add_cleaning_features)
        .pipe(impute_ambient_temp)
        .pipe(encode_categoricals)
    )


def run(in_dir: Path = BRONZE, out_dir: Path = SILVER) -> Path:
    bronze = pd.read_csv(Path(in_dir) / BRONZE_INVERTERS_NAME)
    silver = validate_silver(build_silver(bronze))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    silver_path = out_dir / SILVER_NAME
    silver.to_parquet(silver_path, index=False)
    drop_original_columns(silver).to_parquet(out_dir / SILVER_FINAL_NAME, index=False)
    log.info("Silver listo: %d filas, %d columnas", *silver.shape)
    return silver_path
