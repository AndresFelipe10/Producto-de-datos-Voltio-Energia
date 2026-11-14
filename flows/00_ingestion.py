"""Ingesta: fuentes de Voltio Energía -> capa Bronze.

Conserva los datos tal como llegan, calcula su huella SHA-256 y genera el reporte
de calidad automático (_quality_report.json) y los metadatos (_ingestion_metadata.json).
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from flows.common.config import settings
from flows.common.hashing import sha256_of
from flows.common.logging import get_logger
from flows.common.paths import (
    BRONZE,
    BRONZE_INVERTERS_NAME,
    BRONZE_METADATA_NAME,
    BRONZE_QUALITY_NAME,
)

log = get_logger(__name__)


def _generate_synthetic_voltio_data(n_rows: int = 300, seed: int = 42) -> pd.DataFrame:
    """Genera datos representativos de la flota de Voltio Energía cuando no hay fuente externa."""
    rng = np.random.default_rng(seed)
    plants = ["Planta_Cali_Norte", "Planta_Yumbo_Ind", "Planta_Palmira_Log", "Planta_Jamundi_Com"]
    alarms = ["Ninguna", "Aviso", "Menor", "Grave", "Critica"]
    interventions = ["Ninguna", "Limpieza de paneles", "Reinicio de inversor", "Cambio de cableado"]

    plant_col = rng.choice(plants, size=n_rows)
    capacity_map = {
        "Planta_Cali_Norte": 100.0,
        "Planta_Yumbo_Ind": 250.0,
        "Planta_Palmira_Log": 150.0,
        "Planta_Jamundi_Com": 80.0,
    }
    capacity = np.array([capacity_map[p] for p in plant_col])
    irradiance = rng.uniform(3.2, 6.5, size=n_rows).round(2)
    ambient_temp = rng.uniform(21.0, 35.0, size=n_rows).round(1)
    precipitation = np.where(rng.random(n_rows) < 0.3, rng.uniform(2.0, 45.0, size=n_rows), 0.0).round(1)
    sun_hours = (irradiance * rng.uniform(0.85, 1.05, size=n_rows)).round(2)

    # Anomalía técnica simulada (caída de rendimiento real independiente del clima)
    is_anomaly = rng.random(n_rows) < 0.22
    efficiency_factor = np.where(is_anomaly, rng.uniform(0.55, 0.78, size=n_rows), rng.uniform(0.84, 0.96, size=n_rows))
    specific_energy = (irradiance * efficiency_factor).round(2)
    pv_yield = (capacity * specific_energy).round(2)
    max_power = (capacity * efficiency_factor * rng.uniform(0.75, 0.95, size=n_rows)).round(2)
    grid_hours = np.where(is_anomaly, rng.uniform(6.0, 10.5, size=n_rows), rng.uniform(11.0, 12.5, size=n_rows)).round(2)

    # Introducir algunos faltantes realistas en temperatura para validar la imputación en Silver
    temp_with_nulls = ambient_temp.astype(object)
    null_idx = rng.choice(n_rows, size=max(1, n_rows // 20), replace=False)
    temp_with_nulls[null_idx] = None

    return pd.DataFrame({
        "RecordId": range(1, n_rows + 1),
        "PlantName": plant_col,
        "Date": pd.date_range("2026-01-01", periods=n_rows, freq="D").astype(str),
        "StringCapacity_kWp": capacity,
        "PVYield_kWh": pv_yield,
        "SpecificEnergy_kWh_kWp": specific_energy,
        "MaxPower_kW": max_power,
        "GridConnectionHours": grid_hours,
        "GlobalIrradiance_kWh_m2": irradiance,
        "AmbientTemp_C": temp_with_nulls,
        "Precipitation_mm": precipitation,
        "SunHours": sun_hours,
        "AlarmSeverity": np.where(is_anomaly, rng.choice(alarms[1:], size=n_rows), "Ninguna"),
        "InterventionType": np.where(is_anomaly, rng.choice(interventions[1:], size=n_rows), "Ninguna"),
        "GridTariff_COP_kWh": rng.choice([820.0, 860.0, 910.0], size=n_rows),
        "DispatchCost_COP": rng.choice([250000.0, 380000.0, 520000.0], size=n_rows),
        "PerformanceAnomaly": is_anomaly.astype(int),
    })


def read_source(source: str | None = None) -> pd.DataFrame:
    """Lee la fuente CSV si existe; si está vacía, genera el dataset base de Voltio Energía."""
    if source and Path(source).exists():
        return pd.read_csv(source)
    return _generate_synthetic_voltio_data(seed=settings.random_state)


def quality_report(df: pd.DataFrame) -> dict:
    """Resumen de calidad: dimensiones, tipos y faltantes por columna."""
    n_rows, n_cols = df.shape
    null_counts = df.isnull().sum()
    return {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "nulls": {col: int(val) for col, val in null_counts.items()},
        "null_pct": {
            col: float(round((val / n_rows) * 100, 2)) if n_rows > 0 else 0.0
            for col, val in null_counts.items()
        },
    }


def run(source: str | None = None, out_dir: Path = BRONZE) -> dict:
    """Ejecuta la ingesta hacia Bronze y guarda metadatos + reporte de calidad."""
    resolved_source = source or settings.inverters_source
    log.info("Iniciando ingesta de Voltio Energía. Fuente: %s", resolved_source or "sintética")
    df = read_source(resolved_source)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bronze_path = out_dir / BRONZE_INVERTERS_NAME
    df.to_csv(bronze_path, index=False)

    q_report = quality_report(df)
    (out_dir / BRONZE_QUALITY_NAME).write_text(
        json.dumps(q_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    metadata = {
        "source": resolved_source or "synthetic_voltio_seed",
        "ingested_at": datetime.now(UTC).isoformat(),
        "rows": len(df),
        "columns": list(df.columns),
        "sha256_bronze": sha256_of(bronze_path),
    }
    (out_dir / BRONZE_METADATA_NAME).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log.info("Bronze listo: %d registros guardados en %s", len(df), bronze_path)
    return metadata
