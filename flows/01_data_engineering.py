"""Ingeniería de datos: capa Bronze -> capa Silver para Voltio Energía.

Todas las transformaciones son funciones puras (no mutan la entrada) encadenadas
mediante `.pipe()` con contratos de validación explícitos.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from flows.common.config import settings
from flows.common.logging import get_logger
from flows.common.paths import (
    BRONZE,
    BRONZE_ALARMAS_FALLAS_NAME,
    BRONZE_CR_SIENA_P1_NAME,
    BRONZE_CR_SIENA_P2_NAME,
    BRONZE_HOTEL_VILLA_DEL_MAR_NAME,
    BRONZE_INFORME_INVERSORES_NAME,
    BRONZE_INFORME_PLANTAS_MENSUAL_NAME,
    BRONZE_INVENTARIO_INVERSORES_NAME,
    SILVER,
    SILVER_CR_SIENA_NAME,
    SILVER_FLOTA_MENSUAL_NAME,
    SILVER_HOTEL_VILLA_DEL_MAR_NAME,
    SILVER_INVERSORES_NAME,
)

log = get_logger(__name__)

EXPECTED_INVERTER_PERF_COLS = {
    "Nombre de la central",
    "Nombre del dispositivo",
    "Capacidad total de las cadenas (kWp)",
    "Rendimiento (kWh)",
    "Energía específica (kWh/kWp)",
    "Potencia máxima de CA(kW)",
    "Duración de conexión a la red (h)",
}

EXPECTED_INVENTORY_COLS = {
    "Estado del dispositivo",
    "Nombre del dispositivo",
    "Nombre de la planta",
    "Tipo de dispositivo",
    "Versión de software",
    "Número SN",
    "Modelo",
}

EXPECTED_ALARMS_COLS = {
    "Gravedad de la alarma",
    "Nombre de la planta",
    "ID de la alarma",
    "Nombre de la alarma",
}

TRIFASICO_SERIES = {"M2", "M3", "MGL0"}
MONOFASICO_SERIES = {"L1", "LC0"}

RESIDENTIAL_PATTERNS = re.compile(
    r"^(CR\b|C\.R\b|CR-|APARTAESTUDIOS\b|Casa\b|Torres\b|Llanos\b)|Casa\s+",
    flags=re.IGNORECASE,
)

CR_SIENA_RELEASE_DATE = pd.Timestamp("2026-09-13")
CR_SIENA_OUTLIER_DATE = pd.Timestamp("2026-08-10")


def _clean_text_series(series: pd.Series) -> pd.Series:
    """Limpia espacios y marcadores vacíos ('\\t--', '--') en columnas de texto."""
    cleaned = series.astype("string").str.strip()
    return cleaned.replace({"--": pd.NA, "": pd.NA})


def validate_inverter_perf(df: pd.DataFrame) -> pd.DataFrame:
    """Valida el contrato de columnas y unicidad de la tabla de rendimiento de inversores."""
    missing = EXPECTED_INVERTER_PERF_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas en informe_inversores: {sorted(missing)}")
    out = df.copy()
    out["Nombre de la central"] = out["Nombre de la central"].astype(str).str.strip()
    out["Nombre del dispositivo"] = out["Nombre del dispositivo"].astype(str).str.strip()
    if out.duplicated(subset=["Nombre de la central", "Nombre del dispositivo"]).any():
        raise ValueError("Existen pares (planta, dispositivo) duplicados en informe_inversores.")
    return out


def validate_inventory(df: pd.DataFrame) -> pd.DataFrame:
    """Valida el contrato de columnas de INVERSORES.xlsx."""
    missing = EXPECTED_INVENTORY_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas en inventario_inversores: {sorted(missing)}")
    out = df.copy()
    for col in [
        "Estado del dispositivo",
        "Nombre del dispositivo",
        "Nombre de la planta",
        "Tipo de dispositivo",
    ]:
        out[col] = out[col].astype(str).str.strip()
    return out


def validate_alarms(df: pd.DataFrame) -> pd.DataFrame:
    """Valida el contrato de columnas de ALARMAS DE FALLAS.xlsx."""
    missing = EXPECTED_ALARMS_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas en alarmas_fallas: {sorted(missing)}")
    out = df.copy()
    out["Nombre de la planta"] = out["Nombre de la planta"].astype(str).str.strip()
    return out


def normalize_inverter_perf(df: pd.DataFrame) -> pd.DataFrame:
    """Renombra columnas a snake_case y castea métricas numéricas de rendimiento."""
    out = df.rename(
        columns={
            "Nombre de la central": "nombre_central",
            "Nombre del dispositivo": "nombre_dispositivo",
            "Capacidad total de las cadenas (kWp)": "capacidad_kwp",
            "Rendimiento (kWh)": "rendimiento_kwh",
            "Energía específica (kWh/kWp)": "energia_especifica_kwh_kwp",
            "Potencia máxima de CA(kW)": "potencia_max_ca_kw",
            "Duración de conexión a la red (h)": "duracion_conexion_h",
        }
    ).copy()
    numeric_cols = [
        "capacidad_kwp",
        "rendimiento_kwh",
        "energia_especifica_kwh_kwp",
        "potencia_max_ca_kw",
        "duracion_conexion_h",
    ]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    return out


def merge_inverter_inventory(df_perf: pd.DataFrame, df_inventory: pd.DataFrame) -> pd.DataFrame:
    """Cruce exacto 1 a 1 de rendimiento de inversores con metadatos de INVERSORES.xlsx."""
    inv_only = df_inventory[df_inventory["Tipo de dispositivo"] == "Inversor"].copy()
    inv_meta = inv_only.rename(
        columns={
            "Nombre de la planta": "nombre_central",
            "Nombre del dispositivo": "nombre_dispositivo",
            "Estado del dispositivo": "estado_dispositivo",
            "Modelo": "modelo",
            "Número SN": "numero_sn",
            "Versión de software": "version_software",
            "Equipo superior": "equipo_superior",
            "Dispositivo de comunicación": "dispositivo_comunicacion",
        }
    )[
        [
            "nombre_central",
            "nombre_dispositivo",
            "estado_dispositivo",
            "modelo",
            "numero_sn",
            "version_software",
            "equipo_superior",
            "dispositivo_comunicacion",
        ]
    ]
    for col in ["modelo", "numero_sn", "version_software", "equipo_superior", "dispositivo_comunicacion"]:
        inv_meta[col] = _clean_text_series(inv_meta[col])

    merged = df_perf.merge(
        inv_meta,
        on=["nombre_central", "nombre_dispositivo"],
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if (merged["_merge"] != "both").any():
        orphans = merged[merged["_merge"] != "both"][["nombre_central", "nombre_dispositivo", "_merge"]]
        raise ValueError(f"Cruce 1 a 1 incompleto entre rendimiento e inventario:\n{orphans}")
    return merged.drop(columns=["_merge"])


def extract_model_specs(df: pd.DataFrame) -> pd.DataFrame:
    """Extrae potencia nominal CA (kW), serie del modelo y arquitectura trifásica/monofásica."""
    out = df.copy()
    kw_ac = out["modelo"].str.extract(r"-(\d+(?:\.\d+)?)K", expand=False)
    out["kw_nominal_ac"] = pd.to_numeric(kw_ac, errors="coerce").astype(float)
    if out["kw_nominal_ac"].isna().any():
        bad = out.loc[out["kw_nominal_ac"].isna(), "modelo"].unique().tolist()
        raise ValueError(f"No fue posible extraer kw_nominal_ac para los modelos: {bad}")

    out["serie_modelo"] = out["modelo"].str.extract(r"-([A-Z0-9]+)$", expand=False)
    is_tri = out["serie_modelo"].isin(TRIFASICO_SERIES)
    is_mono = out["serie_modelo"].isin(MONOFASICO_SERIES)
    if (~(is_tri | is_mono)).any():
        unknown = out.loc[~(is_tri | is_mono), "serie_modelo"].unique().tolist()
        raise ValueError(f"Series de modelo Huawei no clasificadas: {unknown}")
    out["es_trifasico"] = is_tri.astype(int)
    return out


def add_sensor_indicators(df: pd.DataFrame, df_inventory: pd.DataFrame) -> pd.DataFrame:
    """Agrega indicadores de sensores de energía (medidores exportación/importación) por planta."""
    sensors = df_inventory[
        df_inventory["Tipo de dispositivo"].str.contains("Sensor de energía", case=False, na=False)
    ].copy()

    if sensors.empty:
        sensor_agg = pd.DataFrame(columns=["nombre_central", "n_sensores", "sensores_offline"])
    else:
        sensors["is_offline"] = sensors["Estado del dispositivo"] != "En ejecución"
        sensor_agg = (
            sensors.groupby("Nombre de la planta", as_index=False)
            .agg(
                n_sensores=("Nombre del dispositivo", "count"),
                sensores_offline=("is_offline", "sum"),
            )
            .rename(columns={"Nombre de la planta": "nombre_central"})
        )

    out = df.merge(sensor_agg, on="nombre_central", how="left")
    out["n_sensores"] = out["n_sensores"].fillna(0).astype(int)
    out["sensores_offline"] = out["sensores_offline"].fillna(0).astype(int)
    out["tiene_sensor_energia"] = out["n_sensores"] > 0
    out["sensor_energia_offline"] = out["sensores_offline"] > 0
    return out


def add_alarm_indicators(df: pd.DataFrame, df_alarms: pd.DataFrame) -> pd.DataFrame:
    """Cruza alarmas activas por planta manteniendo granularidad de inversor."""
    if df_alarms.empty:
        out = df.copy()
        out["tiene_alarma_activa"] = False
        out["id_alarma"] = pd.Series(pd.NA, index=out.index, dtype="string")
        out["nombre_alarma"] = pd.Series(pd.NA, index=out.index, dtype="string")
        out["gravedad_alarma"] = pd.Series(pd.NA, index=out.index, dtype="string")
        return out

    alarms_agg = (
        df_alarms.groupby("Nombre de la planta", as_index=False)
        .agg(
            id_alarma=("ID de la alarma", lambda s: ", ".join(sorted({str(v) for v in s.dropna()}))),
            nombre_alarma=(
                "Nombre de la alarma",
                lambda s: "; ".join(sorted({str(v).strip() for v in s.dropna()})),
            ),
            gravedad_alarma=(
                "Gravedad de la alarma",
                lambda s: ", ".join(sorted({str(v).strip() for v in s.dropna()})),
            ),
        )
        .rename(columns={"Nombre de la planta": "nombre_central"})
    )
    out = df.merge(alarms_agg, on="nombre_central", how="left")
    out["tiene_alarma_activa"] = out["id_alarma"].notna()
    for col in ["id_alarma", "nombre_alarma", "gravedad_alarma"]:
        out[col] = out[col].astype("string")
    return out


def add_operational_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Crea variables normalizadas por tiempo operativo y capacidad instalada (elimina sesgo YTD)."""
    out = df.copy()
    valid_kwp = out["capacidad_kwp"].notna() & (out["capacidad_kwp"] > 0)
    valid_hrs = out["duracion_conexion_h"].notna() & (out["duracion_conexion_h"] > 0)

    out["indice_aprovechamiento_dc"] = np.where(
        valid_kwp, out["potencia_max_ca_kw"] / out["capacidad_kwp"], np.nan
    )
    out["indice_aprovechamiento_ac"] = out["potencia_max_ca_kw"] / out["kw_nominal_ac"]
    out["ratio_dc_ac"] = np.where(valid_kwp, out["capacidad_kwp"] / out["kw_nominal_ac"], np.nan)
    out["eficiencia_horaria"] = np.where(
        valid_kwp & valid_hrs,
        out["energia_especifica_kwh_kwp"] / out["duracion_conexion_h"],
        np.nan,
    )
    out["eficiencia_horaria_ac"] = np.where(
        valid_hrs,
        out["rendimiento_kwh"] / (out["kw_nominal_ac"] * out["duracion_conexion_h"]),
        np.nan,
    )
    out["potencia_media_operativa_kw"] = np.where(
        valid_hrs, out["rendimiento_kwh"] / out["duracion_conexion_h"], np.nan
    )
    return out


def add_client_segment(df: pd.DataFrame) -> pd.DataFrame:
    """Clasifica cada planta en Conjunto Residencial, Empresa Comercial o Empresa Industrial."""
    out = df.copy()
    plant_capacity = (
        out.groupby("nombre_central")
        .agg(
            planta_kwp=("capacidad_kwp", lambda s: s.fillna(0).sum()),
            planta_kw_ac=("kw_nominal_ac", "sum"),
        )
        .reset_index()
    )
    plant_capacity["escala_kw"] = np.where(
        plant_capacity["planta_kwp"] > 0,
        plant_capacity["planta_kwp"],
        plant_capacity["planta_kw_ac"],
    )

    def _classify(row: pd.Series) -> str:
        name = str(row["nombre_central"])
        if RESIDENTIAL_PATTERNS.search(name):
            return "Conjunto Residencial"
        if float(row["escala_kw"]) >= 50.0:
            return "Empresa Industrial"
        return "Empresa Comercial"

    plant_capacity["segmento_cliente"] = plant_capacity.apply(_classify, axis=1)
    return out.merge(
        plant_capacity[["nombre_central", "segmento_cliente"]],
        on="nombre_central",
        how="left",
    )


def add_quality_flags(
    df: pd.DataFrame,
    min_connection_hours: float | None = None,
    clipping_dc_threshold: float | None = None,
    clipping_ac_threshold: float | None = None,
) -> pd.DataFrame:
    """Genera banderas explícitas de calidad de datos, recorte de potencia y aptitud ML."""
    min_hrs = settings.min_connection_hours if min_connection_hours is None else min_connection_hours
    dc_thr = settings.clipping_dc_threshold if clipping_dc_threshold is None else clipping_dc_threshold
    ac_thr = settings.clipping_ac_threshold if clipping_ac_threshold is None else clipping_ac_threshold

    out = df.copy()
    out["kwp_valido"] = out["capacidad_kwp"].notna() & (out["capacidad_kwp"] > 0)
    out["inversor_en_linea"] = out["estado_dispositivo"] == "En ejecución"
    dc_clipped = (out["indice_aprovechamiento_dc"] < dc_thr).fillna(False)
    ac_clipped = (out["indice_aprovechamiento_ac"] < ac_thr).fillna(False)
    out["posible_recorte_potencia"] = dc_clipped | ac_clipped
    out["horas_suficientes"] = out["duracion_conexion_h"] >= min_hrs
    out["apto_entrenamiento"] = (
        out["kwp_valido"]
        & out["inversor_en_linea"]
        & (~out["tiene_alarma_activa"])
        & (~out["posible_recorte_potencia"])
        & out["horas_suficientes"]
    )
    return out


def validate_inversores_silver(df: pd.DataFrame) -> pd.DataFrame:
    """Valida invariantes críticos de la tabla maestra de inversores."""
    required_non_null = [
        "nombre_central",
        "nombre_dispositivo",
        "rendimiento_kwh",
        "potencia_max_ca_kw",
        "duracion_conexion_h",
        "kw_nominal_ac",
        "es_trifasico",
        "segmento_cliente",
        "kwp_valido",
        "apto_entrenamiento",
    ]
    for col in required_non_null:
        if df[col].isna().any():
            raise ValueError(f"Columna crítica '{col}' contiene nulos en inversores_silver.")
    valid = df[df["kwp_valido"]]
    if valid["eficiencia_horaria"].isna().any():
        raise ValueError("Existen nulos en 'eficiencia_horaria' para registros con kwp_valido=True.")
    return df


def build_inversores_silver(
    df_perf: pd.DataFrame,
    df_inventory: pd.DataFrame,
    df_alarms: pd.DataFrame,
) -> pd.DataFrame:
    """Construye la tabla maestra de inversores encadenando funciones puras."""
    inv_clean = validate_inventory(df_inventory)
    alm_clean = validate_alarms(df_alarms)
    return (
        df_perf.pipe(validate_inverter_perf)
        .pipe(normalize_inverter_perf)
        .pipe(merge_inverter_inventory, inv_clean)
        .pipe(extract_model_specs)
        .pipe(add_sensor_indicators, inv_clean)
        .pipe(add_alarm_indicators, alm_clean)
        .pipe(add_operational_metrics)
        .pipe(add_client_segment)
        .pipe(add_quality_flags)
        .pipe(validate_inversores_silver)
    )


def _drop_empty_or_zero_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Descarta columnas 100 % nulas o 100 % en cero."""
    keep_cols = []
    for col in df.columns:
        series = df[col]
        if series.isna().all():
            continue
        if pd.api.types.is_numeric_dtype(series) and (series.fillna(0) == 0).all():
            continue
        keep_cols.append(col)
    return df[keep_cols].copy()


def build_flota_mensual_silver(df: pd.DataFrame) -> pd.DataFrame:
    """Limpia la serie mensual de flota (2026-01 a 2026-11) y calcula KPIs derivados."""
    out = _drop_empty_or_zero_columns(df)
    rename_map = {
        "Tiempo estadístico": "periodo",
        "Capacidad total de las cadenas (kWp)": "capacidad_kwp",
        "Rendimiento FV (kWh)": "rendimiento_fv_kwh",
        "Rendimiento del inversor (kWh)": "rendimiento_inversor_kwh",
        "Energía exportada (kWh)": "energia_exportada_kwh",
        "Importación (kWh)": "importacion_kwh",
        "Energía específica (kWh/kWp)": "energia_especifica_kwh_kwp",
        "Consumo (kWh)": "consumo_kwh",
        "Autoconsumo (kWh)": "autoconsumo_kwh",
        "Potencia máxima (kW)": "potencia_max_kw",
        "CO₂ evitado (t)": "co2_evitado_ton",
        "Ahorro estándar de carbono (t)": "ahorro_carbono_ton",
        "Ingresos ($)": "ingresos_cop",
    }
    out = out.rename(columns={k: v for k, v in rename_map.items() if k in out.columns})
    out["periodo"] = out["periodo"].astype(str).str.strip()
    out["fecha_mes"] = pd.to_datetime(out["periodo"] + "-01", format="%Y-%m-%d")
    out = out.sort_values("fecha_mes").reset_index(drop=True)

    out["tarifa_implicita_cop_kwh"] = out["ingresos_cop"] / out["rendimiento_fv_kwh"]
    out["ingresos_por_kwp_mes"] = out["ingresos_cop"] / out["capacidad_kwp"]
    out["tasa_autoconsumo_pct"] = (out["autoconsumo_kwh"] / out["rendimiento_fv_kwh"]) * 100.0
    out["cobertura_solar_pct"] = (out["autoconsumo_kwh"] / out["consumo_kwh"]) * 100.0
    return out


def build_cr_siena_silver(df_p1: pd.DataFrame, df_p2: pd.DataFrame) -> pd.DataFrame:
    """Unifica ambos reportes diarios de CR Siena y etiqueta fase limitada vs liberada."""
    combined = pd.concat([df_p1.copy(), df_p2.copy()], ignore_index=True)
    out = _drop_empty_or_zero_columns(combined)
    rename_map = {
        "Tiempo estadístico": "fecha",
        "Capacidad total de las cadenas (kWp)": "capacidad_kwp",
        "Rendimiento FV (kWh)": "rendimiento_fv_kwh",
        "Rendimiento del inversor (kWh)": "rendimiento_inversor_kwh",
        "Energía acumulativa (kWh)": "energia_acumulativa_kwh",
        "Energía específica (kWh/kWp)": "energia_especifica_kwh_kwp",
        "Potencia máxima (kW)": "potencia_max_kw",
        "CO₂ evitado (t)": "co2_evitado_ton",
        "Ahorro estándar de carbono (t)": "ahorro_carbono_ton",
    }
    out = out.rename(columns={k: v for k, v in rename_map.items() if k in out.columns})
    out["fecha"] = pd.to_datetime(out["fecha"])
    out = out.sort_values("fecha").drop_duplicates(subset=["fecha"]).reset_index(drop=True)

    out["eficiencia_diaria_kwh_kwp"] = out["rendimiento_fv_kwh"] / out["capacidad_kwp"]
    out["fase"] = np.where(out["fecha"] < CR_SIENA_RELEASE_DATE, "limitada", "liberada")
    out["dia_atipico"] = out["fecha"] == CR_SIENA_OUTLIER_DATE
    return out


def build_hotel_villa_del_mar_silver(df: pd.DataFrame) -> pd.DataFrame:
    """Limpia la serie diaria de Hotel Villa del Mar (oct-2026) y calcula métricas comerciales."""
    out = _drop_empty_or_zero_columns(df)
    rename_map = {
        "Tiempo estadístico": "fecha",
        "Capacidad total de las cadenas (kWp)": "capacidad_kwp",
        "Rendimiento FV (kWh)": "rendimiento_fv_kwh",
        "Rendimiento del inversor (kWh)": "rendimiento_inversor_kwh",
        "Energía acumulativa (kWh)": "energia_acumulativa_kwh",
        "Energía exportada (kWh)": "energia_exportada_kwh",
        "Importación (kWh)": "importacion_kwh",
        "Energía específica (kWh/kWp)": "energia_especifica_kwh_kwp",
        "Consumo (kWh)": "consumo_kwh",
        "Autoconsumo (kWh)": "autoconsumo_kwh",
        "Tasa de autoconsumo (% residencial)": "tasa_autoconsumo_residencial_pct",
        "Potencia máxima (kW)": "potencia_max_kw",
        "CO₂ evitado (t)": "co2_evitado_ton",
        "Ahorro estándar de carbono (t)": "ahorro_carbono_ton",
        "Ingresos ($)": "ingresos_cop",
    }
    out = out.rename(columns={k: v for k, v in rename_map.items() if k in out.columns})
    out["fecha"] = pd.to_datetime(out["fecha"])
    out = out.sort_values("fecha").reset_index(drop=True)

    out["tarifa_implicita_cop_kwh"] = out["ingresos_cop"] / out["rendimiento_fv_kwh"]
    out["cobertura_solar_pct"] = (out["autoconsumo_kwh"] / out["consumo_kwh"]) * 100.0
    out["tasa_exportacion_pct"] = (out["energia_exportada_kwh"] / out["rendimiento_fv_kwh"]) * 100.0
    out["tasa_autoconsumo_pct"] = (out["autoconsumo_kwh"] / out["rendimiento_fv_kwh"]) * 100.0
    return out


def run(in_dir: Path = BRONZE, out_dir: Path = SILVER) -> dict[str, Path]:
    """Ejecuta toda la ingeniería de datos Bronze -> Silver y persiste 4 tablas Parquet."""
    in_dir = Path(in_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_perf = pd.read_csv(in_dir / BRONZE_INFORME_INVERSORES_NAME)
    df_inv = pd.read_csv(in_dir / BRONZE_INVENTARIO_INVERSORES_NAME)
    df_alarms = pd.read_csv(in_dir / BRONZE_ALARMAS_FALLAS_NAME)
    df_flota = pd.read_csv(in_dir / BRONZE_INFORME_PLANTAS_MENSUAL_NAME)
    df_hvm = pd.read_csv(in_dir / BRONZE_HOTEL_VILLA_DEL_MAR_NAME)
    df_siena_p1 = pd.read_csv(in_dir / BRONZE_CR_SIENA_P1_NAME)
    df_siena_p2 = pd.read_csv(in_dir / BRONZE_CR_SIENA_P2_NAME)

    outputs = {
        SILVER_INVERSORES_NAME: build_inversores_silver(df_perf, df_inv, df_alarms),
        SILVER_FLOTA_MENSUAL_NAME: build_flota_mensual_silver(df_flota),
        SILVER_CR_SIENA_NAME: build_cr_siena_silver(df_siena_p1, df_siena_p2),
        SILVER_HOTEL_VILLA_DEL_MAR_NAME: build_hotel_villa_del_mar_silver(df_hvm),
    }

    paths: dict[str, Path] = {}
    for filename, table in outputs.items():
        path = out_dir / filename
        table.to_parquet(path, index=False)
        paths[filename] = path
        log.info("Silver [%s]: %d filas x %d cols", filename, *table.shape)

    return paths
