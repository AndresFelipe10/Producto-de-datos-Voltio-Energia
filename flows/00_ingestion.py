"""Ingesta: 7 archivos reales de Huawei FusionSolar (data/raw) -> capa Bronze.

Conserva los registros fieles en CSV sin imputaciones ni transformaciones de negocio,
limpiando únicamente espacios sobrantes en los encabezados, descartando hojas vacías
y registrando huellas SHA-256 (_ingestion_metadata.json) y calidad (_quality_report.json).
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from flows.common.hashing import sha256_of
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
    BRONZE_METADATA_NAME,
    BRONZE_QUALITY_NAME,
    RAW,
    RAW_ALARMAS_FALLAS,
    RAW_CR_SIENA_P1,
    RAW_CR_SIENA_P2,
    RAW_HOTEL_VILLA_DEL_MAR,
    RAW_INFORME_INVERSORES,
    RAW_INFORME_PLANTAS_MENSUAL,
    RAW_INVENTARIO_INVERSORES,
)

log = get_logger(__name__)


@dataclass(frozen=True)
class ExcelSourceSpec:
    """Especificación declarativa de un archivo Excel de Huawei FusionSolar."""

    key: str
    raw_filename: str
    sheet_name: str
    header_row: int
    bronze_filename: str


SOURCES: tuple[ExcelSourceSpec, ...] = (
    ExcelSourceSpec(
        key="informe_inversores",
        raw_filename=RAW_INFORME_INVERSORES.name,
        sheet_name="Sheet1",
        header_row=1,
        bronze_filename=BRONZE_INFORME_INVERSORES_NAME,
    ),
    ExcelSourceSpec(
        key="inventario_inversores",
        raw_filename=RAW_INVENTARIO_INVERSORES.name,
        sheet_name="Info dispositivo",
        header_row=0,
        bronze_filename=BRONZE_INVENTARIO_INVERSORES_NAME,
    ),
    ExcelSourceSpec(
        key="informe_plantas_mensual",
        raw_filename=RAW_INFORME_PLANTAS_MENSUAL.name,
        sheet_name="Sheet1",
        header_row=1,
        bronze_filename=BRONZE_INFORME_PLANTAS_MENSUAL_NAME,
    ),
    ExcelSourceSpec(
        key="alarmas_fallas",
        raw_filename=RAW_ALARMAS_FALLAS.name,
        sheet_name="Alarmas actuales2026-11-28",
        header_row=0,
        bronze_filename=BRONZE_ALARMAS_FALLAS_NAME,
    ),
    ExcelSourceSpec(
        key="hotel_villa_del_mar",
        raw_filename=RAW_HOTEL_VILLA_DEL_MAR.name,
        sheet_name="Sheet1",
        header_row=1,
        bronze_filename=BRONZE_HOTEL_VILLA_DEL_MAR_NAME,
    ),
    ExcelSourceSpec(
        key="cr_siena_p1",
        raw_filename=RAW_CR_SIENA_P1.name,
        sheet_name="Sheet1",
        header_row=1,
        bronze_filename=BRONZE_CR_SIENA_P1_NAME,
    ),
    ExcelSourceSpec(
        key="cr_siena_p2",
        raw_filename=RAW_CR_SIENA_P2.name,
        sheet_name="Sheet1",
        header_row=1,
        bronze_filename=BRONZE_CR_SIENA_P2_NAME,
    ),
)


def read_excel_source(path: Path, sheet_name: str, header_row: int) -> tuple[pd.DataFrame, list[str]]:
    """Lee una hoja específica de un Excel de FusionSolar y limpia espacios en encabezados.

    Descarta hojas vacías secundarias (ej. Sheet2, Sheet3) y reporta las hojas descartadas.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Archivo fuente no encontrado: {path}")

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="openpyxl")
        with pd.ExcelFile(path, engine="openpyxl") as xl:
            all_sheets = list(xl.sheet_names)
            if sheet_name not in all_sheets:
                raise ValueError(
                    f"La hoja '{sheet_name}' no existe en {path.name}. Disponibles: {all_sheets}"
                )
            discarded_sheets = [s for s in all_sheets if s != sheet_name]
            df = pd.read_excel(xl, sheet_name=sheet_name, header=header_row)

    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]
    return df, discarded_sheets


def quality_report(df: pd.DataFrame) -> dict:
    """Resumen de calidad por tabla: dimensiones, tipos, nulos y porcentaje de nulos."""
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


def run(raw_dir: Path = RAW, out_dir: Path = BRONZE) -> dict:
    """Ingiere los 7 Excel reales hacia data/bronze/ con metadatos SHA-256 y reporte de calidad."""
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ingested_at = datetime.now(UTC).isoformat()
    tables_metadata: dict[str, dict] = {}
    quality_tables: dict[str, dict] = {}

    for spec in SOURCES:
        src_path = raw_dir / spec.raw_filename
        dst_path = out_dir / spec.bronze_filename
        df, discarded_sheets = read_excel_source(
            src_path, sheet_name=spec.sheet_name, header_row=spec.header_row
        )
        df.to_csv(dst_path, index=False)

        quality_tables[spec.key] = quality_report(df)
        tables_metadata[spec.key] = {
            "source_file": spec.raw_filename,
            "sheet_name": spec.sheet_name,
            "discarded_sheets": discarded_sheets,
            "header_row": spec.header_row,
            "bronze_file": spec.bronze_filename,
            "rows": len(df),
            "cols": int(df.shape[1]),
            "columns": list(df.columns),
            "sha256_raw": sha256_of(src_path),
            "sha256_bronze": sha256_of(dst_path),
        }
        log.info(
            "Bronze [%s]: %d filas x %d cols (%s -> %s)",
            spec.key,
            len(df),
            df.shape[1],
            spec.raw_filename,
            spec.bronze_filename,
        )

    metadata = {
        "ingested_at": ingested_at,
        "n_sources": len(SOURCES),
        "tables": tables_metadata,
    }
    (out_dir / BRONZE_METADATA_NAME).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    full_quality = {
        "generated_at": ingested_at,
        "n_tables": len(quality_tables),
        "tables": quality_tables,
    }
    (out_dir / BRONZE_QUALITY_NAME).write_text(
        json.dumps(full_quality, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log.info("Capa Bronze completa: %d tablas ingeridas en %s", len(SOURCES), out_dir)
    return metadata
