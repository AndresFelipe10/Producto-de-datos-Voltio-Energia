"""Rutas y nombres de archivos del proyecto Voltio Energía (sin rutas absolutas)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config"
DATA = ROOT / "data"
RAW = DATA / "raw"
BRONZE = DATA / "bronze"
SILVER = DATA / "silver"
GOLD = DATA / "gold"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

# Archivo de parámetros comerciales y financieros versionado en Git
PARAMETROS_COMERCIALES_PATH = CONFIG / "parametros_comerciales.csv"

# 7 fuentes reales de Huawei FusionSolar en data/raw/
RAW_INFORME_INVERSORES = RAW / "Informe del inversor_2026 (8).xlsx"
RAW_INVENTARIO_INVERSORES = RAW / "INVERSORES.xlsx"
RAW_INFORME_PLANTAS_MENSUAL = RAW / "Informe de plantas_2026.xlsx"
RAW_ALARMAS_FALLAS = RAW / "ALARMAS DE FALLAS.xlsx"
RAW_HOTEL_VILLA_DEL_MAR = RAW / "Informe de plantas_Hotel Villa del Mar_10-2026.xlsx"
RAW_CR_SIENA_P1 = RAW / "Informe de plantas_CR Siena_06-08-2026_04-09-2026.xlsx"
RAW_CR_SIENA_P2 = RAW / "Informe de plantas_CR Siena_06-09-2026_06-10-2026.xlsx"

# Nombres de archivos en capa Bronze
BRONZE_INFORME_INVERSORES_NAME = "informe_inversores_2026.csv"
BRONZE_INVENTARIO_INVERSORES_NAME = "inventario_inversores.csv"
BRONZE_INFORME_PLANTAS_MENSUAL_NAME = "informe_plantas_2026.csv"
BRONZE_ALARMAS_FALLAS_NAME = "alarmas_fallas.csv"
BRONZE_HOTEL_VILLA_DEL_MAR_NAME = "hotel_villa_del_mar_oct2026.csv"
BRONZE_CR_SIENA_P1_NAME = "cr_siena_ago_sep2026.csv"
BRONZE_CR_SIENA_P2_NAME = "cr_siena_sep_oct2026.csv"
BRONZE_METADATA_NAME = "_ingestion_metadata.json"
BRONZE_QUALITY_NAME = "_quality_report.json"

# Nombres de archivos en capa Silver
SILVER_INVERSORES_NAME = "inversores_silver.parquet"
SILVER_FLOTA_MENSUAL_NAME = "flota_mensual_silver.parquet"
SILVER_CR_SIENA_NAME = "cr_siena_silver.parquet"
SILVER_HOTEL_VILLA_DEL_MAR_NAME = "hotel_villa_del_mar_silver.parquet"

# Nombres de archivos en capa Gold
GOLD_FLOTA_MENSUAL_KPIS_NAME = "flota_mensual_kpis.parquet"
GOLD_DIAGNOSTICO_PLANTAS_NAME = "diagnostico_calidad_plantas.parquet"
GOLD_CR_SIENA_COMPARATIVO_NAME = "cr_siena_comparativo_fases.parquet"
GOLD_HOTEL_VILLA_DEL_MAR_RESUMEN_NAME = "hotel_villa_del_mar_resumen.parquet"
GOLD_LUCRO_CESANTE_NAME = "lucro_cesante_estimado.parquet"
GOLD_PRUEBAS_ESTADISTICAS_NAME = "pruebas_estadisticas.json"
GOLD_SEGMENTACION_CLUSTERS_NAME = "segmentacion_flota_clusters.parquet"
GOLD_COMPARACION_REGRESION_NAME = "comparacion_modelos_regresion.parquet"
GOLD_SIMULACION_RESUMEN_NAME = "simulacion_resumen_escenarios.json"

# Modelos entrenados
CLUSTERING_MODEL_NAME = "voltio_clustering_v1"
REGRESSION_MODEL_NAME = "voltio_regression_v1"
