"""Rutas y nombres de archivos del proyecto Voltio Energía (sin rutas absolutas)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
BRONZE = DATA / "bronze"
SILVER = DATA / "silver"
GOLD = DATA / "gold"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

# Archivos de la capa Bronze (5 fuentes documentadas + metadatos y calidad)
BRONZE_INVERTERS_NAME = "fusionsolar_inverters.csv"
BRONZE_CLIMATE_NAME = "climate_radiation.csv"
BRONZE_ALARMS_NAME = "alarms_maintenance.csv"
BRONZE_TARIFFS_NAME = "electricity_tariffs.csv"
BRONZE_COSTS_NAME = "om_logistics_costs.csv"
BRONZE_METADATA_NAME = "_ingestion_metadata.json"
BRONZE_QUALITY_NAME = "_quality_report.json"

# Archivos de la capa Silver
SILVER_NAME = "voltio_silver.parquet"
SILVER_FINAL_NAME = "voltio_final.parquet"
