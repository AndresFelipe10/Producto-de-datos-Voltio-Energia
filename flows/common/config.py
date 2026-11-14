"""Configuración del proyecto Voltio Energía: valores por defecto + .env opcional."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

from flows.common.paths import ROOT

load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    inverters_source: str
    climate_source: str
    alarms_source: str
    tariffs_source: str
    costs_source: str
    performance_drop_threshold: float
    random_state: int
    test_size: float
    cv_folds: int


def load_settings() -> Settings:
    return Settings(
        inverters_source=os.getenv("FUSIONSOLAR_INVERTERS_SOURCE", ""),
        climate_source=os.getenv("CLIMATE_NASA_IDEAM_SOURCE", ""),
        alarms_source=os.getenv("ALARMS_MAINTENANCE_SOURCE", ""),
        tariffs_source=os.getenv("TARIFFS_BILLING_SOURCE", ""),
        costs_source=os.getenv("OM_LOGISTICS_COSTS_SOURCE", ""),
        performance_drop_threshold=float(os.getenv("PERFORMANCE_DROP_THRESHOLD", "0.15")),
        random_state=int(os.getenv("RANDOM_STATE", "42")),
        test_size=float(os.getenv("TEST_SIZE", "0.2")),
        cv_folds=int(os.getenv("CV_FOLDS", "5")),
    )


settings = load_settings()
