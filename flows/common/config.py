"""Configuración del proyecto Voltio Energía: valores por defecto + .env opcional."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

from flows.common.paths import ROOT

load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    random_state: int
    cv_folds: int
    min_connection_hours: float
    clipping_dc_threshold: float
    clipping_ac_threshold: float
    annual_solar_hours: float
    reference_cuv_cop_kwh: float


def load_settings() -> Settings:
    return Settings(
        random_state=int(os.getenv("RANDOM_STATE", "42")),
        cv_folds=int(os.getenv("CV_FOLDS", "5")),
        min_connection_hours=float(os.getenv("MIN_CONNECTION_HOURS", "300")),
        clipping_dc_threshold=float(os.getenv("CLIPPING_DC_THRESHOLD", "0.30")),
        clipping_ac_threshold=float(os.getenv("CLIPPING_AC_THRESHOLD", "0.20")),
        annual_solar_hours=float(os.getenv("ANNUAL_SOLAR_HOURS", "4100")),
        reference_cuv_cop_kwh=float(os.getenv("REFERENCE_CUV_COP_KWH", "903.77")),
    )


settings = load_settings()
