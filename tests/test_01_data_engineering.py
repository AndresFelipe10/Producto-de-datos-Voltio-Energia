import importlib

import numpy as np
import pandas as pd
import pytest

de = importlib.import_module("flows.01_data_engineering")


@pytest.fixture
def sample_bronze():
    return pd.DataFrame({
        "RecordId": [1, 2, 3, 4],
        "PlantName": ["Planta_A", "Planta_A", "Planta_B", "Planta_B"],
        "Date": ["2026-01-01", "2026-01-02", "2026-01-01", "2026-01-02"],
        "StringCapacity_kWp": [100.0, 100.0, 200.0, 200.0],
        "PVYield_kWh": [450.0, 310.0, 900.0, 600.0],
        "SpecificEnergy_kWh_kWp": [4.5, 3.1, 4.5, 3.0],
        "MaxPower_kW": [85.0, 62.0, 170.0, 120.0],
        "GridConnectionHours": [12.0, 9.5, 12.0, 8.5],
        "GlobalIrradiance_kWh_m2": [5.0, 5.0, 5.0, 5.0],
        "AmbientTemp_C": [28.0, np.nan, 30.0, 32.0],
        "Precipitation_mm": [0.0, 12.0, 2.0, 0.0],
        "SunHours": [4.8, 4.7, 4.9, 4.6],
        "AlarmSeverity": ["Ninguna", "Grave", "Ninguna", "Critica"],
        "InterventionType": ["Ninguna", "Limpieza de paneles", "Ninguna", "Reinicio de inversor"],
        "GridTariff_COP_kWh": [850.0, 850.0, 900.0, 900.0],
        "DispatchCost_COP": [300000.0, 300000.0, 400000.0, 400000.0],
        "PerformanceAnomaly": [0, 1, 0, 1],
    })


def test_validate_bronze_rejects_missing_columns(sample_bronze):
    with pytest.raises(ValueError):
        de.validate_bronze(sample_bronze.drop(columns=["PVYield_kWh"]))


def test_functions_do_not_mutate_input(sample_bronze):
    before = sample_bronze.copy(deep=True)
    de.build_silver(sample_bronze)
    pd.testing.assert_frame_equal(sample_bronze, before)


def test_build_silver_end_to_end(sample_bronze):
    out = de.validate_silver(de.build_silver(sample_bronze))
    assert len(out) == 4
    assert out.loc[1, "AmbientTemp_C"] == pytest.approx(28.0)
    assert out["AmbientTempOriginal"].isna().sum() == 1
    assert "PerformanceRatio" in out.columns
    assert "UnproducedEnergyCost_COP" in out.columns
