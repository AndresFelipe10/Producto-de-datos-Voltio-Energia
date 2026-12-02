import importlib

import pandas as pd
import pytest

from flows.common.paths import (
    BRONZE_ALARMAS_FALLAS_NAME,
    BRONZE_CR_SIENA_P1_NAME,
    BRONZE_CR_SIENA_P2_NAME,
    BRONZE_HOTEL_VILLA_DEL_MAR_NAME,
    BRONZE_INFORME_INVERSORES_NAME,
    BRONZE_INVENTARIO_INVERSORES_NAME,
    RAW,
)

ing = importlib.import_module("flows.00_ingestion")
de = importlib.import_module("flows.01_data_engineering")


@pytest.fixture(scope="module")
def real_bronze_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("bronze_silver_test")
    ing.run(raw_dir=RAW, out_dir=out)
    return out


def test_validate_inverter_perf_rejects_missing_columns():
    df = pd.DataFrame({"Nombre de la central": ["Planta A"]})
    with pytest.raises(ValueError):
        de.validate_inverter_perf(df)


def test_build_inversores_silver_does_not_mutate_inputs(real_bronze_dir):
    df_perf = pd.read_csv(real_bronze_dir / BRONZE_INFORME_INVERSORES_NAME)
    df_inv = pd.read_csv(real_bronze_dir / BRONZE_INVENTARIO_INVERSORES_NAME)
    df_alm = pd.read_csv(real_bronze_dir / BRONZE_ALARMAS_FALLAS_NAME)

    perf_before = df_perf.copy(deep=True)
    inv_before = df_inv.copy(deep=True)
    alm_before = df_alm.copy(deep=True)

    de.build_inversores_silver(df_perf, df_inv, df_alm)

    pd.testing.assert_frame_equal(df_perf, perf_before)
    pd.testing.assert_frame_equal(df_inv, inv_before)
    pd.testing.assert_frame_equal(df_alm, alm_before)


def test_build_inversores_silver_on_real_bronze(real_bronze_dir):
    df_perf = pd.read_csv(real_bronze_dir / BRONZE_INFORME_INVERSORES_NAME)
    df_inv = pd.read_csv(real_bronze_dir / BRONZE_INVENTARIO_INVERSORES_NAME)
    df_alm = pd.read_csv(real_bronze_dir / BRONZE_ALARMAS_FALLAS_NAME)

    silver = de.build_inversores_silver(df_perf, df_inv, df_alm)
    assert len(silver) == 86
    assert silver["nombre_central"].nunique() == 53
    assert int(silver["kwp_valido"].sum()) == 65
    assert int(silver["apto_entrenamiento"].sum()) == 51
    assert silver.loc[silver["apto_entrenamiento"], "nombre_central"].nunique() == 37
    assert silver["kw_nominal_ac"].notna().all()
    assert set(silver["es_trifasico"].unique()) == {0, 1}

    hle_clipped = silver[
        (silver["nombre_central"] == "Hotel la Estrella") & silver["posible_recorte_potencia"]
    ]
    assert len(hle_clipped) == 3
    assert hle_clipped["sensor_energia_offline"].all()


def test_build_cr_siena_silver_labels_phases_and_outlier(real_bronze_dir):
    p1 = pd.read_csv(real_bronze_dir / BRONZE_CR_SIENA_P1_NAME)
    p2 = pd.read_csv(real_bronze_dir / BRONZE_CR_SIENA_P2_NAME)
    siena = de.build_cr_siena_silver(p1, p2)

    assert len(siena) == 61
    assert int((siena["fase"] == "limitada").sum()) == 37
    assert int((siena["fase"] == "liberada").sum()) == 24
    assert int(siena["dia_atipico"].sum()) == 1


def test_build_hotel_villa_del_mar_silver_tariff(real_bronze_dir):
    hvm_raw = pd.read_csv(real_bronze_dir / BRONZE_HOTEL_VILLA_DEL_MAR_NAME)
    hvm = de.build_hotel_villa_del_mar_silver(hvm_raw)

    assert len(hvm) == 31
    assert hvm["tarifa_implicita_cop_kwh"].mean() == pytest.approx(1200.0, rel=1e-4)
