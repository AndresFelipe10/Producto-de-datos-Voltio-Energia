import importlib
import json

import pandas as pd

from flows.common.paths import (
    GOLD_CR_SIENA_COMPARATIVO_NAME,
    GOLD_DIAGNOSTICO_PLANTAS_NAME,
    GOLD_FLOTA_MENSUAL_KPIS_NAME,
    GOLD_HOTEL_VILLA_DEL_MAR_RESUMEN_NAME,
    GOLD_LUCRO_CESANTE_NAME,
    GOLD_PRUEBAS_ESTADISTICAS_NAME,
    RAW,
)

ing = importlib.import_module("flows.00_ingestion")
de = importlib.import_module("flows.01_data_engineering")
agg = importlib.import_module("flows.03_aggregation")


def test_run_writes_all_gold_tables_and_statistical_tests(tmp_path):
    bronze_dir = tmp_path / "bronze"
    silver_dir = tmp_path / "silver"
    gold_dir = tmp_path / "gold"

    ing.run(raw_dir=RAW, out_dir=bronze_dir)
    de.run(in_dir=bronze_dir, out_dir=silver_dir)
    agg.run(in_dir=silver_dir, out_dir=gold_dir)

    expected_files = [
        GOLD_FLOTA_MENSUAL_KPIS_NAME,
        GOLD_DIAGNOSTICO_PLANTAS_NAME,
        GOLD_CR_SIENA_COMPARATIVO_NAME,
        GOLD_HOTEL_VILLA_DEL_MAR_RESUMEN_NAME,
        GOLD_LUCRO_CESANTE_NAME,
        GOLD_PRUEBAS_ESTADISTICAS_NAME,
    ]
    for fname in expected_files:
        assert (gold_dir / fname).exists()

    diag = pd.read_parquet(gold_dir / GOLD_DIAGNOSTICO_PLANTAS_NAME)
    assert len(diag) == 53
    assert int(diag["sensor_energia_offline"].sum()) == 12

    lucro = pd.read_parquet(gold_dir / GOLD_LUCRO_CESANTE_NAME)
    assert "CR Siena" in set(lucro["nombre_central"])
    assert "Hotel la Estrella" in set(lucro["nombre_central"])
    assert (lucro["kwh_perdidos_mes"] > 0).all()

    stats_res = json.loads((gold_dir / GOLD_PRUEBAS_ESTADISTICAS_NAME).read_text(encoding="utf-8"))
    siena_global = stats_res["cr_siena_liberacion_recorte"]["con_atipico"]
    assert siena_global["incremento_pct"] > 150.0
    assert siena_global["mann_whitney_p_value"] < 1e-9
    assert siena_global["welch_p_value"] < 1e-12

    sensor_rec = stats_res["sensor_energia_offline_asociacion"]["kwp_valido_sensor_offline_vs_recorte"]
    assert sensor_rec["fisher_p_value"] < 0.05
