import importlib
import json

import pandas as pd
import pytest

from flows.common.paths import (
    GOLD_SIMULACION_RESUMEN_NAME,
    RAW,
)

ing = importlib.import_module("flows.00_ingestion")
de = importlib.import_module("flows.01_data_engineering")
agg = importlib.import_module("flows.03_aggregation")
ml = importlib.import_module("flows.05_ml_models")
sim = importlib.import_module("flows.06_financial_simulator")


@pytest.fixture(scope="module")
def trained_artifacts(tmp_path_factory):
    base = tmp_path_factory.mktemp("sim_pipeline")
    bronze_dir = base / "bronze"
    silver_dir = base / "silver"
    gold_dir = base / "gold"
    models_dir = base / "models"

    ing.run(raw_dir=RAW, out_dir=bronze_dir)
    de.run(in_dir=bronze_dir, out_dir=silver_dir)
    agg.run(in_dir=silver_dir, out_dir=gold_dir)
    ml.run(in_dir=silver_dir, gold_dir=gold_dir, models_dir=models_dir)
    return gold_dir, models_dir


def test_connplast_official_financial_model_regression():
    """Regresión exacta contra el Modelo Financiero oficial de Voltio Energía (caso CONNPLAST)."""
    result = sim.simulate_solar_investment(
        kwp=45.15,
        perfil_cliente="Empresa Comercial (15-50 kWp)",
        cuv_cop_kwh=903.0,
        comercializacion_c_cop_kwh=71.0,
        contribucion_pct=0.20,
        autoconsumo_pct=0.50,
        capex_total_override=161_180_759.0,
        generacion_anio1_override=56_889.0,
        es_trifasico=True,
        modalidad="contado",
        incluir_ley1715=True,
        horizonte_anios=25,
    )
    kpis = result["kpis"]
    tabla = result["tabla_anual"]

    assert len(tabla) == 26
    assert list(tabla["anio"]) == list(range(26))

    # Verificaciones exactas del caso oficial CONNPLAST
    assert kpis["ahorro_anio1_cop"] == pytest.approx(54_488_284.2, rel=1e-3)
    assert kpis["beneficios_tributarios_totales_cop"] == pytest.approx(84_619_898.5, rel=1e-3)
    assert kpis["vpn_cop"] == pytest.approx(529_264_024.0, rel=5e-3)
    assert kpis["tir_pct"] == pytest.approx(51.8, abs=0.2)
    assert kpis["payback_descontado_entero_anios"] == 3
    assert kpis["payback_simple_anios"] < 2.0
    assert tabla.loc[1, "costo_om_cop"] == 0.0
    assert tabla.loc[2, "costo_om_cop"] > 0.0


def test_financiado_modality_and_debt_schedule(trained_artifacts):
    _, models_dir = trained_artifacts
    res = sim.simulate_solar_investment(
        kwp=45.15,
        perfil_cliente="Empresa Comercial (15-50 kWp)",
        modalidad="financiado",
        models_dir=models_dir,
    )
    kpis = res["kpis"]
    tabla = res["tabla_anual"]

    assert kpis["desembolso_inicial_cop"] == pytest.approx(kpis["capex_total_cop"] * 0.20, rel=1e-4)
    assert (tabla.loc[1:5, "flujo_financiacion_cop"] < 0).all()
    assert (tabla.loc[6:, "flujo_financiacion_cop"] == 0).all()
    assert kpis["vpn_cop"] > 0


def test_residential_profile_has_zero_tax_benefits(trained_artifacts):
    _, models_dir = trained_artifacts
    res = sim.simulate_solar_investment(
        kwp=10.0,
        perfil_cliente="Conjunto Residencial (<=15 kWp)",
        es_trifasico=False,
        incluir_ley1715=True,
        models_dir=models_dir,
    )
    assert res["kpis"]["beneficios_tributarios_totales_cop"] == 0.0
    assert res["kpis"]["incluir_ley1715"] is False


def test_uncertainty_scenarios_are_monotonic(trained_artifacts):
    _, models_dir = trained_artifacts
    out = {
        esc: sim.simulate_solar_investment(
            kwp=34.0,
            perfil_cliente="Conjunto Residencial (>15 kWp)",
            escenario=esc,
            models_dir=models_dir,
        )["kpis"]
        for esc in ("conservador", "esperado", "optimista")
    }
    assert (
        out["conservador"]["generacion_anio1_kwh"]
        < out["esperado"]["generacion_anio1_kwh"]
        < out["optimista"]["generacion_anio1_kwh"]
    )
    assert out["conservador"]["vpn_cop"] < out["esperado"]["vpn_cop"] < out["optimista"]["vpn_cop"]


def test_estimate_capex_cotizador_voltio_backtest():
    c10 = sim.estimate_capex_cotizador_voltio(10.0, es_trifasico=False, margen=0.40)
    c45 = sim.estimate_capex_cotizador_voltio(45.15, es_trifasico=True, margen=0.40)
    c80 = sim.estimate_capex_cotizador_voltio(80.0, es_trifasico=True, margen=0.40)

    assert c10["capex_total_cop"] < c45["capex_total_cop"] < c80["capex_total_cop"]
    assert c10["capex_cop_kwp"] > c45["capex_cop_kwp"] > c80["capex_cop_kwp"]
    # Backtest cercano al CAPEX real CONNPLAST ($161.18M)
    assert c45["capex_total_cop"] == pytest.approx(161_180_759.0, rel=0.05)


def test_run_generates_all_demo_scenarios(trained_artifacts):
    gold_dir, models_dir = trained_artifacts
    summary = sim.run(gold_dir=gold_dir, models_dir=models_dir)

    assert (gold_dir / GOLD_SIMULACION_RESUMEN_NAME).exists()
    loaded = json.loads((gold_dir / GOLD_SIMULACION_RESUMEN_NAME).read_text(encoding="utf-8"))
    expected_keys = {
        "connplast_ml_contado",
        "connplast_ml_financiado",
        "connplast_oficial_contado",
        "connplast_oficial_financiado",
        "hotel_villa_del_mar_contado",
        "cr_siena_contado",
        "industrial_80kwp_contado",
        "residencial_10kwp_contado",
    }
    assert expected_keys.issubset(loaded["escenarios"].keys())
    for key in expected_keys:
        fname = loaded["escenarios"][key]["archivo_tabla"]
        df = pd.read_parquet(gold_dir / fname)
        assert len(df) == 26
    assert (
        loaded["escenarios"]["connplast_oficial_contado"]["etiqueta"]
        == "CONNPLAST Oficial (PVsyst / Propuesta Voltio)"
    )
    assert "validacion_connplast" in summary
    assert "generacion_oficial_pvsyst_kwh_anio" in summary["validacion_connplast"]
    assert (
        summary["validacion_connplast"]["etiqueta_referencia"]
        == "CONNPLAST Oficial (PVsyst / Propuesta Voltio)"
    )
