"""Producto de Datos: Simulador Financiero Solar Real de Voltio Energía.

Replica fielmente la mecánica oficial del Modelo Financiero de Voltio Energía
(CREG 174, degradación de módulos, O&M indexado, Ley 1715 de 2014 y crédito con FNG),
alimentado por la generación calibrada del modelo ML (HuberRegressor) y los parámetros
comerciales reales en `config/parametros_comerciales.csv`.
"""
from __future__ import annotations

import importlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from flows.common.config import settings
from flows.common.logging import get_logger
from flows.common.paths import (
    GOLD,
    GOLD_HOTEL_VILLA_DEL_MAR_RESUMEN_NAME,
    GOLD_SIMULACION_RESUMEN_NAME,
    MODELS,
    PARAMETROS_COMERCIALES_PATH,
    REGRESSION_MODEL_NAME,
)

log = get_logger(__name__)

VALID_SCENARIOS = {"conservador", "esperado", "optimista"}
VALID_MODALIDADES = {"contado", "financiado"}
IVA_RATE = 0.19


def load_commercial_parameters(path: Path = PARAMETROS_COMERCIALES_PATH) -> pd.DataFrame:
    """Carga los parámetros comerciales y tributarios reales de Voltio Energía."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Archivo de parámetros comerciales no encontrado: {path}")
    return pd.read_csv(path)


def estimate_capex_cotizador_voltio(
    kwp: float,
    es_trifasico: bool = True,
    margen: float = 0.40,
) -> dict:
    """Estima el CAPEX llave en mano según la estructura real del Cotizador Voltio 2026.

    Los paneles solares y los inversores están excluidos de IVA (Ley 1715 / Ley 2099);
    estructura, material eléctrico, mano de obra, RETIE, memorias de cálculo y medidor
    bidireccional se gravan al 19 % de IVA.
    """
    if kwp <= 0:
        raise ValueError("La capacidad instalada (kwp) debe ser mayor que 0.")
    if not (0.0 <= margen < 1.0):
        raise ValueError("El margen comercial debe estar en el rango [0, 1).")

    n_paneles = math.ceil((kwp * 1000.0) / 585.0)
    paneles_cop = n_paneles * 432_000.0
    inversores_cop = kwp * (380_000.0 if es_trifasico else 460_000.0)
    estructura_y_electrico_cop = kwp * 345_000.0
    mano_obra_cop = 3_000_000.0 + kwp * 200_000.0
    retie_cop = 3_900_000.0 if kwp <= 15 else (5_000_000.0 if kwp <= 50 else 5_800_000.0)
    memorias_cop = 1_900_000.0 if kwp <= 15 else (2_500_000.0 if kwp <= 50 else 3_000_000.0)
    medidor_cop = 2_300_000.0 if es_trifasico else 1_600_000.0

    base_excluida_iva = paneles_cop + inversores_cop
    base_gravada_iva = (
        estructura_y_electrico_cop
        + mano_obra_cop
        + retie_cop
        + memorias_cop
        + medidor_cop
    )
    iva_cop = base_gravada_iva * IVA_RATE
    costo_directo_cop = base_excluida_iva + base_gravada_iva + iva_cop
    capex_total_cop = costo_directo_cop / (1.0 - margen)

    return {
        "kwp": float(kwp),
        "es_trifasico": bool(es_trifasico),
        "n_paneles_585w": int(n_paneles),
        "paneles_cop": round(paneles_cop, 2),
        "inversores_cop": round(inversores_cop, 2),
        "estructura_y_electrico_cop": round(estructura_y_electrico_cop, 2),
        "mano_obra_cop": round(mano_obra_cop, 2),
        "retie_cop": round(retie_cop, 2),
        "memorias_cop": round(memorias_cop, 2),
        "medidor_cop": round(medidor_cop, 2),
        "iva_cop": round(iva_cop, 2),
        "costo_directo_cop": round(costo_directo_cop, 2),
        "margen": float(margen),
        "capex_total_cop": round(capex_total_cop, 2),
        "capex_cop_kwp": round(capex_total_cop / kwp, 2),
    }


def predict_generation_year1(
    kwp: float,
    es_trifasico: bool = True,
    escenario: str = "esperado",
    models_dir: Path = MODELS,
    annual_solar_hours: float | None = None,
) -> tuple[float, dict]:
    """Estima la generación del Año 1 (kWh) usando el modelo ML y factores reales de flota."""
    if escenario not in VALID_SCENARIOS:
        raise ValueError(f"Escenario '{escenario}' inválido. Use uno de: {sorted(VALID_SCENARIOS)}")

    ml = importlib.import_module("flows.05_ml_models")
    model_path = Path(models_dir) / f"{REGRESSION_MODEL_NAME}.joblib"
    pipeline, meta = ml.load_model(model_path)

    cal = meta["calibration_factors"]
    hrs = float(
        cal.get("annual_solar_hours", settings.annual_solar_hours)
        if annual_solar_hours is None
        else annual_solar_hours
    )
    ratio_dc_ac = float(cal["ratio_dc_ac_mediana"])
    kw_ac = float(kwp) / ratio_dc_ac

    X_pred = pd.DataFrame(
        [
            {
                "kwp": float(kwp),
                "duracion_conexion_h": hrs,
                "kwp_x_horas": float(kwp) * hrs,
                "kw_nominal_ac": kw_ac,
                "kw_ac_x_horas": kw_ac * hrs,
                "es_trifasico": float(int(bool(es_trifasico))),
            }
        ]
    )
    base_pred_kwh = max(0.0, float(pipeline.predict(X_pred)[0]))
    mult_key = f"multiplicador_escenario_{escenario}"
    multiplier = float(cal.get(mult_key, 1.0))
    gen_anio1 = base_pred_kwh * multiplier

    info = {
        "modelo": meta.get("selected_model", REGRESSION_MODEL_NAME),
        "escenario": escenario,
        "annual_solar_hours": hrs,
        "ratio_dc_ac_mediana": ratio_dc_ac,
        "kw_nominal_ac_estimado": round(kw_ac, 2),
        "generacion_base_esperada_kwh": round(base_pred_kwh, 2),
        "multiplicador_escenario": multiplier,
        "generacion_anio1_kwh": round(gen_anio1, 2),
    }
    return gen_anio1, info


def _compute_annual_debt_service(
    capex_total_cop: float,
    pct_financiacion: float,
    tasa_interes_mv: float,
    plazo_meses: int,
    periodo_gracia_meses: int,
    tarifa_fng: float,
    horizonte_anios: int,
) -> tuple[float, list[float]]:
    """Calcula desembolso inicial (Año 0) y flujo anual de servicio de deuda (Años 1..H)."""
    cuota_inicial = capex_total_cop * (1.0 - pct_financiacion)
    monto_financiado = capex_total_cop * pct_financiacion
    fng_comision = monto_financiado * tarifa_fng

    n_amort = max(1, int(plazo_meses) - int(periodo_gracia_meses))
    if tasa_interes_mv > 0:
        cuota_fija = monto_financiado * tasa_interes_mv / (1.0 - (1.0 + tasa_interes_mv) ** (-n_amort))
    else:
        cuota_fija = monto_financiado / n_amort

    saldo = monto_financiado
    annual_payments = [0.0] * horizonte_anios
    fng_mensual = fng_comision / max(1, int(plazo_meses))

    for mes in range(1, int(plazo_meses) + 1):
        year_idx = (mes - 1) // 12
        if year_idx >= horizonte_anios:
            break
        interes = saldo * tasa_interes_mv
        if mes <= int(periodo_gracia_meses):
            pago_mes = interes + fng_mensual
        else:
            capital = cuota_fija - interes
            saldo = max(0.0, saldo - capital)
            pago_mes = cuota_fija + fng_mensual
        annual_payments[year_idx] += pago_mes

    return cuota_inicial, annual_payments


def _compute_irr_pct(cash_flows: np.ndarray) -> float | None:
    """Calcula la TIR anual (%) numéricamente con Brent; devuelve None si no hay cambio de signo."""
    if not (np.any(cash_flows < 0) and np.any(cash_flows > 0)):
        return None

    def npv_fn(rate: float) -> float:
        periods = np.arange(len(cash_flows), dtype=float)
        return float(np.sum(cash_flows / ((1.0 + rate) ** periods)))

    try:
        low, high = -0.95, 10.0
        if npv_fn(low) * npv_fn(high) > 0:
            high = 50.0
            if npv_fn(low) * npv_fn(high) > 0:
                return None
        return float(brentq(npv_fn, low, high, maxiter=500) * 100.0)
    except ValueError:
        return None


def _compute_payback(cash_flows: np.ndarray) -> tuple[float | None, int | None]:
    """Devuelve (payback_interpolado_anios, primer_anio_positivo) sobre un vector desde Año 0."""
    cum = np.cumsum(cash_flows)
    positive_idx = np.where(cum >= 0)[0]
    if len(positive_idx) == 0:
        return None, None
    first_pos = int(positive_idx[0])
    if first_pos == 0:
        return 0.0, 0
    prev_cum = float(cum[first_pos - 1])
    curr_cf = float(cash_flows[first_pos])
    exact = (first_pos - 1) + (-prev_cum / curr_cf) if curr_cf > 0 else float(first_pos)
    return float(exact), first_pos


def _format_payback_text(simple_exact: float | None, disc_exact: float | None, disc_year: int | None) -> str:
    """Formatea el punto de equilibrio en años y meses legibles para propuestas comerciales."""
    def _fmt(val: float | None) -> str:
        if val is None:
            return "No recupera en el horizonte"
        total_months = round(val * 12)
        years, months = divmod(total_months, 12)
        y_lbl = "año" if years == 1 else "años"
        m_lbl = "mes" if months == 1 else "meses"
        return f"{years} {y_lbl} y {months} {m_lbl}"

    simple_txt = _fmt(simple_exact)
    disc_txt = _fmt(disc_exact)
    if disc_year is not None:
        return f"{simple_txt} (descontado: {disc_txt}, Año {disc_year})"
    return f"{simple_txt} (descontado: {disc_txt})"


def simulate_solar_investment(
    kwp: float,
    perfil_cliente: str = "Empresa Comercial (15-50 kWp)",
    capex_cop_kwp: float | None = None,
    cuv_cop_kwh: float | None = None,
    comercializacion_c_cop_kwh: float | None = None,
    generacion_g_cop_kwh: float | None = None,
    contribucion_pct: float | None = None,
    autoconsumo_pct: float | None = None,
    es_trifasico: bool = True,
    escenario: str = "esperado",
    modalidad: str = "contado",
    incluir_ley1715: bool = True,
    horizonte_anios: int = 25,
    generacion_anio1_override: float | None = None,
    capex_total_override: float | None = None,
    params_df: pd.DataFrame | None = None,
    models_dir: Path = MODELS,
) -> dict:
    """Simula flujo de caja solar (Años 0..H) y KPIs financieros según el modelo oficial de Voltio."""
    if kwp <= 0:
        raise ValueError("kwp debe ser positivo.")
    if escenario not in VALID_SCENARIOS:
        raise ValueError(f"Escenario inválido '{escenario}'. Use {sorted(VALID_SCENARIOS)}.")
    if modalidad not in VALID_MODALIDADES:
        raise ValueError(f"Modalidad inválida '{modalidad}'. Use {sorted(VALID_MODALIDADES)}.")

    df_params = load_commercial_parameters() if params_df is None else params_df
    match = df_params[df_params["perfil_cliente"] == perfil_cliente]
    if match.empty:
        valid_profiles = df_params["perfil_cliente"].tolist()
        raise ValueError(f"Perfil '{perfil_cliente}' no encontrado. Válidos: {valid_profiles}")
    p = match.iloc[0]

    capex_unit = float(p["capex_cop_kwp"]) if capex_cop_kwp is None else float(capex_cop_kwp)
    capex_total = (
        float(capex_total_override)
        if capex_total_override is not None
        else float(kwp) * capex_unit
    )
    cuv = float(p["cuv_cop_kwh"]) if cuv_cop_kwh is None else float(cuv_cop_kwh)
    c_com = (
        float(p["comercializacion_c_cop_kwh"])
        if comercializacion_c_cop_kwh is None
        else float(comercializacion_c_cop_kwh)
    )
    g_gen = (
        float(p["generacion_g_cop_kwh"])
        if generacion_g_cop_kwh is None
        else float(generacion_g_cop_kwh)
    )
    contrib = float(p["contribucion_pct"]) if contribucion_pct is None else float(contribucion_pct)
    auto_pct = float(p["autoconsumo_pct"]) if autoconsumo_pct is None else float(autoconsumo_pct)

    inflacion = float(p["inflacion_anual"])
    deg_anio2 = float(p["degradacion_anio2"])
    deg_post = float(p["degradacion_anual_post"])
    oym_pct = float(p["oym_anual_pct_capex"])
    wacc = float(p["wacc"])
    tarifa_renta = float(p["tarifa_renta"])
    deduccion_1715 = float(p["deduccion_ley1715_pct"])
    depreciacion_anios = int(p["depreciacion_anios"])
    factor_co2 = float(p["factor_emision_tco2_mwh"])

    if generacion_anio1_override is not None:
        gen_anio1 = float(generacion_anio1_override)
        ml_info = {"fuente_generacion": "override_externo", "generacion_anio1_kwh": round(gen_anio1, 2)}
    else:
        gen_anio1, ml_info = predict_generation_year1(
            kwp=kwp,
            es_trifasico=es_trifasico,
            escenario=escenario,
            models_dir=models_dir,
        )
        ml_info["fuente_generacion"] = "modelo_ml_calibrado"

    # Financiamiento
    if modalidad == "financiado":
        desembolso_anio0, debt_payments = _compute_annual_debt_service(
            capex_total_cop=capex_total,
            pct_financiacion=float(p["pct_financiacion"]),
            tasa_interes_mv=float(p["tasa_interes_mv"]),
            plazo_meses=int(p["plazo_meses"]),
            periodo_gracia_meses=int(p["periodo_gracia_meses"]),
            tarifa_fng=float(p["tarifa_fng"]),
            horizonte_anios=horizonte_anios,
        )
    else:
        desembolso_anio0 = capex_total
        debt_payments = [0.0] * horizonte_anios

    # Liquidación CREG 174 para excedentes/intercambio
    tarifa_intercambio_base = (cuv - c_com) if kwp < 100.0 else g_gen
    tarifa_autoconsumo_base = cuv * (1.0 + contrib)

    rows = [
        {
            "anio": 0,
            "generacion_kwh": 0.0,
            "autoconsumo_kwh": 0.0,
            "intercambio_kwh": 0.0,
            "ahorro_autoconsumo_cop": 0.0,
            "ahorro_intercambio_cop": 0.0,
            "ahorro_bruto_cop": 0.0,
            "costo_om_cop": 0.0,
            "beneficio_tributario_cop": 0.0,
            "flujo_financiacion_cop": -desembolso_anio0,
            "flujo_neto_cop": -desembolso_anio0,
            "flujo_acumulado_cop": -desembolso_anio0,
            "flujo_descontado_cop": -desembolso_anio0,
            "vpn_acumulado_cop": -desembolso_anio0,
            "co2_evitado_ton": 0.0,
        }
    ]

    flujo_acum = -desembolso_anio0
    vpn_acum = -desembolso_anio0
    gen_t = gen_anio1
    aplica_1715 = bool(incluir_ley1715) and (tarifa_renta > 0)

    for anio in range(1, horizonte_anios + 1):
        if anio == 1:
            gen_t = gen_anio1
        elif anio == 2:
            gen_t = gen_anio1 * (1.0 - deg_anio2)
        else:
            gen_t = gen_t * (1.0 - deg_post)

        auto_kwh = min(gen_t, gen_anio1 * auto_pct)
        inter_kwh = max(0.0, gen_t - auto_kwh)

        idx_infl = (1.0 + inflacion) ** (anio - 1)
        ah_auto = auto_kwh * tarifa_autoconsumo_base * idx_infl
        ah_inter = inter_kwh * tarifa_intercambio_base * idx_infl
        ahorro_bruto = ah_auto + ah_inter

        # O&M: Año 1 = $0 (incluido en CAPEX); Año 2+ indexado con inflación
        costo_om = 0.0 if anio == 1 else capex_total * oym_pct * idx_infl

        # Ley 1715: Art. 11 (Año 1) + Art. 14 (depreciación acelerada Años 1..depreciacion_anios)
        beneficio_trib = 0.0
        if aplica_1715:
            if anio == 1:
                beneficio_trib += capex_total * deduccion_1715 * tarifa_renta
            if depreciacion_anios > 0 and anio <= depreciacion_anios:
                beneficio_trib += (capex_total / depreciacion_anios) * tarifa_renta

        flujo_fin = -debt_payments[anio - 1]
        flujo_neto = ahorro_bruto - costo_om + beneficio_trib + flujo_fin
        flujo_acum += flujo_neto
        flujo_desc = flujo_neto / ((1.0 + wacc) ** anio)
        vpn_acum += flujo_desc
        co2_ton = (gen_t / 1000.0) * factor_co2

        rows.append(
            {
                "anio": anio,
                "generacion_kwh": round(gen_t, 2),
                "autoconsumo_kwh": round(auto_kwh, 2),
                "intercambio_kwh": round(inter_kwh, 2),
                "ahorro_autoconsumo_cop": round(ah_auto, 2),
                "ahorro_intercambio_cop": round(ah_inter, 2),
                "ahorro_bruto_cop": round(ahorro_bruto, 2),
                "costo_om_cop": round(costo_om, 2),
                "beneficio_tributario_cop": round(beneficio_trib, 2),
                "flujo_financiacion_cop": round(flujo_fin, 2),
                "flujo_neto_cop": round(flujo_neto, 2),
                "flujo_acumulado_cop": round(flujo_acum, 2),
                "flujo_descontado_cop": round(flujo_desc, 2),
                "vpn_acumulado_cop": round(vpn_acum, 2),
                "co2_evitado_ton": round(co2_ton, 4),
            }
        )

    tabla = pd.DataFrame(rows)
    cf_arr = tabla["flujo_neto_cop"].to_numpy(dtype=float)
    disc_arr = tabla["flujo_descontado_cop"].to_numpy(dtype=float)

    pb_simple, pb_simple_year = _compute_payback(cf_arr)
    pb_disc, pb_disc_year = _compute_payback(disc_arr)
    tir_pct = _compute_irr_pct(cf_arr)

    kpis = {
        "kwp": float(kwp),
        "perfil_cliente": perfil_cliente,
        "escenario": escenario,
        "modalidad": modalidad,
        "incluir_ley1715": bool(aplica_1715),
        "horizonte_anios": int(horizonte_anios),
        "capex_total_cop": round(capex_total, 2),
        "desembolso_inicial_cop": round(desembolso_anio0, 2),
        "generacion_anio1_kwh": round(gen_anio1, 2),
        "ahorro_anio1_cop": round(float(tabla.loc[1, "ahorro_bruto_cop"]), 2),
        "beneficios_tributarios_totales_cop": round(float(tabla["beneficio_tributario_cop"].sum()), 2),
        "payback_simple_anios": None if pb_simple is None else round(pb_simple, 2),
        "payback_simple_entero_anios": pb_simple_year,
        "payback_descontado_anios": None if pb_disc is None else round(pb_disc, 2),
        "payback_descontado_entero_anios": pb_disc_year,
        "payback_exacto_texto": _format_payback_text(pb_simple, pb_disc, pb_disc_year),
        "roi_total_pct": round((flujo_acum / capex_total) * 100.0, 2),
        "vpn_cop": round(vpn_acum, 2),
        "tir_pct": None if tir_pct is None else round(tir_pct, 2),
        "co2_evitado_total_ton": round(float(tabla["co2_evitado_ton"].sum()), 2),
    }

    return {
        "kpis": kpis,
        "tabla_anual": tabla,
        "ml_info": ml_info,
    }


def run(
    gold_dir: Path = GOLD,
    models_dir: Path = MODELS,
    params_path: Path = PARAMETROS_COMERCIALES_PATH,
) -> dict:
    """Ejecuta los 5 casos demostrativos reales de Voltio Energía y guarda tablas en data/gold/."""
    gold_dir = Path(gold_dir)
    gold_dir.mkdir(parents=True, exist_ok=True)
    params_df = load_commercial_parameters(params_path)

    # Leer tasa de autoconsumo observada en octubre 2026 para Hotel Villa del Mar
    hvm_summary_path = gold_dir / GOLD_HOTEL_VILLA_DEL_MAR_RESUMEN_NAME
    if hvm_summary_path.exists():
        hvm_row = pd.read_parquet(hvm_summary_path).iloc[0]
        hvm_autoconsumo = float(hvm_row["tasa_autoconsumo_pct"]) / 100.0
        hvm_tarifa = float(hvm_row["tarifa_implicita_cop_kwh"])
    else:
        hvm_autoconsumo = 0.4097
        hvm_tarifa = 1200.0

    scenarios: dict[str, dict] = {
        "connplast_ml_contado": simulate_solar_investment(
            kwp=45.15,
            perfil_cliente="Empresa Comercial (15-50 kWp)",
            es_trifasico=True,
            escenario="esperado",
            modalidad="contado",
            params_df=params_df,
            models_dir=models_dir,
        ),
        "connplast_ml_financiado": simulate_solar_investment(
            kwp=45.15,
            perfil_cliente="Empresa Comercial (15-50 kWp)",
            es_trifasico=True,
            escenario="esperado",
            modalidad="financiado",
            params_df=params_df,
            models_dir=models_dir,
        ),
        "connplast_oficial_contado": simulate_solar_investment(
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
            params_df=params_df,
            models_dir=models_dir,
        ),
        "connplast_oficial_financiado": simulate_solar_investment(
            kwp=45.15,
            perfil_cliente="Empresa Comercial (15-50 kWp)",
            cuv_cop_kwh=903.0,
            comercializacion_c_cop_kwh=71.0,
            contribucion_pct=0.20,
            autoconsumo_pct=0.50,
            capex_total_override=161_180_759.0,
            generacion_anio1_override=56_889.0,
            es_trifasico=True,
            modalidad="financiado",
            incluir_ley1715=True,
            params_df=params_df,
            models_dir=models_dir,
        ),
        "hotel_villa_del_mar_contado": simulate_solar_investment(
            kwp=25.74,
            perfil_cliente="Empresa Comercial (15-50 kWp)",
            cuv_cop_kwh=hvm_tarifa,
            contribucion_pct=0.0,
            autoconsumo_pct=hvm_autoconsumo,
            es_trifasico=True,
            escenario="esperado",
            modalidad="contado",
            params_df=params_df,
            models_dir=models_dir,
        ),
        "cr_siena_contado": simulate_solar_investment(
            kwp=34.0,
            perfil_cliente="Conjunto Residencial (>15 kWp)",
            es_trifasico=True,
            escenario="esperado",
            modalidad="contado",
            params_df=params_df,
            models_dir=models_dir,
        ),
        "industrial_80kwp_contado": simulate_solar_investment(
            kwp=80.0,
            perfil_cliente="Empresa Industrial (50-100 kWp)",
            es_trifasico=True,
            escenario="esperado",
            modalidad="contado",
            params_df=params_df,
            models_dir=models_dir,
        ),
        "residencial_10kwp_contado": simulate_solar_investment(
            kwp=10.0,
            perfil_cliente="Conjunto Residencial (<=15 kWp)",
            es_trifasico=False,
            escenario="esperado",
            modalidad="contado",
            params_df=params_df,
            models_dir=models_dir,
        ),
    }

    scenario_labels = {
        "connplast_ml_contado": "CONNPLAST Calibrado ML (HuberRegressor — Contado)",
        "connplast_ml_financiado": "CONNPLAST Calibrado ML (HuberRegressor — Financiado)",
        "connplast_oficial_contado": "CONNPLAST Oficial (PVsyst / Propuesta Voltio)",
        "connplast_oficial_financiado": "CONNPLAST Oficial (PVsyst / Propuesta Voltio — Financiado)",
        "hotel_villa_del_mar_contado": "Hotel Villa del Mar (25,74 kWp — Contado)",
        "cr_siena_contado": "CR Siena (34,0 kWp — Contado)",
        "industrial_80kwp_contado": "Proyecto Industrial (80,0 kWp — Contado)",
        "residencial_10kwp_contado": "Proyecto Residencial Pequeño (10,0 kWp — Contado)",
    }

    summary_payload: dict[str, dict] = {"escenarios": {}}
    for key, res in scenarios.items():
        parquet_path = gold_dir / f"simulacion_{key}.parquet"
        res["tabla_anual"].to_parquet(parquet_path, index=False)
        summary_payload["escenarios"][key] = {
            "etiqueta": scenario_labels[key],
            **res["kpis"],
            "ml_info": res["ml_info"],
            "archivo_tabla": parquet_path.name,
        }
        log.info(
            "Simulación [%s]: Gen1=%.0f kWh | VPN=$%s | TIR=%s%% | Payback=%s",
            key,
            res["kpis"]["generacion_anio1_kwh"],
            f"{res['kpis']['vpn_cop']:,.0f}",
            res["kpis"]["tir_pct"],
            res["kpis"]["payback_exacto_texto"],
        )

    # Auditoría de convergencia CONNPLAST (ML real vs PVsyst / Propuesta Voltio)
    ml_c = scenarios["connplast_ml_contado"]["kpis"]
    of_c = scenarios["connplast_oficial_contado"]["kpis"]
    cotiz_connplast = estimate_capex_cotizador_voltio(45.15, es_trifasico=True, margen=0.40)

    summary_payload["validacion_connplast"] = {
        "etiqueta_referencia": scenario_labels["connplast_oficial_contado"],
        "fuente_propuesta_oficial": "PVsyst (Modelo Financiero - CONNPLAST.xlsx, 45.15 kWp, 1.260 kWh/kWp·año)",
        "generacion_ml_kwh_anio": ml_c["generacion_anio1_kwh"],
        "generacion_oficial_pvsyst_kwh_anio": of_c["generacion_anio1_kwh"],
        "brecha_generacion_pct": round(
            ((ml_c["generacion_anio1_kwh"] / of_c["generacion_anio1_kwh"]) - 1.0) * 100.0, 2
        ),
        "vpn_ml_contado_cop": ml_c["vpn_cop"],
        "vpn_oficial_contado_cop": of_c["vpn_cop"],
        "tir_ml_contado_pct": ml_c["tir_pct"],
        "tir_oficial_contado_pct": of_c["tir_pct"],
        "capex_oficial_cop": of_c["capex_total_cop"],
        "capex_cotizador_estimado_cop": cotiz_connplast["capex_total_cop"],
        "backtest_cotizador_pct": round(
            ((cotiz_connplast["capex_total_cop"] / of_c["capex_total_cop"]) - 1.0) * 100.0, 2
        ),
    }

    out_json = gold_dir / GOLD_SIMULACION_RESUMEN_NAME
    out_json.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log.info("Resumen financiero guardado en %s", out_json)
    return summary_payload
