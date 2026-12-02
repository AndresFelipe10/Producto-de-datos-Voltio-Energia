"""Agregaciones: capa Silver -> capa Gold para reportes gerenciales y O&M de Voltio Energía."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from flows.common.config import settings
from flows.common.logging import get_logger
from flows.common.paths import (
    GOLD,
    GOLD_CR_SIENA_COMPARATIVO_NAME,
    GOLD_DIAGNOSTICO_PLANTAS_NAME,
    GOLD_FLOTA_MENSUAL_KPIS_NAME,
    GOLD_HOTEL_VILLA_DEL_MAR_RESUMEN_NAME,
    GOLD_LUCRO_CESANTE_NAME,
    GOLD_PRUEBAS_ESTADISTICAS_NAME,
    SILVER,
    SILVER_CR_SIENA_NAME,
    SILVER_FLOTA_MENSUAL_NAME,
    SILVER_HOTEL_VILLA_DEL_MAR_NAME,
    SILVER_INVERSORES_NAME,
)

log = get_logger(__name__)

CONTRIBUCION_COMERCIAL_PCT = 0.20


def build_flota_mensual_kpis(df_flota: pd.DataFrame) -> pd.DataFrame:
    """Resumen mensual y fila consolidada YTD de la flota 2026 con notas de calidad."""
    out = df_flota.copy()
    out["tipo_registro"] = "mensual"
    out["nota_calidad"] = np.where(
        out["periodo"] == "2026-03",
        "Salto atípico de capacidad instalada reportada (1.539,13 kWp) que deprime energía específica",
        "Tarifa implícita subestimada por plantas sin tarifa configurada en FusionSolar",
    )

    total_rend = float(out["rendimiento_fv_kwh"].sum())
    total_ing = float(out["ingresos_cop"].sum())
    total_auto = float(out["autoconsumo_kwh"].sum())
    total_cons = float(out["consumo_kwh"].sum())
    tarifa_ponderada = total_ing / total_rend if total_rend > 0 else np.nan
    tarifa_promedio_mensual = float(out["tarifa_implicita_cop_kwh"].mean())

    summary_row = pd.DataFrame(
        [
            {
                "periodo": "CONSOLIDADO_2026_YTD",
                "fecha_mes": pd.NaT,
                "capacidad_kwp": float(out["capacidad_kwp"].iloc[-1]),
                "rendimiento_fv_kwh": total_rend,
                "rendimiento_inversor_kwh": float(out["rendimiento_inversor_kwh"].sum()),
                "energia_exportada_kwh": float(out["energia_exportada_kwh"].sum()),
                "importacion_kwh": float(out["importacion_kwh"].sum()),
                "energia_especifica_kwh_kwp": float(out["energia_especifica_kwh_kwp"].sum()),
                "consumo_kwh": total_cons,
                "autoconsumo_kwh": total_auto,
                "potencia_max_kw": float(out["potencia_max_kw"].max()),
                "co2_evitado_ton": float(out["co2_evitado_ton"].sum()),
                "ahorro_carbono_ton": float(out["ahorro_carbono_ton"].sum()),
                "ingresos_cop": total_ing,
                "tarifa_implicita_cop_kwh": tarifa_ponderada,
                "ingresos_por_kwp_mes": float(out["ingresos_por_kwp_mes"].mean()),
                "tasa_autoconsumo_pct": (total_auto / total_rend) * 100.0 if total_rend > 0 else np.nan,
                "cobertura_solar_pct": (total_auto / total_cons) * 100.0 if total_cons > 0 else np.nan,
                "tipo_registro": "consolidado",
                "nota_calidad": (
                    f"Tarifa implícita promedio mensual=${tarifa_promedio_mensual:,.2f}/kWh vs "
                    f"ponderada=${tarifa_ponderada:,.2f}/kWh; subestimada por plantas sin tarifa "
                    "en FusionSolar"
                ),
            }
        ]
    )
    return pd.concat([out, summary_row], ignore_index=True)


def build_diagnostico_calidad_plantas(df_inv: pd.DataFrame) -> pd.DataFrame:
    """Auditoría operativa y de calidad de datos consolidada por planta."""
    out = (
        df_inv.groupby(["nombre_central", "segmento_cliente"], as_index=False)
        .agg(
            inversores_totales=("nombre_dispositivo", "count"),
            capacidad_total_kwp=("capacidad_kwp", lambda s: float(s.fillna(0).sum())),
            kw_nominal_ac_total=("kw_nominal_ac", "sum"),
            inversores_kwp_faltante=("kwp_valido", lambda s: int((~s).sum())),
            inversores_fuera_linea=("inversor_en_linea", lambda s: int((~s).sum())),
            n_sensores=("n_sensores", "max"),
            sensores_offline=("sensores_offline", "max"),
            sensor_energia_offline=("sensor_energia_offline", "any"),
            tiene_alarma_activa=("tiene_alarma_activa", "any"),
            nombre_alarma=(
                "nombre_alarma",
                lambda s: "; ".join(sorted({str(v) for v in s.dropna()})) or None,
            ),
            inversores_recorte_detectado=("posible_recorte_potencia", "sum"),
            inversores_aptos_ml=("apto_entrenamiento", "sum"),
            eficiencia_horaria_media=("eficiencia_horaria", "mean"),
            indice_aprovechamiento_dc_medio=("indice_aprovechamiento_dc", "mean"),
            indice_aprovechamiento_ac_medio=("indice_aprovechamiento_ac", "mean"),
            rendimiento_total_kwh=("rendimiento_kwh", "sum"),
            duracion_conexion_media_h=("duracion_conexion_h", "mean"),
        )
    )
    out["inversores_recorte_detectado"] = out["inversores_recorte_detectado"].astype(int)
    out["inversores_aptos_ml"] = out["inversores_aptos_ml"].astype(int)

    conditions = [
        (out["inversores_recorte_detectado"] > 0) | (out["inversores_fuera_linea"] > 0),
        out["tiene_alarma_activa"] | out["sensor_energia_offline"],
        out["inversores_kwp_faltante"] > 0,
    ]
    out["prioridad_om"] = np.select(conditions, ["Critica", "Alta", "Media"], default="Normal")
    return out.sort_values(
        by=["inversores_recorte_detectado", "inversores_fuera_linea", "sensor_energia_offline", "nombre_central"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)


def build_cr_siena_comparativo_fases(df_siena: pd.DataFrame) -> pd.DataFrame:
    """Comparativo de generación y potencia en CR Siena (limitada vs liberada, con/sin atípico)."""
    rows = []
    for scenario, sub in [
        ("con_atipico", df_siena),
        ("sin_atipico", df_siena[~df_siena["dia_atipico"]]),
    ]:
        lim_mean = float(sub.loc[sub["fase"] == "limitada", "rendimiento_fv_kwh"].mean())
        for fase in ["limitada", "liberada"]:
            grp = sub[sub["fase"] == fase]
            mean_kwh = float(grp["rendimiento_fv_kwh"].mean())
            delta_kwh = mean_kwh - lim_mean
            inc_pct = ((mean_kwh / lim_mean) - 1.0) * 100.0 if lim_mean > 0 else np.nan
            rows.append(
                {
                    "escenario": scenario,
                    "fase": fase,
                    "n_dias": len(grp),
                    "rendimiento_promedio_kwh_dia": round(mean_kwh, 3),
                    "rendimiento_mediana_kwh_dia": round(float(grp["rendimiento_fv_kwh"].median()), 3),
                    "rendimiento_std_kwh_dia": round(float(grp["rendimiento_fv_kwh"].std(ddof=1)), 3),
                    "potencia_max_promedio_kw": round(float(grp["potencia_max_kw"].mean()), 3),
                    "potencia_max_pico_kw": round(float(grp["potencia_max_kw"].max()), 3),
                    "eficiencia_diaria_promedio_kwh_kwp": round(
                        float(grp["eficiencia_diaria_kwh_kwp"].mean()), 3
                    ),
                    "delta_rendimiento_vs_limitada_kwh_dia": round(delta_kwh, 3),
                    "incremento_pct_vs_limitada": round(inc_pct, 2),
                }
            )
    return pd.DataFrame(rows)


def build_hotel_villa_del_mar_resumen(df_hvm: pd.DataFrame) -> pd.DataFrame:
    """Resumen operativo y comercial de Hotel Villa del Mar en octubre 2026."""
    total_gen = float(df_hvm["rendimiento_fv_kwh"].sum())
    total_auto = float(df_hvm["autoconsumo_kwh"].sum())
    total_exp = float(df_hvm["energia_exportada_kwh"].sum())
    total_imp = float(df_hvm["importacion_kwh"].sum())
    total_cons = float(df_hvm["consumo_kwh"].sum())
    total_ing = float(df_hvm["ingresos_cop"].sum())
    n_dias = len(df_hvm)

    return pd.DataFrame(
        [
            {
                "planta": "Hotel Villa del Mar",
                "periodo": "2026-10",
                "n_dias": n_dias,
                "capacidad_kwp": float(df_hvm["capacidad_kwp"].iloc[0]),
                "rendimiento_total_kwh": round(total_gen, 2),
                "rendimiento_promedio_dia_kwh": round(total_gen / n_dias, 2),
                "autoconsumo_total_kwh": round(total_auto, 2),
                "autoconsumo_promedio_dia_kwh": round(total_auto / n_dias, 2),
                "exportacion_total_kwh": round(total_exp, 2),
                "exportacion_promedio_dia_kwh": round(total_exp / n_dias, 2),
                "importacion_total_kwh": round(total_imp, 2),
                "consumo_total_kwh": round(total_cons, 2),
                "consumo_promedio_dia_kwh": round(total_cons / n_dias, 2),
                "tasa_autoconsumo_pct": round((total_auto / total_gen) * 100.0, 2),
                "tasa_exportacion_pct": round((total_exp / total_gen) * 100.0, 2),
                "cobertura_solar_pct": round((total_auto / total_cons) * 100.0, 2),
                "eficiencia_diaria_promedio_kwh_kwp": round(
                    float(df_hvm["energia_especifica_kwh_kwp"].mean()), 3
                ),
                "potencia_max_promedio_kw": round(float(df_hvm["potencia_max_kw"].mean()), 3),
                "potencia_max_pico_kw": round(float(df_hvm["potencia_max_kw"].max()), 3),
                "tarifa_implicita_cop_kwh": round(total_ing / total_gen, 2),
                "ingresos_totales_cop": round(total_ing, 2),
                "ingresos_promedio_dia_cop": round(total_ing / n_dias, 2),
                "co2_evitado_total_ton": round(float(df_hvm["co2_evitado_ton"].sum()), 4),
            }
        ]
    )


def build_lucro_cesante_estimado(
    df_inv: pd.DataFrame,
    df_flota: pd.DataFrame,
    df_siena: pd.DataFrame,
    reference_cuv: float | None = None,
    annual_solar_hours: float | None = None,
) -> pd.DataFrame:
    """Cuantifica lucro cesante en kWh/mes y COP/mes bajo 3 referencias tarifarias reales."""
    cuv_base = settings.reference_cuv_cop_kwh if reference_cuv is None else reference_cuv
    cuv_efectiva_com = cuv_base * (1.0 + CONTRIBUCION_COMERCIAL_PCT)
    tarifa_flota = float(df_flota["ingresos_cop"].sum() / df_flota["rendimiento_fv_kwh"].sum())
    hrs_mes = (settings.annual_solar_hours if annual_solar_hours is None else annual_solar_hours) / 12.0

    sanos = df_inv[df_inv["apto_entrenamiento"]]
    ef_mediana_dc = float(sanos["eficiencia_horaria"].median())
    ef_mediana_ac = float(sanos["eficiencia_horaria_ac"].median())

    rows: list[dict] = []

    def _add_row(
        caso: str,
        planta: str,
        dispositivos: str,
        n_inv: int,
        causa: str,
        kwh_mes: float,
        metodologia: str,
    ) -> None:
        kwh_val = max(0.0, float(kwh_mes))
        rows.append(
            {
                "caso": caso,
                "nombre_central": planta,
                "dispositivos": dispositivos,
                "n_inversores_afectados": int(n_inv),
                "causa_operativa": causa,
                "kwh_perdidos_mes": round(kwh_val, 2),
                "tarifa_flota_cop_kwh": round(tarifa_flota, 2),
                "lucro_cesante_flota_cop_mes": round(kwh_val * tarifa_flota, 0),
                "tarifa_cuv_emcali_cop_kwh": round(cuv_base, 2),
                "lucro_cesante_cuv_cop_mes": round(kwh_val * cuv_base, 0),
                "tarifa_efectiva_comercial_cop_kwh": round(cuv_efectiva_com, 2),
                "lucro_cesante_efectiva_cop_mes": round(kwh_val * cuv_efectiva_com, 0),
                "metodologia": metodologia,
            }
        )

    # 1. CR Siena: brecha real observada entre fase liberada y fase limitada (x 30 días)
    lim_mean = float(df_siena.loc[df_siena["fase"] == "limitada", "rendimiento_fv_kwh"].mean())
    lib_mean = float(df_siena.loc[df_siena["fase"] == "liberada", "rendimiento_fv_kwh"].mean())
    siena_kwh_mes = (lib_mean - lim_mean) * 30.0
    siena_devs = ", ".join(
        df_inv.loc[df_inv["nombre_central"] == "CR Siena", "nombre_dispositivo"].tolist()
    )
    _add_row(
        caso="CR Siena (recorte histórico medido)",
        planta="CR Siena",
        dispositivos=siena_devs or "INV-6T2589005138",
        n_inv=1,
        causa="Recorte de potencia a 4.00 kW previo a liberación 2026-09-13 (Meter-1 offline)",
        kwh_mes=siena_kwh_mes,
        metodologia="Brecha real diaria (liberada - limitada) x 30 días",
    )

    # 2. Hotel la Estrella: 3 inversores recortados a 1.00 kW vs mediana de eficiencia horaria sana
    hle = df_inv[
        (df_inv["nombre_central"] == "Hotel la Estrella") & df_inv["posible_recorte_potencia"]
    ]
    if not hle.empty:
        hle_kwh_mes = float(
            (hle["capacidad_kwp"] * np.maximum(0.0, ef_mediana_dc - hle["eficiencia_horaria"]) * hrs_mes).sum()
        )
        _add_row(
            caso="Hotel la Estrella (recorte activo 1.00 kW)",
            planta="Hotel la Estrella",
            dispositivos=", ".join(hle["nombre_dispositivo"].tolist()),
            n_inv=len(hle),
            causa="3 inversores en modo seguro (1.00 kW) con Meter-1 fuera de línea",
            kwh_mes=hle_kwh_mes,
            metodologia="Brecha vs mediana eficiencia horaria flota sana x 341.7 h/mes",
        )

    # 3. Otros inversores con recorte de potencia o fuera de línea
    otros = df_inv[
        (df_inv["posible_recorte_potencia"] | (~df_inv["inversor_en_linea"]))
        & (df_inv["nombre_central"] != "Hotel la Estrella")
    ].copy()
    for planta, grp in otros.groupby("nombre_central"):
        kwh_total = 0.0
        has_recorte = bool(grp["posible_recorte_potencia"].any())
        has_offline = bool((~grp["inversor_en_linea"]).any())
        causas = []
        if has_recorte:
            causas.append("Recorte de potencia / baja carga AC")
        if has_offline:
            causas.append("Inversor fuera de línea")

        for _, row in grp.iterrows():
            if not bool(row["inversor_en_linea"]):
                # Inversor detenido actualmente: pérdida mensual esperada total por inactividad
                if bool(row["kwp_valido"]):
                    kwh_total += float(row["capacidad_kwp"]) * ef_mediana_dc * hrs_mes
                else:
                    kwh_total += float(row["kw_nominal_ac"]) * ef_mediana_ac * hrs_mes
            else:
                # Inversor en línea pero recortado
                if bool(row["kwp_valido"]):
                    gap_ef = max(0.0, ef_mediana_dc - float(row["eficiencia_horaria"]))
                    kwh_total += float(row["capacidad_kwp"]) * gap_ef * hrs_mes
                else:
                    gap_ac = max(0.0, ef_mediana_ac - float(row["eficiencia_horaria_ac"]))
                    kwh_total += float(row["kw_nominal_ac"]) * gap_ac * hrs_mes

        metodologia = (
            "Potencial mensual perdido por indisponibilidad (mediana flota sana x 341.7 h/mes)"
            if has_offline and not has_recorte
            else "Brecha vs mediana eficiencia horaria AC/DC de flota sana x 341.7 h/mes"
        )
        _add_row(
            caso=f"{planta} ({' / '.join(causas)})",
            planta=str(planta),
            dispositivos=", ".join(grp["nombre_dispositivo"].tolist()),
            n_inv=len(grp),
            causa="; ".join(causas),
            kwh_mes=kwh_total,
            metodologia=metodologia,
        )

    return pd.DataFrame(rows).sort_values("kwh_perdidos_mes", ascending=False).reset_index(drop=True)


def run_statistical_tests(df_inv: pd.DataFrame, df_siena: pd.DataFrame) -> dict:
    """Pruebas de hipótesis sobre CR Siena y asociación entre sensor Meter-1 offline y anomalías."""
    cr_siena_tests: dict[str, dict] = {}
    for label, sub in [
        ("con_atipico", df_siena),
        ("sin_atipico", df_siena[~df_siena["dia_atipico"]]),
    ]:
        lim = sub.loc[sub["fase"] == "limitada", "rendimiento_fv_kwh"]
        lib = sub.loc[sub["fase"] == "liberada", "rendimiento_fv_kwh"]
        u_stat, p_u = stats.mannwhitneyu(lib, lim, alternative="two-sided")
        t_stat, p_t = stats.ttest_ind(lib, lim, equal_var=False)
        cr_siena_tests[label] = {
            "n_limitada": len(lim),
            "n_liberada": len(lib),
            "media_limitada_kwh_dia": round(float(lim.mean()), 3),
            "media_liberada_kwh_dia": round(float(lib.mean()), 3),
            "mediana_limitada_kwh_dia": round(float(lim.median()), 3),
            "mediana_liberada_kwh_dia": round(float(lib.median()), 3),
            "incremento_pct": round(((float(lib.mean()) / float(lim.mean())) - 1.0) * 100.0, 2),
            "mann_whitney_u": float(u_stat),
            "mann_whitney_p_value": float(p_u),
            "welch_t_stat": float(t_stat),
            "welch_p_value": float(p_t),
        }

    def _contingency_test(x: pd.Series, y: pd.Series) -> dict:
        ct = pd.crosstab(x.astype(bool), y.astype(bool)).reindex(
            index=[False, True], columns=[False, True], fill_value=0
        )
        odds, p_fisher = stats.fisher_exact(ct)
        chi2, p_chi2, dof, _ = stats.chi2_contingency(ct)
        return {
            "n": len(x),
            "tabla_2x2": {
                "sensor_ok_normal": int(ct.loc[False, False]),
                "sensor_ok_evento": int(ct.loc[False, True]),
                "sensor_offline_normal": int(ct.loc[True, False]),
                "sensor_offline_evento": int(ct.loc[True, True]),
            },
            "odds_ratio": None if np.isinf(odds) else round(float(odds), 4),
            "odds_ratio_inf": bool(np.isinf(odds)),
            "fisher_p_value": float(p_fisher),
            "chi2_stat": round(float(chi2), 4),
            "chi2_p_value": float(p_chi2),
            "dof": int(dof),
        }

    valid = df_inv[df_inv["kwp_valido"]].copy()
    p25_ef = float(df_inv.loc[df_inv["apto_entrenamiento"], "eficiencia_horaria"].quantile(0.25))
    valid["baja_eficiencia"] = (valid["eficiencia_horaria"] < p25_ef) | valid["posible_recorte_potencia"]

    sensor_tests = {
        "kwp_valido_sensor_offline_vs_recorte": _contingency_test(
            valid["sensor_energia_offline"], valid["posible_recorte_potencia"]
        ),
        "flota_total_sensor_offline_vs_recorte_o_inversor_offline": _contingency_test(
            df_inv["sensor_energia_offline"],
            df_inv["posible_recorte_potencia"] | (~df_inv["inversor_en_linea"]),
        ),
        "kwp_valido_sensor_offline_vs_baja_eficiencia_p25": _contingency_test(
            valid["sensor_energia_offline"], valid["baja_eficiencia"]
        ),
    }

    return {
        "cr_siena_liberacion_recorte": cr_siena_tests,
        "sensor_energia_offline_asociacion": sensor_tests,
    }


def run(in_dir: Path | None = None, out_dir: Path = GOLD) -> Path:
    """Genera todas las tablas analíticas Parquet y pruebas estadísticas JSON en data/gold/."""
    silver_dir = Path(in_dir) if in_dir else SILVER
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_inv = pd.read_parquet(silver_dir / SILVER_INVERSORES_NAME)
    df_flota = pd.read_parquet(silver_dir / SILVER_FLOTA_MENSUAL_NAME)
    df_siena = pd.read_parquet(silver_dir / SILVER_CR_SIENA_NAME)
    df_hvm = pd.read_parquet(silver_dir / SILVER_HOTEL_VILLA_DEL_MAR_NAME)

    tables = {
        GOLD_FLOTA_MENSUAL_KPIS_NAME: build_flota_mensual_kpis(df_flota),
        GOLD_DIAGNOSTICO_PLANTAS_NAME: build_diagnostico_calidad_plantas(df_inv),
        GOLD_CR_SIENA_COMPARATIVO_NAME: build_cr_siena_comparativo_fases(df_siena),
        GOLD_HOTEL_VILLA_DEL_MAR_RESUMEN_NAME: build_hotel_villa_del_mar_resumen(df_hvm),
        GOLD_LUCRO_CESANTE_NAME: build_lucro_cesante_estimado(df_inv, df_flota, df_siena),
    }

    for filename, table in tables.items():
        table.to_parquet(out_dir / filename, index=False)
        log.info("Gold [%s]: %d filas x %d cols", filename, *table.shape)

    stat_results = run_statistical_tests(df_inv, df_siena)
    (out_dir / GOLD_PRUEBAS_ESTADISTICAS_NAME).write_text(
        json.dumps(stat_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log.info("Gold [%s] generado correctamente.", GOLD_PRUEBAS_ESTADISTICAS_NAME)
    return out_dir
