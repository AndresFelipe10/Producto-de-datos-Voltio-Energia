# Desarrollo de un producto de datos para la estimación de rendimiento, detección de ineficiencias operativas y simulación financiera (ROI) en sistemas solares fotovoltaicos de Voltio Energía

Producto de datos de Ciencia de Datos e Inteligencia Artificial construido bajo arquitectura **Medallion** sobre telemetría real de **Huawei FusionSolar** y parámetros financieros oficiales de **Voltio Energía** (Santiago de Cali, Colombia — diseño, instalación y O&M de sistemas solares fotovoltaicos comerciales, industriales y copropiedades).

**Autores:**
- Andrés Felipe Grajales Campo (Ingeniería de Sistemas — Diplomado en IA y Ciencia de Datos, Universidad Libre Seccional Cali)
- Jhon Eferson Obando Muñoz (Ingeniería Industrial — Diplomado en IA y Ciencia de Datos, Universidad Libre Seccional Cali)

## Comandos rápidos

```bash
python3 -m venv .venv && source .venv/bin/activate
make install     # Instala el paquete en modo editable y herramientas dev (incluye openpyxl)
make pipeline    # Ejecuta las 5 etapas: ingestion -> silver -> gold -> train -> simulate
make test        # Ejecuta la suite de pruebas automáticas con pytest
make lint        # Verifica estilo y calidad de código con ruff
```

También es posible ejecutar cada etapa individualmente:

```bash
make ingest      # 7 Excel de data/raw/ -> data/bronze/ + SHA-256 + calidad
make silver      # Normalización, cruces 1:1, métricas operativas y banderas -> data/silver/
make gold        # KPIs de flota, diagnóstico por planta, lucro cesante y pruebas -> data/gold/
make train       # K-Means (k=3) y regresión GroupKFold (HuberRegressor) -> models/ + data/gold/
make simulate    # Simulador financiero real Voltio (CREG 174, Ley 1715, crédito FNG) -> data/gold/
```

## Arquitectura del proyecto (Medallion + Simulador Financiero)

- `config/parametros_comerciales.csv`: Parámetros reales versionados en Git, calibrados a partir del *Cotizador Voltio 2026*, *Modelo Financiero oficial (caso CONNPLAST)* y *Factura real EMCALI sep-2026* (`CUv = $903,77/kWh`, `C = $71,50/kWh`, `G = $403,41/kWh`, 5 perfiles de cliente).
- `flows/`: Código modular y reproducible del pipeline:
  - `00_ingestion.py`: Ingesta fiel de los 7 archivos `.xlsx` reales de `data/raw/` hacia `data/bronze/*.csv`, descartando hojas vacías y generando `_ingestion_metadata.json` (SHA-256) y `_quality_report.json`.
  - `01_data_engineering.py`: Funciones puras encadenadas con `.pipe()` que producen 4 tablas Silver (`inversores_silver.parquet`, `flota_mensual_silver.parquet`, `cr_siena_silver.parquet`, `hotel_villa_del_mar_silver.parquet`).
  - `03_aggregation.py`: Agregaciones gerenciales Gold (`flota_mensual_kpis.parquet`, `diagnostico_calidad_plantas.parquet`, `cr_siena_comparativo_fases.parquet`, `hotel_villa_del_mar_resumen.parquet`, `lucro_cesante_estimado.parquet`, `pruebas_estadisticas.json`).
  - `05_ml_models.py`: Segmentación operativa no supervisada (`voltio_clustering_v1.joblib`) y estimación supervisada de rendimiento sin fuga por planta vía `GroupKFold(n_splits=5)` (`voltio_regression_v1.joblib`).
  - `06_financial_simulator.py`: Simulador financiero solar (`simulate_solar_investment` y `estimate_capex_cotizador_voltio`) en modalidades **contado** y **financiado**, con validación directa contra **`CONNPLAST Oficial (PVsyst / Propuesta Voltio)`** (`45,15 kWp`, `56.889 kWh/año`) y 4 casos adicionales de Voltio Energía.
  - `common/`: Rutas relativas (`paths.py`), configuración `.env` (`config.py`), huella SHA-256 (`hashing.py`) y logging (`logging.py`).
  - `job.py`: Orquestador CLI de las 5 etapas (`ingestion -> silver -> gold -> train -> simulate`).
- `notebooks/`: Cuadernos reproducibles de análisis (`02_exploracion.ipynb`) y modelado + simulación financiera (`04_modelado.ipynb`), que consumen únicamente salidas de `Bronze`/`Silver`/`Gold`/`Models`.
- `reports/`: Documentación técnica con cifras reales de ejecución (`conclusiones_eda.md`, `problema_ml.md`, `model_card.md`).
- `tests/`: Suite `pytest` por etapa, incluyendo prueba de regresión financiera exacta contra el Modelo Financiero oficial de Voltio Energía (caso CONNPLAST).
- `data/` y `models/`: Capas de datos y artefactos `.joblib` generados localmente (ignorados por Git).

## Fuentes reales de telemetría (`data/raw/`)

1. `Informe del inversor_2026 (8).xlsx` (`Sheet1`, `header=1`, 86 inversores / 53 plantas): rendimiento YTD 2026, capacidad de cadenas (kWp), energía específica, potencia máxima CA y horas de conexión a red.
2. `INVERSORES.xlsx` (`Info dispositivo`, `header=0`, 141 dispositivos): cruce exacto 1 a 1 con los 86 inversores (estado, modelo Huawei, SN, software) más 55 sensores de energía `Meter-1` (42 en línea, 13 fuera de línea en 12 plantas).
3. `Informe de plantas_2026.xlsx` (`Sheet1`, `header=1`, 11 meses `2026-01` a `2026-11`): consolidado mensual de generación, exportación, consumo, autoconsumo, CO₂ evitado e ingresos.
4. `ALARMAS DE FALLAS.xlsx` (`Alarmas actuales2026-11-28`, `header=0`, 5 alarmas activas gravedad `Mayor`): 4 de conexión Dongle (`999999999`) y 1 falla de inversor (`2067` en `VISEPAS`).
5. `Informe de plantas_Hotel Villa del Mar_10-2026.xlsx` (`Sheet1`, `header=1`, 31 días oct-2026, `25,74 kWp`): caso de validación comercial con tarifa implícita exacta de `$1.200 COP/kWh`.
6. `Informe de plantas_CR Siena_06-08-2026_04-09-2026.xlsx` y `Informe de plantas_CR Siena_06-09-2026_06-10-2026.xlsx` (`Sheet1`, `header=1`, 61 días, `34,0 kWp`): experimento natural antes y después de la liberación del recorte de potencia del `2026-09-13`.
