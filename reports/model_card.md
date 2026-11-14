# Model Card — `voltio_anomaly_model_v1`

- **Propósito:** Detectar caídas anómalas de rendimiento en plantas solares fotovoltaicas de Voltio Energía aislando factores climáticos (irradiancia, temperatura, lluvia).
- **Datos de entrenamiento:** Capa Silver (`data/silver/voltio_silver.parquet`), verificada mediante huella SHA-256 registrada en `models/voltio_anomaly_model_v1.metadata.json`.
- **Variables empleadas:**
  - Numéricas: `StringCapacity_kWp`, `GlobalIrradiance_kWh_m2`, `AmbientTemp_C` (imputada sin fuga con `GroupTempImputer`), `Precipitation_mm`, `SunHours`, `MaxPower_kW`, `GridConnectionHours`.
  - Categóricas: `PlantName`, `NaturalRainCleaning`.
- **Variables excluidas por riesgo de fuga de datos:** `PVYield_kWh`, `SpecificEnergy_kWh_kWp`, `PerformanceRatio`, `LostEnergy_kWh` y `UnproducedEnergyCost_COP` (ya que definen directamente la caída posterior al evento).
- **Reproducibilidad:** Ejecutar `make pipeline` desde la raíz del proyecto.
