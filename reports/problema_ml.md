# Formulación del Problema de Machine Learning — Voltio Energía

| Decisión | Definición para Voltio Energía |
|---|---|
| **Tipo de problema** | Clasificación binaria supervisada (detección de anomalía de rendimiento) y estimación de pérdida energética |
| **Variable objetivo** | `PerformanceAnomaly` (1 = caída anómala que requiere revisión O&M, 0 = operación normal según clima) |
| **Unidad de análisis y momento de predicción** | Registro diario por planta/inversor al cierre del ciclo solar diario |
| **Métrica principal** | ROC-AUC y F1-Score (balance entre no enviar cuadrillas en vano y no pasar por alto fallas reales) |
| **Métricas secundarias** | Precisión, Recall, Exactitud |
| **Costo de errores** | **Falso Positivo:** costo logístico de despachar una cuadrilla innecesariamente. **Falso Negativo:** pérdida acumulada en COP por energía no generada y deterioro del ROI del cliente |
| **Criterio de éxito** | Superar el baseline ingenuo y la regla simple de umbral fijo en validación cruzada estratificada |
