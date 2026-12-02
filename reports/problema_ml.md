# Formulación del Problema de Machine Learning — Voltio Energía

El producto de datos descompone el reto técnico y comercial de Voltio Energía en **dos modelos de Machine Learning complementarios** integrados a un **Simulador Financiero Solar (ROI/VPN/TIR)** sin fuga de datos.

## 1. Problema A — Detección de Ineficiencias Operativas (Clustering No Supervisado)

| Decisión | Definición para Voltio Energía |
|---|---|
| **Tipo de problema** | Aprendizaje no supervisado — segmentación operativa mediante `K-Means` (`Pipeline(StandardScaler, KMeans)`) |
| **Unidad de análisis y muestra** | Inversor fotovoltaico con capacidad instalada válida (`kWp > 0`, `n = 65` inversores en `45` plantas) |
| **Variables de entrada** | `eficiencia_horaria` (`kWh/kWp·h`) e `indice_aprovechamiento_dc` (`potencia_max_ca_kw / kWp`). Se excluye explícitamente `energia_especifica` acumulada para eliminar el sesgo de antigüedad YTD |
| **Métrica de evaluación** | `Silhouette Score` sobre malla `k ∈ {2, 3, 4}` (`k=2: 0,5059`, `k=3: 0,4413`, `k=4: 0,4507`) |
| **Decisión seleccionada** | **`k = 3`** por accionabilidad O&M directa: `Alto Desempeño` (`n = 29`), `Desempeño Intermedio / Subutilizado` (`n = 24`) y `Crítico / Recortado` (`n = 12`, donde el `41,67 %` presenta `Meter-1` fuera de línea) |

## 2. Problema B — Estimación de Rendimiento Energético (Regresión Supervisada)

| Decisión | Definición para Voltio Energía |
|---|---|
| **Tipo de problema** | Regresión supervisada para estimar generación acumulada (`rendimiento_kwh`) y calibrar la producción del Año 1 del Simulador Financiero |
| **Variable objetivo** | `rendimiento_kwh` |
| **Unidad de análisis y muestra** | Inversores sanos (`apto_entrenamiento == True`: `n = 51` inversores en `37` plantas, excluyendo `kWp` nulos/cero, offline, alarmas activas, recortes y `< 300 h`) |
| **Predictores físicos (`6`)** | `kwp`, `duracion_conexion_h`, `kwp_x_horas`, `kw_nominal_ac`, `kw_ac_x_horas`, `es_trifasico` |
| **Esquema de validación** | **`GroupKFold(n_splits=5)` agrupado por `nombre_central`** para garantizar cero fuga de información entre inversores de una misma planta |
| **Métricas** | `RMSE` (principal para error en kWh), `MAE` y `R²` (media ± desviación estándar entre pliegues) |
| **Modelos comparados** | `DummyRegressor`, `LinearRegression`, `Ridge(alpha=10.0)`, `HuberRegressor`, `RandomForestRegressor(max_depth=4)` |
| **Modelo seleccionado** | **`HuberRegressor`** (`RMSE = 6.414,94 ± 3.147,40 kWh`, `MAE = 3.815,90 ± 1.426,40 kWh`, `R² = 0,6459 ± 0,5645`) por obtener el menor error de predicción y escalamiento físico monótono entre `10` y `80 kWp` |
| **Calibración de incertidumbre** | Bandas empíricas de la flota sana anualizadas a `4.100 h/año`: conservador P25 (`757,47 kWh/kWp·año`, factor `0,7419`), esperado mediana (`1.020,95 kWh/kWp·año`, factor `1,0000`) y optimista P75 (`1.243,91 kWh/kWp·año`, factor `1,2184`) |

## 3. Integración con el Simulador Financiero (Producto de Datos)

- La generación estimada del Año 1 alimenta `flows/06_financial_simulator.py`, que proyecta 25 años aplicando las reglas oficiales de Voltio Energía (degradación `-2,0 %` Año 2 y `-0,55 %/año` posterior, CREG 174, O&M indexado con inflación del `7 %`, incentivos tributarios Ley 1715 de 2014 y modalidad contado o financiada con FNG).
- **Costo asimétrico del error comercial**: Sobreestimar la generación (como suele ocurrir en simulaciones teóricas ideales sin pérdidas reales de operación) infla el VPN y acorta artificialmente el payback, erosionando la confianza del cliente. Calibrar con telemetría real de la flota sana mitiga este riesgo: para `CONNPLAST`, la calibración `HuberRegressor` (`50.824 kWh/año`, `1.125,7 kWh/kWp·año`) arroja una brecha moderada de `-10,66 %` frente a la propuesta comercial final en **PVsyst (`45,15 kWp`, `56.889 kWh/año`, `1.260 kWh/kWp·año`)** y evidencia el fuerte optimismo de la simulación técnica alternativa en **Huawei SmartDesign (`77,4 kWp`, `135.327,9 kWh/año`, `1.748 kWh/kWp·año`)** respecto a la operación real en Cali.
