# Model Card — Productos ML y Simulador Financiero de Voltio Energía

## 1. Identificación de artefactos

| Artefacto | Propósito | Algoritmo | Archivo |
|---|---|---|---|
| **`voltio_clustering_v1`** | Segmentar inversores operativos (`kWp > 0`) en 3 perfiles de desempeño O&M | `StandardScaler + KMeans(k=3, n_init=20)` | `models/voltio_clustering_v1.joblib` |
| **`voltio_regression_v1`** | Estimar rendimiento energético (kWh) a partir de capacidad DC/AC, horas y fases | `StandardScaler + HuberRegressor(max_iter=1000)` | `models/voltio_regression_v1.joblib` |
| **Simulador Financiero** | Proyectar flujo de caja a 25 años (CREG 174, Ley 1715, FNG), VPN, TIR y Payback | Motor determinístico calibrado por ML | `flows/06_financial_simulator.py` |

La trazabilidad completa (`data_sha256` de `data/silver/inversores_silver.parquet`, `model_sha256`, versiones de Python/scikit-learn/pandas/numpy y métricas) se persiste automáticamente en `models/*.metadata.json`.

## 2. Desempeño verificado en ejecución real

### 2.1 Clustering (`voltio_clustering_v1`, `n = 65` inversores, `45` plantas)
- Evaluación de malla `Silhouette Score`: `k = 2` (`0,5059`), **`k = 3` (`0,4413`, seleccionado)**, `k = 4` (`0,4507`).
- Perfiles resultantes:
  - **Alto Desempeño** (`n = 29`, `24` plantas): `eficiencia_horaria` media `0,3110 kWh/kWp·h`, `indice_aprovechamiento_dc` medio `0,9666`, sensor offline `17,24 %`.
  - **Desempeño Intermedio / Subutilizado** (`n = 24`, `18` plantas): `eficiencia_horaria` media `0,1953 kWh/kWp·h`, `indice_aprovechamiento_dc` medio `0,8136`, sensor offline `16,67 %`.
  - **Crítico / Recortado** (`n = 12`, `9` plantas): `eficiencia_horaria` media `0,1049 kWh/kWp·h`, `indice_aprovechamiento_dc` medio `0,3873`, sensor offline `41,67 %`.

### 2.2 Regresión supervisada (`voltio_regression_v1`, `GroupKFold(n_splits=5)` por `nombre_central`, `n = 51` inversores, `37` plantas)

| Modelo | R² CV (media ± std) | RMSE CV (kWh) | MAE CV (kWh) | R² Train |
|---|---:|---:|---:|---:|
| **`HuberRegressor` (seleccionado)** | **0,6459 ± 0,5645** | **6.414,94 ± 3.147,40** | **3.815,90 ± 1.426,40** | 0,9172 |
| `Ridge(alpha=10.0)` | 0,6542 ± 0,5185 | 6.541,73 ± 3.587,91 | 4.104,33 ± 1.961,31 | 0,9132 |
| `LinearRegression` | 0,5407 ± 0,5047 | 7.641,71 ± 2.298,60 | 5.028,31 ± 1.091,79 | 0,9401 |
| `RandomForestRegressor(max_depth=4)` | 0,5086 ± 0,7282 | 8.191,52 ± 4.589,36 | 4.477,44 ± 2.200,01 | 0,9729 |
| `DummyRegressor` | -0,6770 ± 1,0208 | 19.550,85 ± 6.430,35 | 14.861,88 ± 3.351,59 | 0,0000 |

- Factores empíricos anualizados de flota sana (`4.100 h/año`, `ratio_dc_ac` mediano `1,1340`):
  - Conservador (P25): `757,47 kWh/kWp·año` (`0,1847 kWh/kWp·h`)
  - Esperado (Mediana): `1.020,95 kWh/kWp·año` (`0,2490 kWh/kWp·h`)
  - Optimista (P75): `1.243,91 kWh/kWp·año` (`0,3034 kWh/kWp·h`)

### 2.3 Validación financiera contra caso oficial `CONNPLAST Oficial (PVsyst / Propuesta Voltio)` (`45,15 kWp`)
- **Reproducción exacta del Modelo Financiero oficial** (insumos de la hoja `Inicio` de `Modelo Financiero - CONNPLAST.xlsx`, diseño **PVsyst** de `45,15 kWp`: `56.889 kWh/año`, CAPEX `\$161.180.759`, `CUv \$903`, `C \$71`, Contribución `20 %`, Ley 1715): Ahorro Año 1 **`\$54,49 M`**, Beneficios tributarios **`\$84,62 M`**, VPN contado **`\$529,26 M`**, TIR **`51,79 %`**, Payback simple `1,80 años` / descontado **`2,24 años` (Año 3)**.
- **Contraste PVsyst / SmartDesign vs. Operación real calibrada por ML (`HuberRegressor`)**:
  - **Frente a la propuesta final en PVsyst (`45,15 kWp`, `56.889 kWh/año`, `1.260 kWh/kWp·año`)**: el modelo `HuberRegressor` estima **`50.823,67 kWh/año`** (`1.125,7 kWh/kWp·año`, brecha de **`-10,66 %`**), resultando en VPN contado de **`\$461,43 M`**, TIR **`47,49 %`** y Payback descontado en **Año 3 (`2,51 años`)**. El Cotizador 2026 estima `\$158,95 M` (`-1,39 %` respecto al presupuesto oficial).
  - **Frente a la simulación técnica alternativa en Huawei SmartDesign (`77,4 kWp`, `135.327,9 kWh/año`, `1.748 kWh/kWp·año` en `CONNPLAST - FUSION SOLAR.pdf`)**: el rendimiento específico teórico de SmartDesign supera en `+38,7 %` al de PVsyst y en `+55,3 %` al calibrado con la telemetría real de la flota sana de Cali (`1.020,95 kWh/kWp·año` mediana; `1.125,7 kWh/kWp·año` predicho para `45,15 kWp`), reforzando el valor de anclar las promesas de ROI a operación real.

## 3. Uso previsto, limitaciones y riesgos

- **Uso previsto**: Priorización de visitas O&M (identificación de plantas recortadas o con `Meter-1` fuera de línea) y simulación técnico-financiera de preventa para sistemas solares en Cali y Valle del Cauca (`5–100 kWp`).
- **Limitaciones honestas**:
  1. **Tamaño muestral reducido**: `n = 51` inversores en `37` plantas sanas explica la alta desviación estándar del `R²` entre pliegues (`± 0,5645`) cuando un pliegue concentra plantas grandes como `Flexofilms` (`82,8 kWp`).
  2. **Sin variables meteorológicas ni geométricas**: No se dispone de irradiancia local, ángulo de inclinación, azimut ni factor de sombreado en los reportes exportados; los resultados reflejan el desempeño promedio observado bajo el clima de Cali 2026.
  3. **Extrapolación fuera de rango**: No se recomienda extrapolar por encima de `100 kWp` ni fuera de la región geográfica sin reentrenar.
  4. **Calibración continua**: Debe reentrenarse (`make pipeline`) al completar los 21 registros sin `kWp` y al incorporar telemetría mensual/horaria adicional.

## 4. Reproducibilidad

Ejecutar desde la raíz del repositorio:

```bash
make pipeline && make test && make lint
```
