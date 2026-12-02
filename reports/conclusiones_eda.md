# Conclusiones del Análisis Exploratorio de Datos (EDA) — Voltio Energía

Todas las cifras de este documento provienen de la ejecución real del pipeline Medallion (`make pipeline`) sobre los 7 archivos Excel de Huawei FusionSolar en `data/raw/` y los parámetros comerciales de `config/parametros_comerciales.csv`.

## 1. Auditoría de calidad y cobertura de la flota (`n = 86` inversores, `53` plantas)

- **Cruce exacto 1 a 1**: Los `86` inversores de `Informe del inversor_2026 (8).xlsx` cruzan al 100 % (0 huérfanos) con los `86` registros `Tipo de dispositivo == 'Inversor'` de `INVERSORES.xlsx`. Se identifican 9 modelos Huawei (`SUN2000-20KTL-M3` con 39 unidades y `SUN2000-10K-LC0` con 27 lideran la flota), permitiendo extraer `kw_nominal_ac` en el 100 % de los equipos.
- **Brechas de completitud en capacidad instalada**: `21` inversores (`24,4 %`) carecen de capacidad DC válida (`17` nulos y `4` en cero), dejando **`n = 65` inversores (`45` plantas)** con `kWp > 0`.
- **Estado operativo y alarmas**:
  - `8` inversores se encuentran `Fuera de línea` (`78` `En ejecución`).
  - `5` inversores presentan recorte severo de potencia (`posible_recorte_potencia`: `3` en `Hotel la Estrella` con `kWp > 0` y `2` en `Licores la amistad Bodega` sin `kWp` cargado).
  - `5` alarmas activas gravedad `Mayor` impactan `6` inversores (`4` Dongles `999999999` en `Transportes K-Ros`, `C.R Habitare Cristales`, `Hotel Mar y Sol`, `APARTAESTUDIOS PISO 1`; y `1` inversor `2067` en `VISEPAS`).
  - `8` inversores acumulan menos de `300` horas de conexión a red (rango global: `43,08 h` a `3.921,92 h`).
- **Muestra sana para entrenamiento supervisado**: Aplicando las 5 banderas de calidad (`kwp_valido & inversor_en_linea & ~tiene_alarma_activa & ~posible_recorte_potencia & horas_suficientes`) resultan **`n = 51` inversores en `37` plantas**.
- **Segmentación de clientes (53 plantas)**: `28` Empresas Comerciales, `22` Conjuntos Residenciales y `3` Empresas Industriales. En priorización O&M: `8` plantas en prioridad `Critica`, `6` en `Alta`, `7` en `Media` y `32` en `Normal`.

## 2. Hallazgos operativos y pruebas estadísticas

### 2.1 Evolución mensual de flota (`2026-01` a `2026-11`, `n = 11` meses)
- Generación acumulada YTD 2026: **`1.099.449,53 kWh`**, ingresos registrados en FusionSolar de **`$680.137.586 COP`** y **`522,24 tCO₂`** evitadas.
- La capacidad reportada crece de `810,66 kWp` en enero a `1.394,41 kWp` en noviembre, con un salto atípico en `2026-03` (`1.539,13 kWp`) que deprime artificialmente la energía específica de ese mes (`52,13 kWh/kWp`).
- **Subestimación tarifaria en FusionSolar**: La tarifa implícita promedio mensual es `$636,13 COP/kWh` y la ponderada es `$618,62 COP/kWh`, significativamente por debajo del `CUv` real de EMCALI (`$903,77 COP/kWh`) debido a plantas sin tarifa configurada en la plataforma (como `CR Siena`, donde `Ingresos ($)` es `NaN`).

### 2.2 Experimento natural en `CR Siena` (`34,0 kWp`, `n = 61` días)
- Antes del `2026-09-13` (fase `limitada`, techo fijo de `4,00 kW`): promedio **`38,29 kWh/día`** (`n = 37`, mediana `39,61 kWh/día`; sin el día atípico `2026-08-10` de `1,43 kWh`: `39,31 kWh/día`, `n = 36`).
- Desde el `2026-09-13` (fase `liberada`, picos `18,26–22,00 kW`): promedio **`99,17 kWh/día`** (`n = 24`, mediana `104,55 kWh/día`).
- **Incremento observado**: **`+159,01 %`** global (`+60,88 kWh/día`, Mann-Whitney U `p = 5,84 × 10⁻¹¹`, Welch t-test `p = 4,87 × 10⁻¹⁶`) y **`+152,27 %`** excluyendo `2026-08-10` (Mann-Whitney `p = 7,46 × 10⁻¹¹`, Welch `p = 7,98 × 10⁻¹⁵`).

### 2.3 Causa raíz física: sensores `Meter-1` fuera de línea
- De `55` sensores de energía instalados en la flota, **`13` están `Fuera de línea` en `12` plantas** (incluyendo `Hotel la Estrella`, `CR Siena` y `Licores la amistad punto de ventas` con 2 medidores offline).
- En inversores con `kWp > 0` (`n = 65`), el **100 % (`3/3`)** de los inversores con recorte activo (`Hotel la Estrella`, limitados a `1,00 kW`) pertenecen a plantas con `Meter-1` fuera de línea frente a `0/51` en plantas con medidor operativo (**prueba exacta de Fisher `p = 0,0083`**, Chi-cuadrado `7,11`, `p = 0,0077`).
- En la flota total (`n = 86`), la presencia de `sensor_energia_offline` se asocia fuertemente con eventos críticos (`recorte o inversor fuera de línea`): `10/21` vs `3/65` (**Fisher `p = 1,86 × 10⁻⁵`**, *Odds Ratio* = `18,79`, Chi-cuadrado `19,65`, `p = 9,31 × 10⁻⁶`).

### 2.4 Validación comercial en `Hotel Villa del Mar` (`25,74 kWp`, oct-2026, `n = 31` días)
- Generación total: `2.082,02 kWh` (`67,16 kWh/día`, `2,609 kWh/kWp·día`), con tarifa implícita exacta de **`$1.200,00 COP/kWh`** e ingresos mensuales de `$2.498.424 COP`.
- Balance energético real: **`40,97 %` autoconsumo** (`853,10 kWh`) y **`59,03 %` exportación a red** (`1.228,92 kWh`), cubriendo el `33,47 %` del consumo mensual total (`2.548,79 kWh`).

## 3. Cuantificación de lucro cesante (`data/gold/lucro_cesante_estimado.parquet`)

Valorado bajo tarifa ponderada de flota (`$618,62/kWh`), tarifa comercial base EMCALI (`CUv = $903,77/kWh`) y tarifa comercial efectiva con contribución del 20 % (`$1.084,52/kWh`):

| Caso operativo | Inv. | kWh/mes perdidos | Lucro cesante Flota (COP/mes) | Lucro cesante CUv EMCALI (COP/mes) | Lucro cesante Efectiva 20% (COP/mes) |
|---|---:|---:|---:|---:|---:|
| **Transportes K-Ros** (2 inv. offline) | 2 | 4.172,07 | \$2.580.910 | \$3.770.589 | \$4.524.707 |
| **Lastra** (2 inv. offline) | 2 | 3.913,64 | \$2.421.040 | \$3.537.028 | \$4.244.433 |
| **Hotel la Estrella** (3 inv. recorte 1,00 kW) | 3 | 2.845,34 | \$1.760.172 | \$2.571.529 | \$3.085.835 |
| **CR Verde Stanza** (1 inv. offline) | 1 | 2.359,07 | \$1.459.361 | \$2.132.059 | \$2.558.470 |
| **C.R Habitare Cristales** (1 inv. offline) | 1 | 1.990,85 | \$1.231.573 | \$1.799.271 | \$2.159.125 |
| **Licores la amistad Bodega** (2 inv. baja carga AC) | 2 | 1.849,99 | \$1.144.435 | \$1.671.966 | \$2.006.360 |
| **CR Siena** *(recorte histórico medido, ya liberado)* | 1 | 1.826,47 | \$1.129.886 | \$1.650.711 | \$1.980.854 |
| **Hotel Mar y Sol** (1 inv. offline) | 1 | 1.094,97 | \$677.365 | \$989.599 | \$1.187.519 |
| **APARTAESTUDIOS PISO 1** (1 inv. offline) | 1 | 514,73 | \$318.419 | \$465.196 | \$558.235 |
| **Total activo (sin CR Siena ya liberado)** | **13** | **18.740,66** | **\$11.593.275** | **\$16.937.237** | **\$20.324.684** |

## 4. Decisiones metodológicas, sesgos y limitaciones

- **Eliminación del sesgo de antigüedad YTD**: Como `Rendimiento (kWh)` y `Energía específica (kWh/kWp)` son acumulados YTD con duraciones de conexión entre `43 h` y `3.922 h`, todas las comparaciones y clústeres usan `eficiencia_horaria = energia_especifica / duracion_conexion_h` y `indice_aprovechamiento_dc = potencia_max_ca / kWp`.
- **Ausencia de telemetría climática local**: Las columnas meteorológicas de FusionSolar están 100 % vacías en los reportes disponibles; parte de la dispersión entre plantas responde a nubosidad, orientación, inclinación y sombreado no medidos.
- **Asociación vs. causalidad**: Las pruebas de Fisher y Chi-cuadrado confirman asociación estadística sólida entre `Meter-1` fuera de línea y recortes/indisponibilidad (coherente con el modo seguro de inyección cero de Huawei), pero cada intervención requiere verificación eléctrica y de comunicaciones en sitio.
