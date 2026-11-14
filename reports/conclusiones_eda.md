# Conclusiones del Análisis Exploratorio de Datos (EDA) — Voltio Energía

## 1. Hallazgos principales (con tamaño de muestra n)
- **Desviación de Energía Específica (kWh/kWp):** Se analizó la relación entre la irradiancia solar global (kWh/m²) y la generación real en la flota de plantas fotovoltaicas.
- **Impacto financiero de las caídas de rendimiento:** Cuantificación en COP cruzando la pérdida energética diaria con la tarifa base de red (EMCALI / CELSIA).

## 2. Decisiones de limpieza y sesgos introducidos
- **Imputación de Temperatura Ambiente (`AmbientTemp_C`):** En la capa Silver se imputa por el promedio de cada planta para efectos visuales del EDA, conservando `AmbientTempOriginal` con sus nulos para que el modelo de Machine Learning aprenda los promedios exclusivamente con el conjunto de entrenamiento.

## 3. Variables de confusión detectadas
- **Clima vs. Falla Técnica:** Una baja generación en kWh no implica necesariamente una falla en el inversor o suciedad en los módulos; al estratificar por irradiancia global y precipitación se aísla el efecto meteorológico.

## 4. Limitaciones (Asociación vs. Causalidad)
- La prueba Chi-cuadrado confirma asociación estadística entre la presencia de alarmas en FusionSolar y las caídas en el Performance Ratio, pero no demuestra causalidad física sin inspección en sitio.
