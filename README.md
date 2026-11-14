# Modelo Predictivo de Caídas de Rendimiento en Plantas Fotovoltaicas — Voltio Energía

Proyecto de Ciencia de Datos e Inteligencia Artificial para la detección temprana de anomalías operativas, estimación de energía específica esperada y optimización logística de Operación y Mantenimiento (O&M) en la flota de plantas solares fotovoltaicas de **Voltio Energía** (Santiago de Cali).

**Autores:**
- Andrés Felipe Grajales Campo (Ingeniería de Sistemas — Universidad Libre Seccional Cali)
- Jhon Eferson Obando Muñoz (Ingeniería Industrial — Universidad Libre Seccional Cali)

## Comandos rápidos

```bash
python3 -m venv .venv && source .venv/bin/activate
make install     # Instala el paquete en modo editable y herramientas dev
make pipeline    # Ejecuta ingesta (Bronze) -> ingeniería (Silver) -> agregación (Gold) -> modelo
make test        # Ejecuta la suite de pruebas automáticas con pytest
make lint        # Verifica el estilo del código con ruff


cat << 'EOF' > README.md
# Modelo Predictivo de Caídas de Rendimiento en Plantas Fotovoltaicas — Voltio Energía

Proyecto de Ciencia de Datos e Inteligencia Artificial para la detección temprana de anomalías operativas, estimación de energía específica esperada y optimización logística de Operación y Mantenimiento (O&M) en la flota de plantas solares fotovoltaicas de **Voltio Energía** (Santiago de Cali).

**Autores:**
- Andrés Felipe Grajales Campo (Ingeniería de Sistemas — Universidad Libre Seccional Cali)
- Jhon Eferson Obando Muñoz (Ingeniería Industrial — Universidad Libre Seccional Cali)

## Comandos rápidos

```bash
python3 -m venv .venv && source .venv/bin/activate
make install     # Instala el paquete en modo editable y herramientas dev
make pipeline    # Ejecuta ingesta (Bronze) -> ingeniería (Silver) -> agregación (Gold) -> modelo
make test        # Ejecuta la suite de pruebas automáticas con pytest
make lint        # Verifica el estilo del código con ruff


Estructura del proyecto (Arquitectura Medallion)
flows/: Código modular del pipeline (00_ingestion.py, 01_data_engineering.py, 03_aggregation.py, 05_ml_models.py) y utilidades compartidas (flows/common/).

notebooks/: Cuadernos de exploración (02_exploracion.ipynb) y experimentación de modelos (04_modelado.ipynb).

tests/: Pruebas unitarias e integrales por cada etapa del pipeline.

reports/: Conclusiones del EDA (conclusiones_eda.md), formulación del problema ML (problema_ml.md) y ficha técnica del modelo (model_card.md).

data/: Datos generados por capas (bronze/, silver/, gold/), ignorados por Git.

models/: Pipeline entrenado (.joblib) y sus metadatos de auditoría (.metadata.json), ignorados por Git.

Fuentes de datos
Huawei FusionSolar: Registros diarios de rendimiento de inversores fotovoltaicos (+18,000 registros, +50 plantas).

IDEAM / NASA POWER: Variables meteorológicas diarias e irradiancia solar global.

Módulo de Alarmas FusionSolar y Bitácoras O&M: Historial de fallas e intervenciones técnicas de Voltio Energía.

Operadores de Red (EMCALI / CELSIA): Tarifas eléctricas base y penalizaciones por demanda máxima.

ERP / Órdenes de Trabajo (OT): Costos logísticos de desplazamiento, horas hombre e insumos.
