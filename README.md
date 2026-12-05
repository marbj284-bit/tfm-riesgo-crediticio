# tfm-riesgo-crediticio

Predicción del riesgo crediticio mediante aprendizaje automático e inteligencia artificial explicable: generación de explicaciones comprensibles y análisis de sesgo.

Trabajo Fin de Máster — Máster Universitario en Inteligencia Artificial (UNIR).

## Datos

Se utiliza el conjunto [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) (tabla `application_train.csv`). Los datos no se incluyen en el repositorio: descarga `application_train.csv` y `HomeCredit_columns_description.csv` de Kaggle y colócalos en `data/raw/`.

## Estructura

```
data/raw/          datos originales (no versionados)
data/processed/    particiones train/val/test y variables.json (generados)
models/            modelos entrenados (no versionados)
notebooks/         un notebook por fase de la metodología
reports/figuras/   figuras para la memoria
src/config.py      rutas, semilla y parámetros
src/preparacion.py fase 2: limpieza, partición y selección de variables
```

## Notebooks

| Notebook | Fase | Contenido |
|---|---|---|
| `00_exploracion_datos.ipynb` | 2 | Exploración inicial del conjunto de datos |
| `01_preprocesamiento.ipynb` | 2 | Limpieza, partición 70/15/15 y selección de variables |

## Reproducir

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Ejecutar los notebooks en orden. La semilla aleatoria es 42 (`src/config.py`).
