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
src/modelos.py     fase 3: pipelines, espacios de búsqueda, métricas y umbral
src/entrenar_modelos.py  fase 3: ajuste de hiperparámetros (≈ 1 h 25 min)
src/diccionario.py       descripción en español de las variables (para las explicaciones)
src/interpretabilidad.py fase 4: SHAP, LIME, permutación, importancia nativa y comparación
src/explicaciones.py     fase 5: entrada común, plantilla, prompts y llamadas a los modelos de lenguaje
src/generar_explicaciones.py  fase 5: genera las explicaciones (A1-A5) y las guarda en reports/explicaciones/
```

## Notebooks

| Notebook | Fase | Contenido |
|---|---|---|
| `00_exploracion_datos.ipynb` | 2 | Exploración inicial del conjunto de datos |
| `01_preprocesamiento.ipynb` | 2 | Limpieza, partición 70/15/15 y selección de variables |
| `02_modelos.ipynb` | 3 | Comparación de modelos, umbral y evaluación en prueba (requiere ejecutar antes `python -m src.entrenar_modelos`) |
| `03_interpretabilidad.ipynb` | 4 | Variables relevantes con SHAP, LIME, permutación e importancia nativa; selección de las 100 solicitudes (≈ 2 min) |
| `04_explicaciones.ipynb` | 5 | Comparación de las cinco alternativas de explicación: coste, tiempo, longitud y estilo (requiere ejecutar antes `python -m src.generar_explicaciones`) |

## Reproducir

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Ejecutar los notebooks en orden.

### Claves de los modelos de lenguaje (fases 5 y 6)

Se usan planes gratuitos, sin tarjeta. Crea un archivo `.env` en la raíz (no se sube al repositorio) con:

```
GROQ_API_KEY=...      # gpt-oss-120b (OpenAI) vía Groq: https://console.groq.com/keys
GEMINI_API_KEY=...    # Gemini 3.5 Flash-Lite: https://aistudio.google.com/apikey
MISTRAL_API_KEY=...   # evaluador de la fase 6: https://console.mistral.ai/api-keys
```

El plan gratuito de Gemini permite 500 peticiones al día. Si se alcanza el límite, `generar_explicaciones` se detiene y, al volver a lanzarlo, continúa donde se quedó. La semilla aleatoria es 42 (`src/config.py`).
