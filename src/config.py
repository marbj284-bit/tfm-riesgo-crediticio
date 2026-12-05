"""Configuración común del proyecto: rutas, semilla y parámetros de la preparación."""
from pathlib import Path

# Rutas
RAIZ = Path(__file__).resolve().parents[1]
DATA_RAW = RAIZ / "data" / "raw"
DATA_PROCESSED = RAIZ / "data" / "processed"
MODELS = RAIZ / "models"
REPORTS = RAIZ / "reports"
FIGURAS = REPORTS / "figuras"

FICHERO_TRAIN = DATA_RAW / "application_train.csv"
FICHERO_DESCRIPCIONES = DATA_RAW / "HomeCredit_columns_description.csv"

# Reproducibilidad
SEMILLA = 42

# Variable objetivo e identificador
TARGET = "TARGET"
ID = "SK_ID_CURR"

# Partición estratificada (entrenamiento / validación / prueba)
PROP_TRAIN = 0.70
PROP_VAL = 0.15
PROP_TEST = 0.15

# Selección de variables (umbrales calculados solo sobre entrenamiento)
UMBRAL_AUSENTES = 0.60        # se eliminan variables con más de un 60 % de ausentes
UMBRAL_CORRELACION = 0.90     # se elimina una de cada par con |r| > 0,9
UMBRAL_CUASI_CONSTANTE = 0.995  # se eliminan variables cuyo valor más frecuente supera el 99,5 %

# Valor anómalo de DAYS_EMPLOYED en Home Credit (pensionistas / sin empleo)
DAYS_EMPLOYED_ANOMALO = 365243

# Atributos sensibles para el análisis de equidad
SEXO = "SEXO"          # 'F' / 'M' (a partir de CODE_GENDER)
EDAD = "EDAD"          # años (a partir de DAYS_BIRTH)
GRUPO_EDAD = "GRUPO_EDAD"
CORTES_EDAD = [0, 30, 45, 60, 200]
ETIQUETAS_EDAD = ["<30", "30-45", "45-60", ">=60"]

# Variables que nunca se eliminan en la selección automática
VARIABLES_PROTEGIDAS = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", SEXO, EDAD]
