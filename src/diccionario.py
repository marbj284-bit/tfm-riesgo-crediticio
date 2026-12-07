"""Diccionario de variables en lenguaje natural.

Para cada variable del modelo: descripción comprensible para una persona sin
conocimientos técnicos, unidad y grupo temático. Lo utilizan los gráficos de
interpretabilidad (fase 4) y la generación de explicaciones (fase 5).

Notas:
- Las descripciones originales de Kaggle están en inglés y algunas son
  erróneas (FLAG_WORK_PHONE se describe como «home phone»); aquí se corrigen.
- Home Credit no indica la moneda de los importes; se expresan como
  «unidades monetarias».
- EXT_SOURCE_1/2/3 son puntuaciones externas anónimas: no se conoce su
  composición, solo que un valor más alto indica mayor solvencia.
"""
from __future__ import annotations

import pandas as pd

from src import config as C

# variable: (descripción, unidad, grupo)
DICCIONARIO: dict[str, tuple[str, str, str]] = {
    # --- Solicitud y préstamo
    "NAME_CONTRACT_TYPE": ("tipo de préstamo solicitado (préstamo en efectivo o crédito renovable)", "categoría", "préstamo"),
    "AMT_CREDIT": ("importe del préstamo solicitado", "unidades monetarias", "préstamo"),
    "AMT_ANNUITY": ("importe anual de las cuotas del préstamo", "unidades monetarias/año", "préstamo"),
    "RATIO_CREDITO_INGRESOS": ("importe del préstamo en relación con los ingresos anuales", "veces los ingresos anuales", "préstamo"),
    "RATIO_CUOTA_INGRESOS": ("parte de los ingresos anuales que se destinaría a pagar las cuotas", "proporción de los ingresos", "préstamo"),
    "RATIO_CUOTA_CREDITO": ("cuota anual en relación con el importe del préstamo (un valor alto indica un plazo de devolución más corto)", "proporción del préstamo", "préstamo"),
    "RATIO_BIEN_CREDITO": ("precio del bien que se quiere financiar en relación con el importe del préstamo", "proporción del préstamo", "préstamo"),
    "WEEKDAY_APPR_PROCESS_START": ("día de la semana en que se presentó la solicitud", "día", "solicitud"),
    "HOUR_APPR_PROCESS_START": ("hora del día en que se presentó la solicitud", "hora", "solicitud"),
    "NAME_TYPE_SUITE": ("persona que acompañaba al solicitante al presentar la solicitud", "categoría", "solicitud"),
    # --- Situación económica y laboral
    "AMT_INCOME_TOTAL": ("ingresos anuales del solicitante", "unidades monetarias/año", "económica"),
    "NAME_INCOME_TYPE": ("tipo de ingresos del solicitante (asalariado, pensionista, autónomo...)", "categoría", "laboral"),
    "OCCUPATION_TYPE": ("ocupación del solicitante", "categoría", "laboral"),
    "ORGANIZATION_TYPE": ("tipo de empresa u organización en la que trabaja", "categoría", "laboral"),
    "ANIOS_EMPLEO": ("antigüedad en el empleo actual", "años", "laboral"),
    "FLAG_EMP_PHONE": ("si ha facilitado el teléfono de su empresa", "sí/no", "laboral"),
    "FLAG_WORK_PHONE": ("si ha facilitado un teléfono del trabajo", "sí/no", "laboral"),
    # --- Puntuaciones externas
    "EXT_SOURCE_1": ("puntuación de solvencia de una fuente externa n.º 1 (un valor más alto indica mayor solvencia)", "puntuación de 0 a 1", "externa"),
    "EXT_SOURCE_2": ("puntuación de solvencia de una fuente externa n.º 2 (un valor más alto indica mayor solvencia)", "puntuación de 0 a 1", "externa"),
    "EXT_SOURCE_3": ("puntuación de solvencia de una fuente externa n.º 3 (un valor más alto indica mayor solvencia)", "puntuación de 0 a 1", "externa"),
    # --- Consultas al registro de crédito
    "AMT_REQ_CREDIT_BUREAU_HOUR": ("consultas a registros de crédito sobre el solicitante en la hora anterior a la solicitud", "n.º de consultas", "historial"),
    "AMT_REQ_CREDIT_BUREAU_DAY": ("consultas a registros de crédito sobre el solicitante en el día anterior a la solicitud", "n.º de consultas", "historial"),
    "AMT_REQ_CREDIT_BUREAU_WEEK": ("consultas a registros de crédito sobre el solicitante en la semana anterior a la solicitud", "n.º de consultas", "historial"),
    "AMT_REQ_CREDIT_BUREAU_MON": ("consultas a registros de crédito sobre el solicitante en el mes anterior a la solicitud", "n.º de consultas", "historial"),
    "AMT_REQ_CREDIT_BUREAU_QRT": ("consultas a registros de crédito sobre el solicitante en los tres meses anteriores", "n.º de consultas", "historial"),
    "AMT_REQ_CREDIT_BUREAU_YEAR": ("consultas a registros de crédito sobre el solicitante en el último año", "n.º de consultas", "historial"),
    "OBS_30_CNT_SOCIAL_CIRCLE": ("personas de su entorno con historial crediticio observado y algún retraso de 30 días", "n.º de personas", "entorno"),
    "DEF_30_CNT_SOCIAL_CIRCLE": ("personas de su entorno que impagaron con más de 30 días de retraso", "n.º de personas", "entorno"),
    "DEF_60_CNT_SOCIAL_CIRCLE": ("personas de su entorno que impagaron con más de 60 días de retraso", "n.º de personas", "entorno"),
    # --- Situación personal y familiar
    "EDAD": ("edad del solicitante", "años", "sensible"),
    "SEXO": ("sexo del solicitante", "categoría", "sensible"),
    "CNT_CHILDREN": ("número de hijos", "n.º de hijos", "personal"),
    "CNT_FAM_MEMBERS": ("número de miembros de la unidad familiar", "n.º de personas", "personal"),
    "NAME_FAMILY_STATUS": ("estado civil", "categoría", "personal"),
    "NAME_EDUCATION_TYPE": ("nivel de estudios", "categoría", "personal"),
    "FLAG_OWN_CAR": ("si tiene coche en propiedad", "sí/no", "patrimonio"),
    "FLAG_OWN_REALTY": ("si tiene una vivienda en propiedad", "sí/no", "patrimonio"),
    "FLAG_PHONE": ("si ha facilitado un teléfono fijo", "sí/no", "contacto"),
    "FLAG_EMAIL": ("si ha facilitado un correo electrónico", "sí/no", "contacto"),
    "ANIOS_CAMBIO_TELEFONO": ("tiempo desde el último cambio de teléfono", "años", "contacto"),
    "ANIOS_REGISTRO": ("tiempo desde el último cambio de sus datos de registro", "años", "contacto"),
    "ANIOS_DOCUMENTO_ID": ("tiempo desde la última renovación de su documento de identidad", "años", "contacto"),
    # --- Lugar de residencia
    "REGION_POPULATION_RELATIVE": ("densidad de población de la región en la que vive", "índice normalizado", "residencia"),
    "REGION_RATING_CLIENT": ("valoración de la entidad sobre la región en la que vive (1 = mejor, 3 = peor)", "1 a 3", "residencia"),
    "REG_REGION_NOT_LIVE_REGION": ("si su dirección oficial y la de contacto están en regiones distintas", "sí/no", "residencia"),
    "REG_REGION_NOT_WORK_REGION": ("si su dirección oficial y la del trabajo están en regiones distintas", "sí/no", "residencia"),
    "LIVE_REGION_NOT_WORK_REGION": ("si vive y trabaja en regiones distintas", "sí/no", "residencia"),
    "REG_CITY_NOT_LIVE_CITY": ("si su dirección oficial y la de contacto están en ciudades distintas", "sí/no", "residencia"),
    "REG_CITY_NOT_WORK_CITY": ("si su dirección oficial y la del trabajo están en ciudades distintas", "sí/no", "residencia"),
    "LIVE_CITY_NOT_WORK_CITY": ("si vive y trabaja en ciudades distintas", "sí/no", "residencia"),
    "NAME_HOUSING_TYPE": ("situación de vivienda (propia, alquiler, con los padres...)", "categoría", "vivienda"),
    # --- Características del edificio (información normalizada)
    "APARTMENTS_AVG": ("tamaño de las viviendas del edificio en el que reside", "índice normalizado", "vivienda"),
    "BASEMENTAREA_AVG": ("superficie de sótano del edificio en el que reside", "índice normalizado", "vivienda"),
    "YEARS_BEGINEXPLUATATION_AVG": ("antigüedad de uso del edificio en el que reside", "índice normalizado", "vivienda"),
    "ELEVATORS_AVG": ("número de ascensores del edificio en el que reside", "índice normalizado", "vivienda"),
    "ENTRANCES_AVG": ("número de portales del edificio en el que reside", "índice normalizado", "vivienda"),
    "FLOORSMAX_AVG": ("número de plantas del edificio en el que reside", "índice normalizado", "vivienda"),
    "LANDAREA_AVG": ("superficie de terreno del edificio en el que reside", "índice normalizado", "vivienda"),
    "NONLIVINGAREA_AVG": ("superficie no residencial del edificio en el que reside", "índice normalizado", "vivienda"),
    "TOTALAREA_MODE": ("superficie total del edificio en el que reside", "índice normalizado", "vivienda"),
    "FONDKAPREMONT_MODE": ("tipo de fondo de reparaciones del edificio", "categoría", "vivienda"),
    "HOUSETYPE_MODE": ("tipo de edificio en el que reside", "categoría", "vivienda"),
    "WALLSMATERIAL_MODE": ("material de construcción del edificio", "categoría", "vivienda"),
    "EMERGENCYSTATE_MODE": ("si el edificio está en estado de emergencia", "categoría", "vivienda"),
    # --- Documentación aportada
    "FLAG_DOCUMENT_3": ("si aportó el documento n.º 3 de la solicitud", "sí/no", "documentación"),
    "FLAG_DOCUMENT_5": ("si aportó el documento n.º 5 de la solicitud", "sí/no", "documentación"),
    "FLAG_DOCUMENT_6": ("si aportó el documento n.º 6 de la solicitud", "sí/no", "documentación"),
    "FLAG_DOCUMENT_8": ("si aportó el documento n.º 8 de la solicitud", "sí/no", "documentación"),
    "FLAG_DOCUMENT_16": ("si aportó el documento n.º 16 de la solicitud", "sí/no", "documentación"),
    "FLAG_DOCUMENT_18": ("si aportó el documento n.º 18 de la solicitud", "sí/no", "documentación"),
}

# Traducción de los valores de las principales variables categóricas
VALORES: dict[str, dict[str, str]] = {
    "NAME_CONTRACT_TYPE": {"Cash loans": "préstamo en efectivo", "Revolving loans": "crédito renovable"},
    "NAME_INCOME_TYPE": {
        "Working": "asalariado", "Commercial associate": "trabajador del sector comercial",
        "Pensioner": "pensionista", "State servant": "funcionario", "Student": "estudiante",
        "Unemployed": "desempleado", "Businessman": "empresario", "Maternity leave": "baja por maternidad",
    },
    "NAME_EDUCATION_TYPE": {
        "Secondary / secondary special": "educación secundaria", "Higher education": "estudios superiores",
        "Incomplete higher": "estudios superiores sin terminar", "Lower secondary": "secundaria incompleta",
        "Academic degree": "doctorado o título académico",
    },
    "NAME_FAMILY_STATUS": {
        "Married": "casado/a", "Single / not married": "soltero/a", "Civil marriage": "pareja de hecho",
        "Separated": "separado/a", "Widow": "viudo/a", "Unknown": "desconocido",
    },
    "NAME_HOUSING_TYPE": {
        "House / apartment": "vivienda propia", "With parents": "con sus padres",
        "Municipal apartment": "vivienda pública", "Rented apartment": "vivienda de alquiler",
        "Office apartment": "vivienda de empresa", "Co-op apartment": "vivienda en cooperativa",
    },
    "OCCUPATION_TYPE": {
        "Laborers": "operario", "Sales staff": "personal de ventas", "Core staff": "personal administrativo",
        "Managers": "directivo", "Drivers": "conductor", "High skill tech staff": "técnico cualificado",
        "Accountants": "contable", "Medicine staff": "personal sanitario", "Security staff": "personal de seguridad",
        "Cooking staff": "personal de cocina", "Cleaning staff": "personal de limpieza",
        "Private service staff": "servicio doméstico", "Low-skill Laborers": "operario no cualificado",
        "Waiters/barmen staff": "camarero", "Secretaries": "secretario/a", "Realty agents": "agente inmobiliario",
        "HR staff": "recursos humanos", "IT staff": "informático", "Desconocido": "no indicada",
    },
    "SEXO": {"F": "mujer", "M": "hombre"},
    "WEEKDAY_APPR_PROCESS_START": {
        "MONDAY": "lunes", "TUESDAY": "martes", "WEDNESDAY": "miércoles", "THURSDAY": "jueves",
        "FRIDAY": "viernes", "SATURDAY": "sábado", "SUNDAY": "domingo",
    },
}


def descripcion(variable: str) -> str:
    return DICCIONARIO.get(variable, (variable, "", ""))[0]


def tabla_diccionario(variables: list[str] | None = None) -> pd.DataFrame:
    variables = variables or list(DICCIONARIO)
    filas = [{"variable": v, "descripcion": DICCIONARIO[v][0], "unidad": DICCIONARIO[v][1], "grupo": DICCIONARIO[v][2]}
             for v in variables]
    return pd.DataFrame(filas)


def guardar_diccionario(variables: list[str]):
    faltan = [v for v in variables if v not in DICCIONARIO]
    assert not faltan, f"Variables sin descripción: {faltan}"
    tabla = tabla_diccionario(variables)
    tabla.to_csv(C.REPORTS / "diccionario_variables.csv", index=False, encoding="utf-8")
    return tabla
