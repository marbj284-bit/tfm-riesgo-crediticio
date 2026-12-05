"""Fase 2: limpieza, transformación, partición y selección de variables.

Orden de las operaciones (para evitar fuga de información):
1. Transformaciones deterministas que no aprenden de los datos (limpieza,
   conversión de días a años, ratios). Se pueden aplicar antes de la partición.
2. Partición estratificada en entrenamiento, validación y prueba.
3. Selección de variables con umbrales calculados SOLO sobre entrenamiento.

La imputación de ausentes, la codificación one-hot y el escalado se hacen dentro
del pipeline de cada modelo (fase 3), también ajustados solo con entrenamiento.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config as C


# ---------------------------------------------------------------------------
# 1. Carga
# ---------------------------------------------------------------------------
def cargar_datos(ruta=C.FICHERO_TRAIN) -> pd.DataFrame:
    return pd.read_csv(ruta)


def cargar_descripciones(ruta=C.FICHERO_DESCRIPCIONES) -> pd.DataFrame:
    """Descripciones originales (en inglés) de las variables de application_train."""
    d = pd.read_csv(ruta, encoding="latin1")
    d = d[d["Table"].str.startswith("application")]
    return d[["Row", "Description", "Special"]].rename(
        columns={"Row": "variable", "Description": "descripcion_original", "Special": "nota"}
    )


# ---------------------------------------------------------------------------
# 2. Limpieza y transformaciones deterministas
# ---------------------------------------------------------------------------
DIAS_A_ANIOS = {
    "DAYS_BIRTH": C.EDAD,
    "DAYS_EMPLOYED": "ANIOS_EMPLEO",
    "DAYS_REGISTRATION": "ANIOS_REGISTRO",
    "DAYS_ID_PUBLISH": "ANIOS_DOCUMENTO_ID",
    "DAYS_LAST_PHONE_CHANGE": "ANIOS_CAMBIO_TELEFONO",
}


def limpiar(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Limpieza y transformaciones que no dependen de la partición.

    Devuelve el DataFrame transformado y un diccionario con lo realizado,
    para documentarlo en la memoria.
    """
    df = df.copy()
    resumen = {"registros_iniciales": len(df), "variables_iniciales": df.shape[1]}

    # Registros con sexo desconocido (XNA): solo 4, se eliminan
    n_xna = int((df["CODE_GENDER"] == "XNA").sum())
    df = df[df["CODE_GENDER"] != "XNA"]
    resumen["registros_sexo_xna_eliminados"] = n_xna

    # Valor anómalo de DAYS_EMPLOYED -> ausente + variable indicadora
    anom = df["DAYS_EMPLOYED"] == C.DAYS_EMPLOYED_ANOMALO
    resumen["registros_days_employed_anomalo"] = int(anom.sum())
    df["SIN_EMPLEO_REGISTRADO"] = anom.astype(int)
    df.loc[anom, "DAYS_EMPLOYED"] = np.nan

    # Días (negativos, contados hacia atrás) -> años positivos, más interpretables
    for col, nuevo in DIAS_A_ANIOS.items():
        df[nuevo] = -df[col] / 365.25
        df = df.drop(columns=col)

    # Atributo sensible: sexo
    df[C.SEXO] = df["CODE_GENDER"]
    df = df.drop(columns="CODE_GENDER")

    # Variables binarias Y/N -> 1/0
    for col in ["FLAG_OWN_CAR", "FLAG_OWN_REALTY"]:
        df[col] = (df[col] == "Y").astype(int)

    # Ratios financieros interpretables (útiles para explicar la decisión)
    df["RATIO_CREDITO_INGRESOS"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
    df["RATIO_CUOTA_INGRESOS"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
    df["RATIO_CUOTA_CREDITO"] = df["AMT_ANNUITY"] / df["AMT_CREDIT"]
    df["RATIO_BIEN_CREDITO"] = df["AMT_GOODS_PRICE"] / df["AMT_CREDIT"]

    # Categóricas: el valor ausente pasa a ser una categoría explícita
    categoricas = df.select_dtypes(include="object").columns.drop(C.SEXO)
    df[categoricas] = df[categoricas].fillna("Desconocido")

    # Grupo de edad (solo para el análisis de equidad, no entra en el modelo)
    df[C.GRUPO_EDAD] = pd.cut(df[C.EDAD], bins=C.CORTES_EDAD, labels=C.ETIQUETAS_EDAD, right=False)

    resumen["registros_finales"] = len(df)
    resumen["variables_tras_limpieza"] = df.shape[1]
    return df.reset_index(drop=True), resumen


# ---------------------------------------------------------------------------
# 3. Partición estratificada
# ---------------------------------------------------------------------------
def particionar(df: pd.DataFrame, semilla: int = C.SEMILLA):
    """70 / 15 / 15, estratificado por la variable objetivo."""
    train, resto = train_test_split(
        df, test_size=C.PROP_VAL + C.PROP_TEST, stratify=df[C.TARGET], random_state=semilla
    )
    val, test = train_test_split(
        resto,
        test_size=C.PROP_TEST / (C.PROP_VAL + C.PROP_TEST),
        stratify=resto[C.TARGET],
        random_state=semilla,
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. Selección de variables (ajustada solo con entrenamiento)
# ---------------------------------------------------------------------------
NO_PREDICTORAS = [C.ID, C.TARGET, C.GRUPO_EDAD]


def seleccionar_variables(train: pd.DataFrame) -> tuple[list[str], dict]:
    """Devuelve la lista de variables predictoras que se conservan y el motivo
    por el que se descarta cada una de las eliminadas."""
    candidatas = [c for c in train.columns if c not in NO_PREDICTORAS]
    protegidas = set(C.VARIABLES_PROTEGIDAS)
    eliminadas: dict[str, str] = {}

    # a) Exceso de valores ausentes
    ausentes = train[candidatas].isna().mean()
    for col, p in ausentes.items():
        if p > C.UMBRAL_AUSENTES and col not in protegidas:
            eliminadas[col] = f"ausentes ({p:.1%})"

    # b) Variables casi constantes
    for col in candidatas:
        if col in eliminadas or col in protegidas:
            continue
        frec = train[col].value_counts(normalize=True, dropna=False).iloc[0]
        if frec > C.UMBRAL_CUASI_CONSTANTE:
            eliminadas[col] = f"casi constante ({frec:.2%} un mismo valor)"

    # c) Alta correlación entre numéricas: se recorren de menos a más ausentes,
    #    de modo que de cada par se conserva la variable más completa.
    numericas = [
        c for c in candidatas
        if c not in eliminadas and pd.api.types.is_numeric_dtype(train[c])
    ]
    numericas = sorted(numericas, key=lambda c: (c not in protegidas, ausentes[c]))
    corr = train[numericas].corr().abs()
    conservadas: list[str] = []
    for col in numericas:
        par = next((k for k in conservadas if corr.loc[col, k] > C.UMBRAL_CORRELACION), None)
        if par is not None and col not in protegidas:
            eliminadas[col] = f"correlación {corr.loc[col, par]:.2f} con {par}"
        else:
            conservadas.append(col)

    seleccionadas = [c for c in candidatas if c not in eliminadas]
    return seleccionadas, eliminadas


# ---------------------------------------------------------------------------
# 5. Guardado
# ---------------------------------------------------------------------------
def guardar(train, val, test, seleccionadas, eliminadas, resumen):
    C.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    C.REPORTS.mkdir(parents=True, exist_ok=True)
    columnas = [C.ID, C.TARGET, C.GRUPO_EDAD] + seleccionadas
    for nombre, parte in [("train", train), ("val", val), ("test", test)]:
        parte[columnas].to_csv(C.DATA_PROCESSED / f"{nombre}.csv", index=False)

    info = {
        **resumen,
        "particion": {n: {"registros": len(p), "tasa_impago": round(float(p[C.TARGET].mean()), 4)}
                      for n, p in [("train", train), ("val", val), ("test", test)]},
        "variables_seleccionadas": seleccionadas,
        "variables_eliminadas": eliminadas,
    }
    with open(C.DATA_PROCESSED / "variables.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    return info


def cargar_procesados():
    """Carga las particiones ya preparadas y la lista de variables predictoras."""
    with open(C.DATA_PROCESSED / "variables.json", encoding="utf-8") as f:
        info = json.load(f)
    partes = [pd.read_csv(C.DATA_PROCESSED / f"{n}.csv") for n in ("train", "val", "test")]
    return (*partes, info["variables_seleccionadas"])
