"""Fase 4: métodos para identificar las variables relevantes.

Se comparan cuatro métodos sobre el modelo seleccionado (XGBoost):
- SHAP (TreeExplainer): contribuciones locales, y globales como media de |SHAP|.
- LIME: modelo lineal local ajustado sobre perturbaciones de cada solicitud.
- Permutation Importance: caída del PR-AUC al permutar cada variable.
- Importancia nativa de XGBoost: ganancia total de las divisiones de cada variable.

El modelo trabaja con las variables categóricas codificadas en one-hot (una
columna por categoría). Para que cada factor corresponda a una variable real
del solicitante, las contribuciones de las columnas de una misma variable se
suman («agregación por variable original»).
"""
from __future__ import annotations

import json
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance

from src import config as C

warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul")


# ---------------------------------------------------------------------------
# Modelo seleccionado y transformación de los datos
# ---------------------------------------------------------------------------
def cargar_modelo_seleccionado():
    with open(C.MODELS / "modelo_seleccionado.json", encoding="utf-8") as f:
        info = json.load(f)
    pipeline = joblib.load(C.MODELS / f"{info['modelo']}.joblib")
    return pipeline, info["umbral"], info["nombre"]


def transformar(pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Aplica el preprocesamiento del pipeline y devuelve las columnas con nombre."""
    pre = pipeline.named_steps["pre"]
    return pd.DataFrame(pre.transform(X), columns=pre.get_feature_names_out(), index=X.index)


def mapa_a_original(columnas_transformadas, variables: list[str]) -> list[str]:
    """Para cada columna transformada, la variable original de la que procede.
    Las columnas one-hot se llaman VARIABLE_categoria; se asigna el prefijo más largo."""
    ordenadas = sorted(variables, key=len, reverse=True)
    mapa = []
    for col in columnas_transformadas:
        if col in variables:
            mapa.append(col)
        else:
            mapa.append(next(v for v in ordenadas if col.startswith(v + "_")))
    return mapa


def agregar(valores: pd.DataFrame, mapa: list[str]) -> pd.DataFrame:
    """Suma las columnas que proceden de la misma variable original."""
    return valores.T.groupby(np.array(mapa), sort=False).sum().T


# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------
def valores_shap(pipeline, X: pd.DataFrame, variables: list[str]):
    """Valores SHAP (escala log-odds) agregados por variable original.
    Devuelve (DataFrame n x variables, valor base)."""
    Xt = transformar(pipeline, X)
    explainer = shap.TreeExplainer(pipeline.named_steps["modelo"])
    sv = pd.DataFrame(explainer.shap_values(Xt), columns=Xt.columns, index=X.index)
    base = float(np.ravel(explainer.expected_value)[0])
    return agregar(sv, mapa_a_original(Xt.columns, variables)), base, sv, Xt


# ---------------------------------------------------------------------------
# Importancia nativa y por permutación
# ---------------------------------------------------------------------------
def importancia_nativa(pipeline, variables: list[str]) -> pd.Series:
    """Ganancia total (total_gain) de XGBoost agregada por variable original."""
    columnas = pipeline.named_steps["pre"].get_feature_names_out()
    puntuacion = pipeline.named_steps["modelo"].get_booster().get_score(importance_type="total_gain")
    valores = pd.Series({col: puntuacion.get(f"f{i}", 0.0) for i, col in enumerate(columnas)})
    mapa = mapa_a_original(columnas, variables)
    return valores.groupby(np.array(mapa)).sum().reindex(variables, fill_value=0.0)


def importancia_permutacion(pipeline, X: pd.DataFrame, y: pd.Series, n_repeticiones: int = 5) -> pd.DataFrame:
    """Caída media del PR-AUC al permutar cada variable original (en validación)."""
    r = permutation_importance(
        pipeline, X, y, scoring="average_precision", n_repeats=n_repeticiones,
        random_state=C.SEMILLA, n_jobs=-1,
    )
    return pd.DataFrame({"media": r.importances_mean, "desviacion": r.importances_std}, index=X.columns)


# ---------------------------------------------------------------------------
# LIME
# ---------------------------------------------------------------------------
class ExplicadorLIME:
    """LIME sobre las variables originales del solicitante.

    LIME trabaja con las 70 variables originales y no con las columnas one-hot:
    si perturbara cada columna one-hot por separado generaría combinaciones
    imposibles (por ejemplo, dos ocupaciones a la vez) y sobrevaloraría las
    variables con muchas categorías. Las categóricas se codifican como enteros
    y se declaran como categóricas; la función de predicción las decodifica y
    llama al pipeline completo. Así cada peso corresponde a una variable real.

    LIME no admite valores ausentes, por lo que las variables numéricas se
    imputan con la mediana de entrenamiento. Es una diferencia respecto a SHAP,
    que trabaja con los valores ausentes tal y como los usa XGBoost, y se tiene
    en cuenta al interpretar la comparación.
    """

    def __init__(self, pipeline, X_train: pd.DataFrame, variables: list[str], n_referencia: int = 20000):
        muestra = X_train[variables].sample(min(n_referencia, len(X_train)), random_state=C.SEMILLA)
        self.pipeline = pipeline
        self.variables = variables
        self.categoricas = [v for v in variables if muestra[v].dtype == object]
        self.categorias = {v: sorted(muestra[v].unique()) for v in self.categoricas}
        numericas = [v for v in variables if v not in self.categoricas]
        self.medianas = muestra[numericas].median()
        datos = self._codificar(muestra)
        # Variables binarias (0/1) también se tratan como categóricas
        binarias = [v for v in numericas if set(np.unique(datos[v])) <= {0.0, 1.0}]
        indices_cat = [variables.index(v) for v in self.categoricas + binarias]
        nombres_cat = {variables.index(v): self.categorias[v] for v in self.categoricas}
        nombres_cat.update({variables.index(v): ["0", "1"] for v in binarias})
        self.explainer = LimeTabularExplainer(
            datos.values, feature_names=variables, class_names=["no impago", "impago"],
            categorical_features=indices_cat, categorical_names=nombres_cat,
            discretize_continuous=True, mode="classification", random_state=C.SEMILLA,
        )

    def _codificar(self, X: pd.DataFrame) -> pd.DataFrame:
        datos = X[self.variables].copy()
        for v in self.categoricas:
            datos[v] = datos[v].map({c: i for i, c in enumerate(self.categorias[v])}).fillna(0)
        return datos.fillna(self.medianas).astype(float)

    def _predecir(self, matriz: np.ndarray) -> np.ndarray:
        X = pd.DataFrame(matriz, columns=self.variables)
        for v in self.categoricas:
            cats = np.array(self.categorias[v], dtype=object)
            X[v] = cats[np.clip(np.rint(X[v].values).astype(int), 0, len(cats) - 1)]
        return self.pipeline.predict_proba(X)

    def explicar(self, X: pd.DataFrame, n_muestras: int = 5000) -> pd.DataFrame:
        """Pesos LIME por variable original (una fila por solicitud)."""
        datos = self._codificar(X)
        filas = []
        for _, fila in datos.iterrows():
            exp = self.explainer.explain_instance(
                fila.values, self._predecir, num_features=len(self.variables),
                num_samples=n_muestras, labels=(1,),
            )
            pesos = pd.Series(0.0, index=self.variables)
            for idx, peso in exp.as_map()[1]:
                pesos.iloc[idx] = peso
            filas.append(pesos)
        return pd.DataFrame(filas, index=X.index)


# ---------------------------------------------------------------------------
# Selección de la muestra de 100 solicitudes
# ---------------------------------------------------------------------------
def seleccionar_muestra(test: pd.DataFrame, proba: np.ndarray, umbral: float, n: int = 100) -> pd.DataFrame:
    """100 solicitudes de prueba clasificadas como alto riesgo, repartidas a partes
    iguales entre los 8 grupos de sexo x edad (si un grupo no tiene suficientes,
    se completa con el resto)."""
    alto = test.assign(PROBA=proba)[proba >= umbral]
    grupos = list(alto.groupby([C.SEXO, C.GRUPO_EDAD], observed=True))
    por_grupo = n // len(grupos)
    elegidas = [g.sample(min(por_grupo, len(g)), random_state=C.SEMILLA) for _, g in grupos]
    muestra = pd.concat(elegidas)
    if len(muestra) < n:
        resto = alto.drop(muestra.index).sample(n - len(muestra), random_state=C.SEMILLA)
        muestra = pd.concat([muestra, resto])
    return muestra


# ---------------------------------------------------------------------------
# Comparación entre métodos
# ---------------------------------------------------------------------------
def top_k(importancias: pd.Series, k: int = 10) -> list[str]:
    return importancias.abs().sort_values(ascending=False).index[:k].tolist()


def comparar_global(importancias: pd.DataFrame, k: int = 10):
    """Solapamiento del top-k (n.º de variables comunes) y correlación de
    Spearman entre los rankings completos de cada par de métodos."""
    metodos = importancias.columns
    solape = pd.DataFrame(index=metodos, columns=metodos, dtype=float)
    spearman = pd.DataFrame(index=metodos, columns=metodos, dtype=float)
    for a in metodos:
        for b in metodos:
            solape.loc[a, b] = len(set(top_k(importancias[a], k)) & set(top_k(importancias[b], k)))
            spearman.loc[a, b] = spearmanr(importancias[a].abs(), importancias[b].abs())[0]
    return solape.astype(int), spearman


def factores_principales(contribuciones: pd.Series, k: int = 3) -> list[str]:
    """Los k factores que más AUMENTAN el riesgo (contribución positiva)."""
    positivas = contribuciones[contribuciones > 0]
    return positivas.sort_values(ascending=False).index[:k].tolist()


def comparar_local(shap_agr: pd.DataFrame, lime_agr: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """Para cada solicitud: cuántos de los k factores principales coinciden entre
    SHAP y LIME, si coincide el primero y si las direcciones son las mismas."""
    filas = []
    for i in shap_agr.index:
        s, l = shap_agr.loc[i], lime_agr.loc[i]
        top_s, top_l = top_k(s, k), top_k(l, k)
        comunes = set(top_s) & set(top_l)
        filas.append({
            "coincidencias_top3": len(comunes),
            "mismo_primer_factor": top_s[0] == top_l[0],
            "misma_direccion_comunes": all(np.sign(s[v]) == np.sign(l[v]) for v in comunes) if comunes else np.nan,
            "top3_shap": ", ".join(top_s),
            "top3_lime": ", ".join(top_l),
        })
    return pd.DataFrame(filas, index=shap_agr.index)
