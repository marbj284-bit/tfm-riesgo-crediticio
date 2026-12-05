"""Fase 3: definición de los modelos, espacios de búsqueda, métricas y umbral."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import config as C

# NumPy 2 con la librería Accelerate de macOS emite avisos falsos de desbordamiento
# en las multiplicaciones de matrices; los datos no contienen valores infinitos.
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*encountered in matmul")

NOMBRES = {
    "regresion_logistica": "Regresión Logística",
    "arbol_decision": "Árbol de Decisión",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}


# ---------------------------------------------------------------------------
# Preprocesamiento (se ajusta dentro de cada pipeline, solo con entrenamiento)
# ---------------------------------------------------------------------------
def tipos_variables(X: pd.DataFrame, variables: list[str]):
    categoricas = [c for c in variables if X[c].dtype == object]
    numericas = [c for c in variables if c not in categoricas]
    return numericas, categoricas


def preprocesador(numericas, categoricas, escalar: bool, imputar: bool = True):
    """Imputación por la mediana (numéricas), escalado opcional y one-hot.

    Las categorías con menos de un 0,5 % de frecuencia se agrupan en una sola
    («infrecuentes») para no crear columnas casi vacías.
    """
    pasos_num = []
    if imputar:
        pasos_num.append(("imputar", SimpleImputer(strategy="median")))
    if escalar:
        pasos_num.append(("escalar", StandardScaler()))
    num = Pipeline(pasos_num) if pasos_num else "passthrough"
    cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.005, sparse_output=False)
    return ColumnTransformer(
        [("num", num, numericas), ("cat", cat, categoricas)],
        verbose_feature_names_out=False,
    )


# ---------------------------------------------------------------------------
# Modelos y espacios de búsqueda
# ---------------------------------------------------------------------------
def definir_modelos(y_train: pd.Series, numericas, categoricas):
    """Devuelve {nombre: (pipeline, espacio_de_busqueda)}.

    Desequilibrio de clases: class_weight='balanced' en los modelos de
    scikit-learn y scale_pos_weight en XGBoost.
    """
    spw = float((y_train == 0).sum() / (y_train == 1).sum())
    s = C.SEMILLA
    modelos = {
        "regresion_logistica": (
            Pipeline([
                ("pre", preprocesador(numericas, categoricas, escalar=True)),
                ("modelo", LogisticRegression(class_weight="balanced", max_iter=3000, random_state=s)),
            ]),
            {"modelo__C": loguniform(1e-4, 10)},
        ),
        "arbol_decision": (
            Pipeline([
                ("pre", preprocesador(numericas, categoricas, escalar=False)),
                ("modelo", DecisionTreeClassifier(class_weight="balanced", random_state=s)),
            ]),
            {
                "modelo__max_depth": randint(3, 16),
                "modelo__min_samples_leaf": randint(20, 2000),
                "modelo__criterion": ["gini", "entropy"],
                "modelo__max_features": [None, "sqrt", 0.5],
            },
        ),
        "random_forest": (
            Pipeline([
                ("pre", preprocesador(numericas, categoricas, escalar=False)),
                ("modelo", RandomForestClassifier(
                    class_weight="balanced_subsample", n_jobs=1, random_state=s)),
            ]),
            {
                "modelo__n_estimators": randint(150, 400),
                "modelo__max_depth": [8, 12, 16, 20, None],
                "modelo__min_samples_leaf": randint(5, 200),
                "modelo__max_features": ["sqrt", 0.2, 0.3],
                "modelo__max_samples": [0.3, 0.5, 0.7],
            },
        ),
        "xgboost": (
            Pipeline([
                # XGBoost gestiona los valores ausentes de forma nativa
                ("pre", preprocesador(numericas, categoricas, escalar=False, imputar=False)),
                ("modelo", XGBClassifier(
                    scale_pos_weight=spw, tree_method="hist", eval_metric="aucpr",
                    n_jobs=1, random_state=s)),
            ]),
            {
                "modelo__n_estimators": randint(200, 900),
                "modelo__learning_rate": loguniform(0.01, 0.2),
                "modelo__max_depth": randint(3, 9),
                "modelo__min_child_weight": randint(1, 30),
                "modelo__subsample": uniform(0.6, 0.4),
                "modelo__colsample_bytree": uniform(0.4, 0.6),
                "modelo__reg_lambda": loguniform(0.1, 20),
                "modelo__gamma": uniform(0, 5),
            },
        ),
    }
    return modelos


# ---------------------------------------------------------------------------
# Umbral y métricas
# ---------------------------------------------------------------------------
def umbral_max_f1(y_true, proba) -> float:
    """Umbral que maximiza el F1-score de la clase de impago."""
    precision, recall, umbrales = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(umbrales[np.argmax(f1[:-1])])


def estadistico_ks(y_true, proba) -> float:
    """Kolmogorov-Smirnov: máxima separación entre las distribuciones de
    puntuaciones de impagos y no impagos (= max(TPR - FPR))."""
    fpr, tpr, _ = roc_curve(y_true, proba)
    return float(np.max(tpr - fpr))


def metricas(y_true, proba, umbral: float) -> dict:
    pred = (proba >= umbral).astype(int)
    return {
        "ROC-AUC": roc_auc_score(y_true, proba),
        "PR-AUC": average_precision_score(y_true, proba),
        "KS": estadistico_ks(y_true, proba),
        "Recall": recall_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred),
        "Brier": brier_score_loss(y_true, proba),
        "Umbral": umbral,
    }
