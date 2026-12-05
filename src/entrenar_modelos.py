"""Fase 3: ajuste de hiperparámetros de los cuatro modelos.

Búsqueda aleatoria (RandomizedSearchCV) con 50 combinaciones y validación
cruzada estratificada de 5 particiones sobre el conjunto de entrenamiento,
optimizando PR-AUC (average precision). El mejor pipeline de cada modelo se
reentrena con todo el conjunto de entrenamiento y se guarda en models/.

Uso (desde la raíz del repositorio):
    python -m src.entrenar_modelos                 # los cuatro modelos
    python -m src.entrenar_modelos xgboost         # solo uno
Tarda en torno a una hora en total; el progreso se escribe en reports/logs/.
"""
from __future__ import annotations

import json
import sys
import time

import joblib
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from src import config as C
from src import modelos as M
from src.preparacion import cargar_procesados

N_ITER = 50
N_FOLDS = 5


def main(seleccion: list[str] | None = None):
    train, _, _, variables = cargar_procesados()
    X, y = train[variables], train[C.TARGET]
    numericas, categoricas = M.tipos_variables(X, variables)
    modelos = M.definir_modelos(y, numericas, categoricas)
    if seleccion:
        modelos = {k: v for k, v in modelos.items() if k in seleccion}

    C.MODELS.mkdir(exist_ok=True)
    (C.REPORTS / "busqueda").mkdir(parents=True, exist_ok=True)
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=C.SEMILLA)

    for nombre, (pipeline, espacio) in modelos.items():
        print(f"\n=== {M.NOMBRES[nombre]} ===", flush=True)
        inicio = time.time()
        busqueda = RandomizedSearchCV(
            pipeline, espacio, n_iter=N_ITER, scoring="average_precision", cv=cv,
            n_jobs=-1, refit=True, random_state=C.SEMILLA, verbose=1,
        )
        busqueda.fit(X, y)
        minutos = (time.time() - inicio) / 60

        joblib.dump(busqueda.best_estimator_, C.MODELS / f"{nombre}.joblib")
        pd.DataFrame(busqueda.cv_results_).sort_values("rank_test_score").to_csv(
            C.REPORTS / "busqueda" / f"{nombre}_cv.csv", index=False)
        resumen = {
            "modelo": M.NOMBRES[nombre],
            "mejores_hiperparametros": {k.replace("modelo__", ""): v for k, v in busqueda.best_params_.items()},
            "pr_auc_cv_media": busqueda.best_score_,
            "pr_auc_cv_desviacion": float(busqueda.cv_results_["std_test_score"][busqueda.best_index_]),
            "minutos": round(minutos, 1),
        }
        with open(C.REPORTS / "busqueda" / f"{nombre}.json", "w", encoding="utf-8") as f:
            json.dump(resumen, f, ensure_ascii=False, indent=2, default=str)
        print(f"PR-AUC (CV) = {busqueda.best_score_:.4f} | {minutos:.1f} min", flush=True)
        print(f"Mejores hiperparámetros: {resumen['mejores_hiperparametros']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
