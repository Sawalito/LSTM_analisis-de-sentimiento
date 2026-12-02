"""SVM-RBF y regresión logística sobre los 289 descriptores por clip, en los tres regímenes de
normalización por hablante (ver comun.py). Rejillas anidadas con GroupKFold(5) por actor.

Rejillas (justificación):
  - LogReg: C en escala logarítmica de 1e-4 a 1 (5 órdenes). Con ~1000 clips y 289 rasgos se espera
    regularización fuerte; la rejilla cubre desde casi constante hasta casi sin regularizar.
  - SVM-RBF: C en {1, 3, 10, 30} y gamma alrededor de 1/n_rasgos ≈ 3.5e-3 (el valor 'scale' de
    sklearn para datos estandarizados), un orden de magnitud hacia cada lado.
Regla de predicción de la SVM: predict() (votación uno-contra-uno) para accuracy y
decision_function para AUC, igual que en resultados_tuning/.

Uso: .venv/bin/python scripts/modelos_clasicos.py
"""
import numpy as np

from comun import CACHE, N_CLASES, cargar, clips_calibracion, fila, guardar, normalizar, outer_folds


def correr(nombre, X, y, actor, pipe, grid, evaluado):
    from sklearn.model_selection import GridSearchCV, GroupKFold
    scores = np.zeros((len(y), N_CLASES)); pred = np.zeros(len(y), int); filas = []
    for k, te in enumerate(outer_folds(actor)):
        gs = GridSearchCV(pipe, grid, cv=GroupKFold(5), scoring="accuracy", n_jobs=12)
        gs.fit(X[~te], y[~te], groups=actor[~te])
        est = gs.best_estimator_
        s = est.predict_proba(X[te]) if hasattr(est, "predict_proba") else est.decision_function(X[te])
        scores[te], pred[te] = s, est.predict(X[te])
        ev = te & evaluado
        filas.append(fila(nombre, k, y[ev], scores[ev], pred[ev], gs.best_params_))
    guardar(nombre, filas, scores, pred, evaluado)


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    meta = cargar(); y, actor = meta.emocion.values, meta.actor.values
    calib = clips_calibracion(meta)
    S = np.load(CACHE / "resumen.npz", allow_pickle=True)["X"]
    svm_grid = {"svc__C": [1, 3, 10, 30], "svc__gamma": [1e-4, 3e-4, 1e-3, 3e-3]}
    lr_grid = {"logisticregression__C": [1e-4, 1e-3, 1e-2, 1e-1, 1]}
    for reg, suf in [("ninguna", ""), ("transductiva", "_norm"), ("calibracion", "_calib")]:
        X = normalizar(S, actor, reg, calib)
        ev = ~calib if reg == "calibracion" else np.ones(len(y), bool)
        correr(f"svm_resumen{suf}", X, y, actor, make_pipeline(StandardScaler(), SVC(kernel="rbf")), svm_grid, ev)
        correr(f"logreg_resumen{suf}", X, y, actor,
               make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)), lr_grid, ev)


if __name__ == "__main__":
    main()
