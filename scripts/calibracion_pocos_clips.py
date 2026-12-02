"""Sugerencia 3: ¿cuánto audio sin etiquetar de una persona nueva hace falta para normalizar?

Para cada fold externo se usa la configuración que eligió la validación interna en el régimen transductivo
(resultados_final/elecciones.csv: modelo, pooling, capa, clasificador e hiperparámetros); no se elige nada
nuevo con la prueba. El modelo se entrena con los 20 actores de entrenamiento normalizados con todos sus
clips. Cada actor de prueba se normaliza solo con n clips suyos elegidos al azar (cualquier emoción; las
etiquetas no se usan), y esos n clips se excluyen del puntaje. Se comparan dos estadísticos:
  - "media": se resta solo la media (estable con pocos clips),
  - "z": se resta la media y se divide entre la desviación.
Referencia: el modelo sin normalizar (seleccion_ninguna), puntuado en los mismos clips.
n en {2, 4, 8, 16, 30} con 10 repeticiones, y n = 60 (todos: régimen transductivo).

Uso: .venv/bin/python scripts/calibracion_pocos_clips.py
Salida: resultados_final/calibracion_pocos_clips.csv
"""
import os
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd

from comun import OUT, cargar, outer_folds
from wavlm_clasificadores import _logreg, _pipe, cargar_rep

NS, REPS = [2, 4, 8, 16, 30], 10


def clasificador(r, d):
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC
    if r.clasificador == "logreg":
        return _logreg(r.C)
    if r.clasificador == "svm":
        return _pipe(SVC(C=r.C, gamma=r.gamma_x_d / d))
    return _pipe(MLPClassifier((int(r.oculta),), alpha=r.alpha, early_stopping=True, max_iter=400, random_state=0))


def norm_con(X, actor, mask, stat):
    """Normaliza cada actor con las estadísticas de sus clips en mask."""
    X = X.copy()
    for a in np.unique(actor):
        m = actor == a
        ref = X[m & mask]
        X[m] = X[m] - ref.mean(0)
        if stat == "z":
            X[m] = X[m] / (ref.std(0) + 1e-6)
    return X


def main():
    warnings.filterwarnings("ignore")
    meta = cargar(); y, actor = meta.emocion.values, meta.actor.values
    el = pd.read_csv(OUT / "elecciones.csv").query("regimen == 'transductiva'").set_index("fold")
    sin = np.load(OUT / "oof" / "seleccion_ninguna.npz")["pred"]
    cache, filas = {}, []
    for k, te in enumerate(outer_folds(actor)):
        r = el.loc[k + 1]
        key = (r.modelo_base, r.pooling)
        if key not in cache:
            cache[key] = cargar_rep(*key)
        X = cache[key][:, int(r.capa)]
        todos = np.ones(len(y), bool)
        for stat in ["media", "z"]:
            Xtr = norm_con(X, actor, todos, stat)[~te]
            m = clasificador(r, X.shape[1]).fit(Xtr, y[~te])
            rng = np.random.default_rng(1000 + k)
            for n in NS + [60]:
                for rep in range(1 if n == 60 else REPS):
                    calib = np.zeros(len(y), bool)
                    for a in np.unique(actor[te]):
                        idx = np.where(actor == a)[0]
                        calib[rng.choice(idx, n, replace=False) if n < 60 else idx] = True
                    Xte = norm_con(X, actor, calib, stat)
                    ev = te & (~calib if n < 60 else todos)
                    filas.append({"fold": k + 1, "estadistico": stat, "n": n, "rep": rep,
                                  "acc": (m.predict(Xte[ev]) == y[ev]).mean(),
                                  "acc_sin_normalizar": (sin[ev] == y[ev]).mean()})
        print(f"fold {k+1} listo", flush=True)
    d = pd.DataFrame(filas)
    d.to_csv(OUT / "calibracion_pocos_clips.csv", index=False)
    res = d.groupby(["estadistico", "n", "fold"])[["acc", "acc_sin_normalizar"]].mean() \
           .groupby(["estadistico", "n"]).mean()
    print((res * 100).round(1).to_string())


if __name__ == "__main__":
    main()
