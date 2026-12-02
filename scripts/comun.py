"""Piezas compartidas por todos los experimentos de la entrega final.

Protocolo (idéntico para todos los modelos):
  - 6 folds externos de 4 actores consecutivos (outer_folds de tune_hyperparams.py).
  - Toda elección (hiperparámetros, capa, pooling, clasificador) se hace con GroupKFold por actor
    usando SOLO los 20 actores de entrenamiento del fold. Los 4 de prueba se usan una vez.
  - Métricas por fold: accuracy, F1 macro, AUC macro uno-contra-el-resto y top-2.

Normalización por hablante (sin etiquetas de emoción), tres regímenes:
  - "ninguna"
  - "transductiva": media y desviación de los 60 clips de cada actor (supuesto favorable).
  - "calibracion": solo 2 clips neutrales por actor (repetición 1 de cada frase), como si al usuario
    se le pidiera leer dos frases neutras al empezar. Esos 2 clips se excluyen del puntaje de TODOS
    los modelos que se comparan en ese escenario (se eligieron por su etiqueta).
    Con 2 clips la desviación es ruido, así que se resta solo la media (CMN); la escala global la
    pone el StandardScaler ajustado en entrenamiento.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from tune_hyperparams import ORDER, SEED, outer_folds  # noqa: E402,F401

CACHE = ROOT / "data" / "cache"
OUT = ROOT / "resultados_final"
OUT.mkdir(exist_ok=True)
N_CLASES = len(ORDER)


def cargar():
    """Metadatos y etiquetas en el orden de la caché (ordenado por nombre de archivo)."""
    z = np.load(CACHE / "resumen.npz", allow_pickle=True)
    fn = z["filename"]
    p = np.array([f.split(".")[0].split("-") for f in fn]).astype(int)
    meta = pd.DataFrame({"filename": fn, "emocion": p[:, 2] - 1, "intensidad": p[:, 3], "frase": p[:, 4],
                         "repeticion": p[:, 5], "actor": p[:, 6]})
    meta["genero"] = np.where(meta.actor % 2 == 1, "hombre", "mujer")
    return meta


def clips_calibracion(meta):
    """2 clips neutrales por actor: repetición 1 de cada frase."""
    return ((meta.emocion == 0) & (meta.repeticion == 1)).values


def normalizar(X, actor, regimen, calib=None):
    """Normalización por hablante. X: (n, ...) con los clips en el eje 0."""
    if regimen == "ninguna":
        return X
    X = X.astype(np.float32, copy=True)
    for a in np.unique(actor):
        m = actor == a
        if regimen == "transductiva":
            ref = X[m]
            X[m] = (X[m] - ref.mean(0)) / (ref.std(0) + 1e-6)
        elif regimen == "calibracion":
            X[m] = X[m] - X[m & calib].mean(0)
        else:
            raise ValueError(regimen)
    return X


def metricas(y, scores, pred=None):
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    from sklearn.preprocessing import label_binarize
    pred = scores.argmax(1) if pred is None else pred
    top2 = np.mean([yy in np.argsort(-s)[:2] for yy, s in zip(y, scores)])
    return {"accuracy": accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro"),
            "auc_macro": roc_auc_score(label_binarize(y, classes=range(N_CLASES)), scores, average="macro"),
            "top2": top2}


def guardar(nombre, filas, scores, pred, evaluado):
    """Guarda filas por fold (resultados_final/folds.csv, reemplazando ese modelo) y las predicciones
    fuera de fold (resultados_final/oof/<nombre>.npz)."""
    (OUT / "oof").mkdir(exist_ok=True)
    np.savez_compressed(OUT / "oof" / f"{nombre}.npz", scores=scores, pred=pred, evaluado=evaluado)
    f = OUT / "folds.csv"
    df = pd.read_csv(f) if f.exists() else pd.DataFrame()
    if len(df):
        df = df[df.modelo != nombre]
    df = pd.concat([df, pd.DataFrame(filas)], ignore_index=True)
    df.to_csv(f, index=False)
    r = pd.DataFrame(filas)
    print(f"{nombre:34s} acc {r.accuracy.mean()*100:5.1f} ± {r.accuracy.std()*100:4.1f}  f1 {r.f1_macro.mean():.3f}  "
          f"auc {r.auc_macro.mean():.3f}  top2 {r.top2.mean()*100:5.1f}", flush=True)


def fila(nombre, k, y, scores, pred, extra=None):
    return {"modelo": nombre, "fold": k + 1, "actores": f"{4*k+1}-{4*k+4}", **metricas(y, scores, pred),
            **({"params": json.dumps(extra)} if extra else {})}
