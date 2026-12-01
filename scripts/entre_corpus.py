"""Sugerencia 2: prueba entre corpus. Entrenar con RAVDESS y evaluar en SAVEE sin reentrenar.

SAVEE (Surrey Audio-Visual Expressed Emotion): 480 clips de 4 hablantes británicos (hombres), 7 emociones
(no tiene "calma"); frases distintas a las de RAVDESS. Mide la caída por cambio de dominio: acento,
micrófono, frases y hablantes.

Procedimiento (sin elegir nada con SAVEE):
  - Se entrena con 7 clases (RAVDESS sin "calma").
  - Representación: WavLM Large, pooling de media sobre los tramos con voz (la familia que eligió la
    validación interna en los 18 folds de wavlm_clasificadores.py). Capa y C se eligen con GroupKFold(6)
    por actor sobre los 24 actores de RAVDESS.
  - Referencia dentro del corpus: el mismo procedimiento con los 6 folds externos por actor de RAVDESS.
  - Normalización por hablante: ninguna o transductiva (cada hablante de SAVEE con sus 120 clips).

Uso: .venv/bin/python scripts/entre_corpus.py extraer | evaluar
Salida: data/cache/wavlm_large_savee.npz, resultados_final/entre_corpus.csv
"""
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

from comun import CACHE, OUT, cargar, metricas, normalizar, outer_folds

SAVEE = Path.home() / ".cache/kagglehub/datasets/ejlok1/surrey-audiovisual-expressed-emotion-savee/versions/1/ALL"
# índices de ORDER (neutral, calm, happy, sad, angry, fearful, disgust, surprised)
SAVEE_EMO = {"n": 0, "h": 2, "sa": 3, "a": 4, "f": 5, "d": 6, "su": 7}
CLASES7 = [0, 2, 3, 4, 5, 6, 7]   # sin calma


def meta_savee():
    filas = []
    for f in sorted(SAVEE.glob("*.wav")):
        hab, resto = f.stem.split("_")
        cod = resto.rstrip("0123456789")
        filas.append({"archivo": f.name, "ruta": str(f), "hablante": hab, "emocion": SAVEE_EMO[cod]})
    return pd.DataFrame(filas)


def extraer():
    import librosa
    import torch
    from transformers import AutoFeatureExtractor, WavLMModel
    from wavlm_embeddings import mascara_voz
    warnings.filterwarnings("ignore")
    torch.set_num_threads(16)
    m = meta_savee()
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-large")
    model = WavLMModel.from_pretrained("microsoft/wavlm-large").eval()
    X = np.zeros((len(m), model.config.num_hidden_layers + 1, model.config.hidden_size), np.float16)
    t0 = time.time()
    with torch.inference_mode():
        for i, p in enumerate(m.ruta):
            y, _ = librosa.load(p, sr=16000, mono=True)
            hs = torch.stack(model(**fe(y, sampling_rate=16000, return_tensors="pt"),
                                   output_hidden_states=True).hidden_states)[:, 0]
            mk = torch.from_numpy(mascara_voz(y, hs.shape[1]))
            X[i] = hs[:, mk].mean(1).numpy()
            if i % 100 == 0:
                print(f"  {i}/{len(m)} ({time.time()-t0:.0f}s)", flush=True)
    np.savez(CACHE / "wavlm_large_savee.npz", X=X, archivo=m.archivo.values)
    print(f"SAVEE: {X.shape} en {time.time()-t0:.0f}s")


def elegir(X, y, grupos, cv):
    """Capa y C por validación por grupos (actores). Devuelve (capa, C, puntaje)."""
    from joblib import Parallel, delayed
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def punt(l, C, tr, va):
        warnings.filterwarnings("ignore")
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X[tr, l], y[tr])
        return (m.predict(X[va, l]) == y[va]).mean()

    sp = list(GroupKFold(cv).split(X, groups=grupos))
    tareas = [(l, C) for l in range(X.shape[1]) for C in [1e-3, 1e-2, 1e-1]]
    r = Parallel(n_jobs=14)(delayed(punt)(l, C, tr, va) for l, C in tareas for tr, va in sp)
    r = np.array(r).reshape(len(tareas), len(sp)).mean(1)
    i = int(np.argmax(r))
    return tareas[i][0], tareas[i][1], r[i]


def ajustar(X, y, l, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X[:, l], y)


def evaluar():
    meta = cargar()
    sel = meta.emocion.values != 1                       # sin calma
    yR, aR = meta.emocion.values[sel], meta.actor.values[sel]
    XR0 = np.load(CACHE / "wavlm_large.npz")["voz_media"][sel].astype(np.float32)
    ms = meta_savee()
    z = np.load(CACHE / "wavlm_large_savee.npz", allow_pickle=True)
    assert list(z["archivo"]) == list(ms.archivo)
    XS0 = z["X"].astype(np.float32); yS = ms.emocion.values; hS = ms.hablante.values
    filas = []
    for reg in ["ninguna", "transductiva"]:
        XR = normalizar(XR0, aR, reg)
        XS = normalizar(XS0, hS, reg)
        # dentro del corpus: 6 folds externos por actor, capa y C elegidos en los 20 de entrenamiento
        accs = []
        for k, te in enumerate(outer_folds(aR)):
            l, C, _ = elegir(XR[~te], yR[~te], aR[~te], 5)
            m = ajustar(XR[~te], yR[~te], l, C)
            p = m.predict_proba(XR[te, l])
            accs.append({**metricas7(yR[te], p, m.classes_), "fold": k + 1})
        d = pd.DataFrame(accs)
        filas.append({"regimen": reg, "evaluacion": "RAVDESS (6 folds por actor)",
                      **{c: d[c].mean() for c in ["accuracy", "f1_macro", "auc_macro"]},
                      "sd": d.accuracy.std()})
        # entre corpus: entrenar con los 24 actores, evaluar en SAVEE
        l, C, cvs = elegir(XR, yR, aR, 6)
        m = ajustar(XR, yR, l, C)
        p = m.predict_proba(XS[:, l])
        porh = [metricas7(yS[hS == h], p[hS == h], m.classes_)["accuracy"] for h in np.unique(hS)]
        filas.append({"regimen": reg, "evaluacion": "SAVEE (sin reentrenar)", **metricas7(yS, p, m.classes_),
                      "sd": np.std(porh, ddof=1), "capa": l, "C": C})
        print(filas[-2], "\n", filas[-1], flush=True)
        np.savez_compressed(OUT / f"oof_savee_{reg}.npz", p=p, y=yS, hablante=hS, clases=m.classes_)
    pd.DataFrame(filas).to_csv(OUT / "entre_corpus.csv", index=False)


def metricas7(y, p, clases):
    """Métricas con 7 clases: las probabilidades vienen en el orden de 'clases'."""
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    from sklearn.preprocessing import label_binarize
    pred = clases[p.argmax(1)]
    return {"accuracy": accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro"),
            "auc_macro": roc_auc_score(label_binarize(y, classes=clases), p, average="macro")}


if __name__ == "__main__":
    {"extraer": extraer, "evaluar": evaluar}[sys.argv[1]]()
