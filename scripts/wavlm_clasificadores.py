"""Selección anidada sobre embeddings congelados de WavLM (Fase 2 del plan).

Nada se fija a mano: en cada fold externo, con GroupKFold(5) por actor sobre los 20 actores de
entrenamiento, se elige en dos etapas:

  Etapa 1, representación: modelo (Base+ / Large) x pooling (todo_media, todo_mediadesv, voz_media,
           voz_mediadesv) x capa (TODAS: 0..12 en Base+, 0..24 en Large). Cada combinación se puntúa con
           regresión logística en su mejor C de {1e-3, 1e-2, 1e-1}.
  Etapa 2, clasificador, sobre la representación elegida:
           - LogReg: C en {1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1}.
           - SVM-RBF: C en {1, 3, 10, 30}; gamma en {0.3, 1, 3} / d (d = dimensión; 1/d es el 'scale' de
             sklearn con datos estandarizados).
           - MLP: 1 capa oculta de {128, 256} unidades, ReLU, alpha (L2) en {1e-4, 1e-3, 1e-2, 1e-1},
             paro temprano interno.
           Gana la combinación con mejor accuracy interna; se reentrena con los 20 actores y se mide
           UNA vez en los 4 de prueba. Esa es la cifra principal ("seleccion_<regimen>").

Además se guardan, como ablaciones, las mejores variantes de cada familia (modelo x pooling, y cada
clasificador) y un ensamble de regla fija: promedio de probabilidades de la mejor LogReg de Base+ y la
mejor de Large. Las curvas internas (puntaje vs capa) quedan en resultados_final/curvas_capas.csv.

Uso: .venv/bin/python scripts/wavlm_clasificadores.py [ninguna transductiva calibracion]
"""
import json
import os
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from comun import CACHE, N_CLASES, OUT, cargar, clips_calibracion, fila, guardar, normalizar, outer_folds

POOLINGS = ["todo_media", "todo_mediadesv", "voz_media", "voz_mediadesv"]
C_ETAPA1 = [1e-3, 1e-2, 1e-1]
N_JOBS = 14


def cargar_rep(cual, pooling):
    z = np.load(CACHE / f"wavlm_{cual}.npz")
    zona, est = pooling.split("_")
    X = z[f"{zona}_media"].astype(np.float32)
    if est == "mediadesv":
        X = np.concatenate([X, z[f"{zona}_desv"].astype(np.float32)], axis=2)
    return X


def _pipe(clf):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), clf)


def _logreg(C):
    from sklearn.linear_model import LogisticRegression
    return _pipe(LogisticRegression(C=C, max_iter=2000))


def _ruta(base, capa):
    return f"{base}_L{capa}.npy"


def _puntaje(base, capa, y, tr, va, make):
    """Accuracy de validación interna. Cada capa está en su propio archivo contiguo (~6 MB), así cada
    tarea lee solo lo que necesita en vez de recorrer el arreglo completo."""
    warnings.filterwarnings("ignore")
    X = np.load(_ruta(base, capa)).astype(np.float32)
    m = make().fit(X[tr], y[tr])
    return (m.predict(X[va]) == y[va]).mean()


def particiones(actor, idx):
    """GroupKFold(5) por actor sobre los clips idx (solo los actores de entrenamiento externo)."""
    from sklearn.model_selection import GroupKFold
    return [(idx[a], idx[b]) for a, b in GroupKFold(5).split(idx, groups=actor[idx])]


def candidatos_clf(d):
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC
    c = [("logreg", {"C": C}, lambda C=C: _logreg(C)) for C in [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1]]
    c += [("svm", {"C": C, "gamma_x_d": g}, lambda C=C, g=g: _pipe(SVC(C=C, gamma=g / d)))
          for C in [1, 3, 10, 30] for g in [0.3, 1, 3]]
    c += [("mlp", {"oculta": h, "alpha": a},
           lambda h=h, a=a: _pipe(MLPClassifier((h,), alpha=a, early_stopping=True, max_iter=400, random_state=0)))
          for h in [128, 256] for a in [1e-4, 1e-3, 1e-2, 1e-1]]
    return c


def puntajes_prueba(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    return model.decision_function(X)


def correr_regimen(reg, meta, reps):
    y, actor = meta.emocion.values, meta.actor.values
    calib = clips_calibracion(meta)
    evaluado = ~calib if reg == "calibracion" else np.ones(len(y), bool)
    tmp = CACHE / "tmp_norm"; tmp.mkdir(exist_ok=True)
    rutas, n_capas = {}, {}
    for key, v in reps.items():                                               # v: (n, capas, dims)
        rutas[key] = str(tmp / f"{reg}_{key[0]}_{key[1]}")
        Z = normalizar(v, actor, reg, calib)
        n_capas[key] = Z.shape[1]
        for l in range(Z.shape[1]):
            np.save(_ruta(rutas[key], l), np.ascontiguousarray(Z[:, l]).astype(np.float16))
        del Z
    capa_de = lambda key, l: np.load(_ruta(rutas[key], l)).astype(np.float32)
    curvas, elecciones = [], []
    res = {}   # nombre -> (scores, pred, filas)

    def registrar(nombre, k, te, s, p, extra):
        sc, pr, fl = res.setdefault(nombre, (np.zeros((len(y), N_CLASES)), np.zeros(len(y), int), []))
        sc[te], pr[te] = s, p
        ev = te & evaluado
        fl.append(fila(nombre, k, y[ev], sc[ev], pr[ev], extra))

    for k, te in enumerate(outer_folds(actor)):
        t0 = time.time()
        idx = np.where(~te)[0]
        splits = particiones(actor, idx)
        # ---- etapa 1: todas las (modelo, pooling, capa, C)
        tareas = [(key, l, C) for key in rutas for l in range(n_capas[key]) for C in C_ETAPA1]
        punt = Parallel(n_jobs=N_JOBS)(delayed(_puntaje)(rutas[key], l, y, tr, va, lambda C=C: _logreg(C))
                                       for key, l, C in tareas for tr, va in splits)
        punt = np.array(punt).reshape(len(tareas), len(splits)).mean(1)
        tab = pd.DataFrame(tareas, columns=["rep", "capa", "C"]).assign(cv=punt)
        best_c = tab.loc[tab.groupby(["rep", "capa"]).cv.idxmax()]
        for _, r in best_c.iterrows():
            curvas.append({"regimen": reg, "fold": k + 1, "modelo_base": r.rep[0], "pooling": r.rep[1],
                           "capa": int(r.capa), "cv": r.cv, "C": r.C})
        # ablaciones de familia: mejor (capa, C) dentro de cada (modelo, pooling), con LogReg
        mejores_fam = {}
        for rep, g in best_c.groupby("rep"):
            r = g.loc[g.cv.idxmax()]
            X = capa_de(rep, int(r.capa))
            m = _logreg(r.C).fit(X[~te], y[~te])
            s = m.predict_proba(X[te])
            nombre = f"wavlm_{rep[0]}_{rep[1]}_logreg_{reg}"
            registrar(nombre, k, te, s, s.argmax(1), {"capa": int(r.capa), "C": r.C, "cv": r.cv})
            mejores_fam[rep] = (r.cv, s)
        # ensamble de regla fija: mejor LogReg de Base+ y mejor de Large (cada una con su pooling y capa)
        if any(r[0] == "large" for r in mejores_fam) and any(r[0] == "base" for r in mejores_fam):
            sb = max((v for r, v in mejores_fam.items() if r[0] == "base"), key=lambda v: v[0])[1]
            sl = max((v for r, v in mejores_fam.items() if r[0] == "large"), key=lambda v: v[0])[1]
            s = (sb + sl) / 2
            registrar(f"wavlm_ensamble_base_large_{reg}", k, te, s, s.argmax(1), None)
        # representación elegida
        r = best_c.loc[best_c.cv.idxmax()]
        rep, capa = r.rep, int(r.capa)
        X = capa_de(rep, capa)
        ruta2 = rutas[rep]
        # ---- etapa 2: clasificador sobre esa representación
        cands = candidatos_clf(X.shape[1])
        p2 = Parallel(n_jobs=N_JOBS)(delayed(_puntaje)(ruta2, capa, y, tr, va, make) for _, _, make in cands for tr, va in splits)
        p2 = np.array(p2).reshape(len(cands), len(splits)).mean(1)
        for fam in ["logreg", "svm", "mlp"]:
            i = max((j for j, c in enumerate(cands) if c[0] == fam), key=lambda j: p2[j])
            m = cands[i][2]().fit(X[~te], y[~te])
            s = puntajes_prueba(m, X[te])
            registrar(f"wavlm_elegida_{fam}_{reg}", k, te, s, m.predict(X[te]),
                      {"modelo_base": rep[0], "pooling": rep[1], "capa": capa, **cands[i][1], "cv": p2[i]})
        i = int(np.argmax(p2))
        m = cands[i][2]().fit(X[~te], y[~te])
        s = puntajes_prueba(m, X[te])
        extra = {"modelo_base": rep[0], "pooling": rep[1], "capa": capa, "clasificador": cands[i][0],
                 **cands[i][1], "cv": p2[i]}
        registrar(f"seleccion_{reg}", k, te, s, m.predict(X[te]), extra)
        elecciones.append({"regimen": reg, "fold": k + 1, **extra})
        print(f"  [{reg}] fold {k+1}: {extra}  test acc {res[f'seleccion_{reg}'][2][-1]['accuracy']:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    for nombre, (sc, pr, fl) in res.items():
        guardar(nombre, fl, sc, pr, evaluado)
    for f in tmp.glob(f"{reg}_*.npy"):
        f.unlink()
    return pd.DataFrame(curvas), pd.DataFrame(elecciones)


def main():
    regimenes = sys.argv[1:] or ["transductiva", "ninguna", "calibracion"]
    meta = cargar()
    reps = {}
    for cual in ["base", "large"]:
        if (CACHE / f"wavlm_{cual}.npz").exists():
            for p in POOLINGS:
                reps[(cual, p)] = cargar_rep(cual, p)
    print("representaciones:", sorted(reps), flush=True)
    for reg in regimenes:
        curvas, elec = correr_regimen(reg, meta, reps)
        for df, f in [(curvas, "curvas_capas.csv"), (elec, "elecciones.csv")]:
            path = OUT / f
            old = pd.read_csv(path) if path.exists() else pd.DataFrame()
            if len(old):
                old = old[old.regimen != reg]
            pd.concat([old, df], ignore_index=True).to_csv(path, index=False)


if __name__ == "__main__":
    main()
