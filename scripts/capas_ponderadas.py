"""Sugerencia 4: combinar las capas de WavLM con pesos aprendidos, en vez de elegir una sola.

Es la técnica estándar del benchmark SUPERB: representación = suma ponderada de las capas, con pesos
softmax(a) aprendidos junto con un clasificador lineal. Aquí sobre WavLM Large con media sobre los tramos
con voz (la familia elegida por la validación interna en los 18 folds).

Selección anidada: en cada fold externo, el weight decay en {1e-4, 1e-3, 1e-2, 1e-1} y el número de épocas
(1 a 60) se eligen con GroupKFold(5) por actor sobre los 20 actores de entrenamiento; luego se reentrena con
los 20 y se mide una vez en los 4 de prueba. Regímenes: sin normalizar y normalización transductiva.

Uso: .venv/bin/python scripts/capas_ponderadas.py
Salida: resultados_final/folds.csv (modelos capas_ponderadas_<regimen>), resultados_final/pesos_capas.csv
"""
import time

import numpy as np
import pandas as pd

from comun import CACHE, N_CLASES, OUT, SEED, cargar, fila, guardar, normalizar, outer_folds

WDS, EPOCAS, LOTE, LR = [1e-4, 1e-3, 1e-2, 1e-1], 60, 64, 1e-3


def modelo(L, D):
    import torch
    from torch import nn

    class SumaPonderada(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Parameter(torch.zeros(L))
            self.drop = nn.Dropout(0.2)
            self.lin = nn.Linear(D, N_CLASES)

        def forward(self, x):                      # x: (B, L, D), ya estandarizado por capa
            w = self.a.softmax(0)
            return self.lin(self.drop((w[None, :, None] * x).sum(1)))

    return SumaPonderada()


def entrenar(Xtr, ytr, wd, epocas, Xva=None, yva=None):
    """Devuelve el modelo y, si hay validación, la accuracy por época."""
    import torch
    from torch import nn
    torch.manual_seed(SEED)
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6    # escalado por capa y dim (train)
    T = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32)
    xt, yt = T(Xtr), torch.tensor(ytr)
    xv = T(Xva) if Xva is not None else None
    m = modelo(Xtr.shape[1], Xtr.shape[2])
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=wd)
    curva = []
    for ep in range(epocas):
        m.train(); perm = torch.randperm(len(xt))
        for i in range(0, len(perm), LOTE):
            b = perm[i:i + LOTE]
            opt.zero_grad(); nn.functional.cross_entropy(m(xt[b]), yt[b]).backward(); opt.step()
        if xv is not None:
            m.eval()
            with torch.no_grad():
                curva.append((m(xv).argmax(1).numpy() == yva).mean())
    m.eval()
    return m, T, curva


def main():
    import torch
    from sklearn.model_selection import GroupKFold
    torch.set_num_threads(14)
    meta = cargar(); y, actor = meta.emocion.values, meta.actor.values
    X0 = np.load(CACHE / "wavlm_large.npz")["voz_media"].astype(np.float32)     # (1440, 25, 1024)
    pesos = []
    for reg in ["ninguna", "transductiva"]:
        X = normalizar(X0, actor, reg)
        sc = np.zeros((len(y), N_CLASES)); filas = []
        for k, te in enumerate(outer_folds(actor)):
            t0 = time.time()
            idx = np.where(~te)[0]
            curvas = {wd: [] for wd in WDS}
            for a, b in GroupKFold(5).split(idx, groups=actor[idx]):
                tr, va = idx[a], idx[b]
                for wd in WDS:
                    curvas[wd].append(entrenar(X[tr], y[tr], wd, EPOCAS, X[va], y[va])[2])
            medias = {wd: np.mean(c, 0) for wd, c in curvas.items()}
            wd = max(medias, key=lambda w: medias[w].max())
            ep = int(np.argmax(medias[wd])) + 1
            m, T, _ = entrenar(X[~te], y[~te], wd, ep)
            with torch.no_grad():
                p = m(T(X[te])).softmax(1).numpy()
                w = m.a.softmax(0).numpy()
            sc[te] = p
            filas.append(fila(f"capas_ponderadas_{reg}", k, y[te], p, p.argmax(1),
                              {"wd": wd, "epocas": ep, "cv": float(medias[wd].max())}))
            pesos += [{"regimen": reg, "fold": k + 1, "capa": l, "peso": float(v)} for l, v in enumerate(w)]
            print(f"  [{reg}] fold {k+1}: wd {wd:g}, {ep} épocas, interna {medias[wd].max():.3f}, "
                  f"prueba {filas[-1]['accuracy']:.3f} ({time.time()-t0:.0f}s)", flush=True)
        guardar(f"capas_ponderadas_{reg}", filas, sc, sc.argmax(1), np.ones(len(y), bool))
    pd.DataFrame(pesos).to_csv(OUT / "pesos_capas.csv", index=False)


if __name__ == "__main__":
    main()
