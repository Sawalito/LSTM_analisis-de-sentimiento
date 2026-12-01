"""Red Conv1D + BiLSTM sobre la secuencia (22 canales x 108 cuadros), con selección anidada.

Por qué esta arquitectura (en vez de la CNN de la referencia sobre el vector plano):
  - La CNN convolucionaba un vector aplanado [ZCR | RMS | MFCC(t1) | MFCC(t2) | ...]: los vecinos no
    eran instantes de tiempo. Aquí los mismos 2376 valores se reacomodan como 22 canales en el tiempo.
  - Conv1D (kernel 5 ~ 115 ms, del orden de una sílaba) extrae patrones locales en el tiempo.
  - BiLSTM modela la evolución de la frase (prosodia) en ambas direcciones.
  - Pooling de media y máximo en el tiempo: insensible a dónde empieza la voz.
  - Sin capa densa grande (la de la CNN tenía el 94 % de sus 656 mil parámetros).

Modelos:
  crnn_fijo[_norm]          hiperparámetros fijados de antemano (los de la entrega anterior).
  crnn_fijo[_norm]_sin_aug  ablación: igual pero sin las 2 copias aumentadas.
  crnn_optuna_norm          búsqueda bayesiana (TPE) anidada: en cada fold externo, 12 pruebas
                            evaluadas en 4 actores de validación separados de los de entrenamiento
                            (y de los de prueba). Rangos y justificación en ESPACIO.
Normalización: "norm" = transductiva por hablante (ver comun.py).

Uso: .venv/bin/python scripts/experimentos_red.py [fijo] [ablacion] [optuna]
"""
import copy
import json
import sys
import time

import numpy as np
import pandas as pd

from comun import CACHE, N_CLASES, OUT, SEED, cargar, fila, guardar, outer_folds

N_FR, N_CH = 108, 22
FIJO = {"lr": 2e-3, "wd": 1e-2, "filtros": 64, "oculta": 64, "drop": 0.3, "mascara": 16, "suavizado": 0.1}
# Espacio de búsqueda (cada rango se justifica en la presentación):
ESPACIO = {
    "lr": ("log", 3e-4, 3e-3),       # pico de OneCycle con AdamW; habitual en redes conv/LSTM pequeñas
    "wd": ("log", 1e-4, 1e-1),       # de casi sin regularizar a muy regularizado (pocos hablantes)
    "filtros": ("cat", [32, 64, 128]),   # capacidad de la etapa convolucional
    "oculta": ("cat", [32, 64, 128]),    # unidades LSTM por dirección
    "drop": ("float", 0.1, 0.5),     # dropout antes de la salida
    "mascara": ("cat", [0, 8, 16, 24]),  # ancho máximo de time masking en cuadros (0 = sin SpecAugment)
    "suavizado": ("cat", [0.0, 0.1]),    # label smoothing
}
EPOCAS, PACIENCIA, LOTE = 40, 10, 64


def secuencia(V):
    zcr, rms, mfcc = V[..., :N_FR], V[..., N_FR:2 * N_FR], V[..., 2 * N_FR:]
    mfcc = np.moveaxis(mfcc.reshape(*V.shape[:-1], N_FR, 20), -1, -2)
    return np.concatenate([zcr[..., None, :], rms[..., None, :], mfcc], axis=-2).astype(np.float32)


def norm_hablante(Q, actor):
    """z-score por actor y canal, sobre sus clips, variantes y cuadros (sin etiquetas)."""
    Q = Q.copy()
    for a in np.unique(actor):
        m = actor == a
        mu = Q[m].mean(axis=(0, 1, 3), keepdims=True)[0]
        sd = Q[m].std(axis=(0, 1, 3), keepdims=True)[0] + 1e-6
        Q[m] = (Q[m] - mu) / sd
    return Q


def red(cfg):
    import torch
    from torch import nn
    f, h = cfg["filtros"], cfg["oculta"]

    class CRNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(N_CH, f, 5, padding=2), nn.BatchNorm1d(f), nn.ReLU(), nn.Dropout(0.2),
                nn.Conv1d(f, f, 5, padding=2), nn.BatchNorm1d(f), nn.ReLU(), nn.MaxPool1d(2))
            self.rnn = nn.LSTM(f, h, batch_first=True, bidirectional=True)
            self.head = nn.Sequential(nn.Dropout(cfg["drop"]), nn.Linear(4 * h, N_CLASES))

        def forward(self, x):
            o, _ = self.rnn(self.conv(x).transpose(1, 2))
            return self.head(torch.cat([o.mean(1), o.amax(1)], 1))

    return CRNN()


def entrenar(cfg, Xtr, ytr, Xva, yva, semilla, trial=None):
    import torch
    from torch import nn
    torch.manual_seed(semilla); rng = np.random.default_rng(semilla)
    model = red(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], epochs=EPOCAS,
                                                steps_per_epoch=-(-len(Xtr) // LOTE))
    mejor, estado, espera = -1, None, 0
    for ep in range(EPOCAS):
        model.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), LOTE):
            b = perm[i:i + LOTE]
            if len(b) < 2:
                sched.step(); continue
            x = Xtr[b].clone()
            if cfg["mascara"]:
                w = rng.integers(0, cfg["mascara"], len(x)); t0 = rng.integers(0, N_FR - cfg["mascara"], len(x))
                for j in range(len(x)):
                    x[j, :, t0[j]:t0[j] + w[j]] = 0
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x), ytr[b], label_smoothing=cfg["suavizado"])
            loss.backward(); opt.step(); sched.step()
        acc = (probas(model, Xva).argmax(1) == yva.numpy()).mean()
        if trial is not None:
            trial.report(acc, ep)
            if trial.should_prune():
                import optuna
                raise optuna.TrialPruned()
        if acc > mejor:
            mejor, estado, espera = acc, copy.deepcopy(model.state_dict()), 0
        else:
            espera += 1
            if espera >= PACIENCIA:
                break
    model.load_state_dict(estado)
    return model, mejor


def probas(model, X, bs=512):
    import torch
    model.eval()
    with torch.no_grad():
        return torch.cat([model(X[i:i + bs]).softmax(1) for i in range(0, len(X), bs)]).numpy()


def particion(Q, y, actor, k, te, aumentar):
    import torch
    va = np.isin(actor, np.random.default_rng(SEED + k).choice(np.unique(actor[~te]), 4, replace=False))
    tr = ~te & ~va
    nv = Q.shape[1] if aumentar else 1
    Xtr = Q[tr, :nv].reshape(-1, N_CH, N_FR); ytr = np.repeat(y[tr], nv)
    mu, sd = Xtr.mean((0, 2), keepdims=True), Xtr.std((0, 2), keepdims=True) + 1e-6
    T = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32)
    return T(Xtr), torch.tensor(ytr), T(Q[va, 0]), torch.tensor(y[va]), T(Q[te, 0])


def correr(nombre, Q, y, actor, cfg_por_fold, aumentar=True, semillas=2, buscar=False):
    import torch
    torch.set_num_threads(14)
    sc = np.zeros((len(y), N_CLASES)); filas = []; elegidas = []
    for k, te in enumerate(outer_folds(actor)):
        t0 = time.time()
        Xtr, ytr, Xva, yva, Xte = particion(Q, y, actor, k, te, aumentar)
        cfg = cfg_por_fold
        if buscar:
            cfg = buscar_optuna(Xtr, ytr, Xva, yva, k)
            elegidas.append({"fold": k + 1, **cfg})
        p = np.mean([probas(entrenar(cfg, Xtr, ytr, Xva, yva, SEED + 100 * s)[0], Xte) for s in range(semillas)], 0)
        sc[te] = p
        filas.append(fila(nombre, k, y[te], p, p.argmax(1), cfg))
        print(f"  {nombre} fold {k+1}: acc {filas[-1]['accuracy']:.3f} ({time.time()-t0:.0f}s) {cfg if buscar else ''}",
              flush=True)
    guardar(nombre, filas, sc, sc.argmax(1), np.ones(len(y), bool))
    if elegidas:
        pd.DataFrame(elegidas).to_csv(OUT / "crnn_optuna_elegidas.csv", index=False)


def buscar_optuna(Xtr, ytr, Xva, yva, k, n=12):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objetivo(trial):
        cfg = {}
        for nom, (tipo, *r) in ESPACIO.items():
            cfg[nom] = (trial.suggest_float(nom, r[0], r[1], log=True) if tipo == "log" else
                        trial.suggest_float(nom, r[0], r[1]) if tipo == "float" else
                        trial.suggest_categorical(nom, r[0]))
        return entrenar(cfg, Xtr, ytr, Xva, yva, SEED, trial)[1]

    est = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED + k),
                              pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=10))
    est.enqueue_trial(FIJO)   # la configuración a priori compite como una prueba más
    est.optimize(objetivo, n_trials=n)
    pd.DataFrame([{**t.params, "valor": t.value, "estado": t.state.name, "fold": k + 1} for t in est.trials]) \
        .to_csv(OUT / f"crnn_optuna_pruebas_fold{k+1}.csv", index=False)
    return est.best_params


def main():
    que = sys.argv[1:] or ["fijo", "ablacion", "optuna"]
    meta = cargar(); y, actor = meta.emocion.values, meta.actor.values
    V = np.load(CACHE / "plano.npz", allow_pickle=True)["X"]
    Q = secuencia(V)                                  # (1440, 3 variantes, 22, 108)
    Qn = norm_hablante(Q, actor)
    n_par = sum(p.numel() for p in red(FIJO).parameters())
    (OUT / "crnn_parametros.json").write_text(json.dumps({"fijo": n_par}))
    if "fijo" in que:
        correr("crnn_fijo", Q, y, actor, FIJO)
        correr("crnn_fijo_norm", Qn, y, actor, FIJO)
    if "ablacion" in que:
        correr("crnn_fijo_sin_aug", Q, y, actor, FIJO, aumentar=False)
        correr("crnn_fijo_norm_sin_aug", Qn, y, actor, FIJO, aumentar=False)
    if "optuna" in que:
        correr("crnn_optuna_norm", Qn, y, actor, None, buscar=True)


if __name__ == "__main__":
    main()
