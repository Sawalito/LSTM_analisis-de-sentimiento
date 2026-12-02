"""Fase 1: ejemplos concretos (casos de éxito y áreas de mejora) con predicciones fuera de fold.

Cada clip se predice con un modelo que nunca vio a su actor. Se comparan tres modelos, todos con
regresión logística para que las barras sean probabilidades reales (la SVM solo da puntajes):
  base  = LogReg sobre 289 descriptores, sin normalizar (51.1 %, empatado con la SVM)
  sin   = WavLM, representación elegida por validación interna + LogReg, sin normalizar
  mejor = WavLM, representación elegida por validación interna + LogReg, normalización transductiva
          (88.0 %, prácticamente igual a la selección completa, 88.4 %)

Criterios de selección (fijos, sin elegir a mano):
  exito_normalizacion : neutral o tristeza; 'base' y 'sin' fallan; 'mejor' acierta. Máxima prob. de 'mejor'.
  exito_firma         : enojo o asco acertado por los tres; máxima prob. de 'mejor'.
  mejora_valencia     : tristeza predicha como calma por 'mejor' (si no hay, alegría como sorpresa);
                        el caso con la diferencia más pequeña entre las dos probabilidades.
  mejora_confiado     : el error de 'mejor' con mayor confianza en la clase equivocada.
Salida: resultados_final/predicciones_por_clip.csv, resultados_final/ejemplos.csv,
        latex/figures/ejemplo_<caso>.{pdf,png}

Uso: .venv/bin/python scripts/ejemplos.py
"""
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comun import OUT, ROOT, cargar

ES = ["neutral", "calma", "alegría", "tristeza", "enojo", "miedo", "asco", "sorpresa"]
MODELOS = {"base": "logreg_resumen", "sin": "wavlm_elegida_logreg_ninguna", "mejor": "wavlm_elegida_logreg_transductiva"}
FIG = ROOT / "latex" / "figures"
INK, INK2, GRID, BLUE, ORANGE, GRAY = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6", "#eb6834", "#a3a29c"
mpl.rcParams.update({"savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def probabilidades(s):
    assert np.allclose(s.sum(1), 1, atol=1e-3) and (s >= 0).all(), "se esperaban probabilidades"
    return s


def tabla():
    meta = cargar()
    t = meta.copy()
    t["real"] = [ES[i] for i in meta.emocion]
    for k, m in MODELOS.items():
        z = np.load(OUT / "oof" / f"{m}.npz")
        p = probabilidades(z["scores"])
        t[f"pred_{k}"] = [ES[i] for i in z["pred"]]
        t[f"p_{k}"] = p[np.arange(len(p)), meta.emocion]          # prob. de la clase real
        if k == "mejor":
            for i, e in enumerate(ES):
                t[f"prob_{e}"] = p[:, i]
            t["p_max_mejor"] = p.max(1)
    t.to_csv(OUT / "predicciones_por_clip.csv", index=False)
    return t


def elegir(t):
    ok = lambda k: t[f"pred_{k}"] == t.real
    casos = {}
    c = t[t.real.isin(["neutral", "tristeza"]) & ~ok("base") & ~ok("sin") & ok("mejor")]
    casos["exito_normalizacion"] = c.sort_values("p_mejor", ascending=False).iloc[0]
    c = t[t.real.isin(["enojo", "asco"]) & ok("base") & ok("sin") & ok("mejor")]
    casos["exito_firma"] = c.sort_values("p_mejor", ascending=False).iloc[0]
    c = t[(t.real == "tristeza") & (t.pred_mejor == "calma")]
    par = ("tristeza", "calma")
    if not len(c):
        c, par = t[(t.real == "alegría") & (t.pred_mejor == "sorpresa")], ("alegría", "sorpresa")
    c = c.assign(dif=(c[f"prob_{par[1]}"] - c[f"prob_{par[0]}"]).abs())
    casos["mejora_valencia"] = c.sort_values("dif").iloc[0]
    c = t[~ok("mejor")]
    casos["mejora_confiado"] = c.sort_values("p_max_mejor", ascending=False).iloc[0]
    return casos


def figura(caso, r):
    import librosa
    import librosa.display
    sys.path.insert(0, str(ROOT / "src"))
    from ravdess_data import CACHE_DIR
    y, sr = librosa.load(CACHE_DIR / f"Actor_{int(r.actor):02d}" / r.filename, sr=16000)
    fig = plt.figure(figsize=(10, 3.2))
    ax1 = fig.add_axes([0.05, 0.15, 0.5, 0.75])
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64, hop_length=160), ref=np.max)
    librosa.display.specshow(S, sr=sr, hop_length=160, x_axis="time", y_axis="mel", ax=ax1, cmap="magma")
    rms = librosa.feature.rms(y=y, hop_length=160)[0]
    ax1b = ax1.twinx()
    ax1b.plot(np.arange(len(rms)) * 160 / sr, rms, color="white", lw=1.2)
    ax1b.set_yticks([]); ax1b.spines[:].set_visible(False)
    ax1.set_title(f"{r.filename} · actor {int(r.actor)} ({r.genero}) · real: {r.real}", loc="left", fontsize=9)
    ax1.set_xlabel("tiempo (s)"); ax1.set_ylabel("Hz (mel)")
    ax2 = fig.add_axes([0.63, 0.15, 0.35, 0.75])
    p = np.array([r[f"prob_{e}"] for e in ES])
    colores = [BLUE if e == r.real else (ORANGE if e == r.pred_mejor else GRAY) for e in ES]
    ax2.barh(range(8), p, color=colores, height=0.65)
    ax2.set_yticks(range(8), ES); ax2.invert_yaxis(); ax2.set_xlim(0, 1)
    ax2.grid(axis="x", color=GRID); ax2.set_axisbelow(True)
    ax2.set_xlabel("probabilidad (mejor modelo)")
    ax2.set_title(f"base: {r.pred_base} · sin norm.: {r.pred_sin} · mejor: {r.pred_mejor}", loc="left", fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"ejemplo_{caso}.{ext}")
    plt.close(fig)


def main():
    t = tabla()
    casos = elegir(t)
    filas = []
    for caso, r in casos.items():
        figura(caso, r)
        filas.append({"caso": caso, "filename": r.filename, "actor": int(r.actor), "genero": r.genero,
                      "real": r.real, "intensidad": "fuerte" if r.intensidad == 2 else "normal",
                      "pred_base": r.pred_base, "pred_sin": r.pred_sin, "pred_mejor": r.pred_mejor,
                      "p_real_base": r.p_base, "p_real_sin": r.p_sin, "p_real_mejor": r.p_mejor,
                      "p_pred_mejor": r[f"prob_{r.pred_mejor}"]})
    df = pd.DataFrame(filas)
    df.to_csv(OUT / "ejemplos.csv", index=False)
    print(df.to_string())


if __name__ == "__main__":
    main()
