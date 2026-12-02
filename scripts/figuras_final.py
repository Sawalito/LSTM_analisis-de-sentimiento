"""Figuras y cifras (macros LaTeX) de la entrega final. No entrena nada.

Lee resultados_tuning/ (CNN de la búsqueda original) y resultados_final/ y escribe:
  latex/figures/final_*.{pdf,png}
  latex/resultados_final.tex   (todas las cifras que citan la presentación y el reporte)

Uso: .venv/bin/python scripts/figuras_final.py
"""
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from comun import OUT, ROOT, cargar, clips_calibracion, metricas

FIG = ROOT / "latex" / "figures"
TUN = ROOT / "resultados_tuning"
ES = ["neutral", "calma", "alegría", "tristeza", "enojo", "miedo", "asco", "sorpresa"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#a3a29c"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
mpl.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True})

NOMBRES = {
    "cnn_tuned": "CNN Conv1D, vector plano",
    "logreg_plano": "LogReg, vector plano",
    "svm_resumen": "SVM, 289 descriptores",
    "logreg_resumen": "LogReg, 289 descriptores",
    "svm_resumen_norm": "SVM, 289 descr. + norm.",
    "logreg_resumen_norm": "LogReg, 289 descr. + norm.",
    "crnn_fijo": "Conv1D+BiLSTM",
    "crnn_fijo_norm": "Conv1D+BiLSTM + norm.",
    "crnn_optuna_norm": "Conv1D+BiLSTM + norm. (Optuna)",
    "seleccion_ninguna": "WavLM, selección anidada",
    "seleccion_transductiva": "WavLM + norm., selección anidada",
    "wavlm_ensamble_base_large_transductiva": "WavLM Base+ y Large promediados + norm.",
    "capas_ponderadas_ninguna": "WavLM Large, capas ponderadas",
    "capas_ponderadas_transductiva": "WavLM Large, capas ponderadas + norm.",
}


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"final_{name}.{ext}")
    plt.close(fig)


def resultados():
    f = pd.read_csv(OUT / "folds.csv")
    t = pd.read_csv(TUN / "folds.csv")
    t = t[t.modelo.isin(["cnn_tuned", "logreg_plano"])]
    res = pd.concat([f, t], ignore_index=True)
    s = res.groupby("modelo").agg(acc=("accuracy", "mean"), sd=("accuracy", "std"), f1=("f1_macro", "mean"),
                                  auc=("auc_macro", "mean"), top2=("top2", "mean"))
    piv = res.pivot(index="fold", columns="modelo", values="accuracy")
    s["gana_svm"] = [int((piv[m] > piv["svm_resumen"]).sum()) for m in s.index]
    return res, s, piv


def escalera(s):
    pasos = [("cnn_tuned", "CNN de la referencia\n(vector plano)"),
             ("svm_resumen", "289 descriptores\npor clip (SVM)"),
             ("svm_resumen_norm", "+ normalización\npor hablante"),
             ("seleccion_ninguna", "WavLM congelado\n(sin normalizar)"),
             ("seleccion_transductiva", "WavLM + normalización\n(selección anidada)")]
    pasos = [(m, e) for m, e in pasos if m in s.index]
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    x = np.arange(len(pasos))
    v = [s.loc[m, "acc"] * 100 for m, _ in pasos]
    e = [s.loc[m, "sd"] * 100 for m, _ in pasos]
    ax.bar(x, v, yerr=e, color=[GRAY] + [BLUE] * (len(pasos) - 1), width=0.6,
           error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3})
    for i, (a, b) in enumerate(zip(v, e)):
        ax.text(i, a + b + 1.5, f"{a:.1f} %", ha="center", fontsize=9)
        if i:
            ax.text(i - 0.5, max(v[i - 1], a) + 12, f"{a - v[i-1]:+.1f}", ha="center", fontsize=9, color=ORANGE)
    ax.axhline(12.5, color=INK2, ls="--", lw=1); ax.text(len(pasos) - 0.6, 14, "azar 12.5 %", fontsize=8, color=INK2)
    ax.set_xticks(x, [e for _, e in pasos], fontsize=8.5); ax.set_ylim(0, 110)
    ax.set_ylabel("accuracy, actores no vistos (%)"); ax.grid(axis="x", visible=False)
    save(fig, "escalera")


def comparacion(s):
    orden = [m for m in NOMBRES if m in s.index]
    d = s.loc[orden].sort_values("acc")
    fig, ax = plt.subplots(figsize=(7.8, 0.42 * len(d) + 0.9))
    y = np.arange(len(d))
    col = [BLUE if "seleccion" in m or "wavlm" in m else (AQUA if "crnn" in m else GRAY) for m in d.index]
    ax.barh(y, d.acc * 100, xerr=d.sd * 100, color=col, height=0.62,
            error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
    for i, (a, sd, auc) in enumerate(zip(d.acc, d.sd, d.auc)):
        ax.text(a * 100 + sd * 100 + 1, i, f"{a*100:.1f} %" + ("  ·  sin AUC" if np.isnan(auc) else f"  ·  AUC {auc:.3f}"), va="center", fontsize=8.5)
    ax.set_yticks(y, [NOMBRES[m] for m in d.index], fontsize=9); ax.set_xlim(0, 118)
    ax.axvline(12.5, color=INK2, lw=1, ls="--")
    ax.set_xlabel("accuracy con actores no vistos (media ± desv., 6 folds)"); ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend([Patch(color=GRAY), Patch(color=AQUA), Patch(color=BLUE)],
              ["descriptores / CNN", "red sobre la secuencia", "WavLM"], frameon=False, fontsize=8.5, loc="lower right")
    save(fig, "comparacion")


def curvas_capas():
    c = pd.read_csv(OUT / "curvas_capas.csv")
    c = c[c.regimen == "transductiva"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, mb, tit in zip(axes, ["base", "large"], ["WavLM Base+ (12 capas)", "WavLM Large (24 capas)"]):
        for j, p in enumerate(["todo_media", "todo_mediadesv", "voz_media", "voz_mediadesv"]):
            g = c[(c.modelo_base == mb) & (c.pooling == p)].groupby("capa").cv
            m, sd = g.mean() * 100, g.std() * 100
            ax.plot(m.index, m.values, color=CAT[j], lw=1.8, label=p.replace("_", ", ").replace("mediadesv", "media+desv."))
            ax.fill_between(m.index, m - sd, m + sd, color=CAT[j], alpha=0.12, lw=0)
        ax.set_title(tit, loc="left", fontsize=10); ax.set_xlabel("capa (0 = salida convolucional)")
    axes[0].set_ylabel("accuracy de validación interna (%)")
    axes[1].legend(frameon=False, fontsize=8, loc="lower center")
    save(fig, "curvas_capas")


def confusion_recall(best):
    from sklearn.metrics import confusion_matrix
    meta = cargar(); y = meta.emocion.values
    z = {m: np.load(OUT / "oof" / f"{m}.npz") for m in ["svm_resumen", best]}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    rec = {}
    for ax, m in zip(axes, ["svm_resumen", best]):
        cm = confusion_matrix(y, z[m]["pred"], normalize="true") * 100
        rec[m] = cm.diagonal()
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for i in range(8):
            for j in range(8):
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=8, color="white" if cm[i, j] > 55 else INK)
        ax.set_xticks(range(8), ES, rotation=45, ha="right", fontsize=9); ax.set_yticks(range(8), ES, fontsize=9)
        ax.grid(False); ax.set_xlabel("predicha"); ax.set_title(NOMBRES[m], loc="left", fontsize=10)
    axes[0].set_ylabel("real (% por fila)")
    save(fig, "confusion")
    fig, ax = plt.subplots(figsize=(7.8, 3.2))
    x = np.arange(8); w = 0.38
    ax.bar(x - w / 2 - 0.01, rec["svm_resumen"], w, color=GRAY, label=NOMBRES["svm_resumen"])
    ax.bar(x + w / 2 + 0.01, rec[best], w, color=BLUE, label=NOMBRES[best])
    ax.set_xticks(x, ES, fontsize=9); ax.set_ylabel("recall (%)"); ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False); ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left")
    save(fig, "recall")
    return rec


def roc(best):
    """Curvas con las probabilidades fuera de fold de la variante LogReg de la representación elegida:
    sus probabilidades son comparables entre folds (las de una SVM elegida en algún fold no lo son)."""
    from sklearn.metrics import auc, roc_curve
    y = cargar().emocion.values
    s = np.load(OUT / "oof" / "wavlm_elegida_logreg_transductiva.npz")["scores"]
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    aucs = {}
    for c in range(8):
        f, t, _ = roc_curve(y == c, s[:, c]); aucs[ES[c]] = auc(f, t)
        ax.plot(f, t, color=CAT[c], lw=1.5, label=f"{ES[c]} ({aucs[ES[c]]:.3f})")
    ax.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1)
    ax.set_xlabel("tasa de falsos positivos"); ax.set_ylabel("tasa de verdaderos positivos")
    ax.legend(frameon=False, fontsize=8, title="clase (AUC)", title_fontsize=8, loc="lower right")
    save(fig, "roc")
    return aucs


def escenarios():
    """Accuracy en los mismos 1392 clips (sin los 48 de calibración) para los tres regímenes."""
    meta = cargar(); y = meta.emocion.values; ev = ~clips_calibracion(meta)
    filas = []
    for fam, nombres in [("SVM, 289 descr.", ["svm_resumen", "svm_resumen_calib", "svm_resumen_norm"]),
                         ("WavLM, selección", ["seleccion_ninguna", "seleccion_calibracion", "seleccion_transductiva"])]:
        for reg, m in zip(["ninguna", "calibración (2 clips neutrales)", "transductiva (60 clips)"], nombres):
            f = OUT / "oof" / f"{m}.npz"
            if not f.exists():
                continue
            z = np.load(f)
            # métricas por fold y promedio (las puntuaciones de folds distintos no son comparables entre sí)
            ms = [metricas(y[te & ev], z["scores"][te & ev], z["pred"][te & ev]) for te in
                  [np.isin(meta.actor, range(4 * k + 1, 4 * k + 5)) for k in range(6)]]
            accs = [m["accuracy"] for m in ms]
            filas.append({"familia": fam, "regimen": reg, "acc": np.mean(accs), "sd": np.std(accs, ddof=1),
                          "auc": np.mean([m["auc_macro"] for m in ms])})
    d = pd.DataFrame(filas)
    if len(d):
        fig, ax = plt.subplots(figsize=(7.4, 3.2))
        regs = d.regimen.unique(); x = np.arange(len(regs)); w = 0.38
        for j, (fam, g) in enumerate(d.groupby("familia", sort=False)):
            g = g.set_index("regimen").reindex(regs)
            ax.bar(x + (j - 0.5) * w, g.acc * 100, w, yerr=g.sd * 100, color=[GRAY, BLUE][j], label=fam,
                   error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
            for i, a in enumerate(g.acc * 100):
                ax.text(x[i] + (j - 0.5) * w, a + 6, f"{a:.1f}", ha="center", fontsize=8.5)
        ax.set_xticks(x, regs, fontsize=9); ax.set_ylim(0, 110); ax.set_ylabel("accuracy (%)")
        ax.grid(axis="x", visible=False); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        save(fig, "escenarios")
    return d


def curva_cnn():
    h = pd.read_csv(TUN / "cnn_historial.csv")
    h = h[h.config == 0].groupby("epoca")[["acc_train", "acc_val"]].mean()
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.plot(h.index, h.acc_train * 100, color=BLUE, lw=2, label="entrenamiento")
    ax.plot(h.index, h.acc_val * 100, color=ORANGE, lw=2, label="validación (actores no vistos)")
    ax.axhline(12.5, color=GRAY, lw=1, ls="--")
    ax.set_xlabel("época"); ax.set_ylabel("accuracy (%)"); ax.set_ylim(0, 105)
    ax.legend(frameon=False, loc="center right")
    save(fig, "curva_cnn")
    return h


def identidad():
    """¿Cuánto revelan los rasgos sobre QUIÉN habla? Exactitud para identificar al actor (24 clases) y el
    género, con y sin normalización por hablante (5 folds estratificados por clip). Se guarda en caché."""
    f = OUT / "identidad.json"
    if f.exists():
        return json.loads(f.read_text())
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from comun import CACHE, normalizar
    meta = cargar(); actor = meta.actor.values; gen = (actor % 2 == 0).astype(int)
    el = pd.read_csv(OUT / "elecciones.csv").query("regimen == 'transductiva'")
    capa = int(el.capa.mode()[0])
    z = np.load(CACHE / "wavlm_large.npz")
    reps = {"descriptores": np.load(CACHE / "resumen.npz", allow_pickle=True)["X"],
            "wavlm": z["voz_media"][:, capa].astype(np.float32)}
    out = {"capa": capa}
    for nom, X in reps.items():
        for reg in ["ninguna", "transductiva"]:
            Z = normalizar(X, actor, reg)
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
            cv = StratifiedKFold(5, shuffle=True, random_state=0)
            out[f"{nom}_{reg}_actor"] = cross_val_score(clf, Z, actor, cv=cv, n_jobs=5).mean()
            out[f"{nom}_{reg}_genero"] = cross_val_score(clf, Z, gen, cv=cv, n_jobs=5).mean()
    f.write_text(json.dumps(out, indent=1))
    return out


def activacion(best):
    """Sugerencia 5: ¿los errores restantes son de activación o de valencia? Grupos de activación tomados
    del EDA: las 4 emociones con mayor energía RMS mediana (alta) contra las 4 con menor (baja)."""
    d = pd.read_csv(ROOT / "data" / "ravdess_descriptores.csv")
    med = d.groupby("emotion").rms_media.median()
    orden = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
    alta = set(med.sort_values().index[4:])
    grupo = np.array([1 if e in alta else 0 for e in orden])
    y = cargar().emocion.values
    pred = np.load(OUT / "oof" / f"{best}.npz")["pred"]
    err = pred != y
    misma = grupo[pred[err]] == grupo[y[err]]
    return {"alta": [ES[orden.index(e)] for e in orden if e in alta],
            "baja": [ES[orden.index(e)] for e in orden if e not in alta],
            "acc_activacion": float((grupo[pred] == grupo[y]).mean()),
            "errores_misma": float(misma.mean()), "n_errores": int(err.sum())}


def calibracion_fig():
    f = OUT / "calibracion_pocos_clips.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    r = d.groupby(["estadistico", "n", "fold"])[["acc", "acc_sin_normalizar"]].mean().groupby(["estadistico", "n"]).mean()
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    for j, (stat, et) in enumerate([("media", "restar la media"), ("z", "media y desviación")]):
        g = r.loc[stat]
        ax.plot(g.index, g.acc * 100, marker="o", ms=5, lw=2, color=[BLUE, ORANGE][j], label=f"normalizar: {et}")
    base = r.loc["media"].acc_sin_normalizar.mean() * 100
    ax.axhline(base, color=INK2, ls="--", lw=1)
    ax.text(60, base - 3, f"sin normalizar ({base:.1f} %)", fontsize=8.5, color=INK2, ha="right")
    ax.set_xscale("log", base=2); ax.set_xticks([2, 4, 8, 16, 30, 60], ["2", "4", "8", "16", "30", "60"])
    ax.set_xlabel("clips sin etiquetar del hablante nuevo"); ax.set_ylabel("accuracy (%)"); ax.set_ylim(15, 95)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    save(fig, "calibracion")
    return r


def pesos_fig():
    f = OUT / "pesos_capas.csv"
    if not f.exists():
        return
    d = pd.read_csv(f).query("regimen == 'transductiva'")
    g = d.groupby("capa").peso
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    ax.bar(g.mean().index, g.mean() * 100, yerr=g.std() * 100, color=BLUE, width=0.7,
           error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
    ax.axhline(100 / d.capa.nunique(), color=INK2, ls="--", lw=1)
    ax.set_xlabel("capa de WavLM Large"); ax.set_ylabel("peso aprendido (%)"); ax.grid(axis="x", visible=False)
    save(fig, "pesos_capas")


def hiper(r):
    """Hiperparámetros del clasificador elegido en un fold, en texto para la tabla."""
    if r.clasificador == "logreg":
        return f"$C={r.C:g}$"
    if r.clasificador == "svm":
        return f"$C={r.C:g}$, $\\gamma={r.gamma_x_d:g}/d$"
    return f"$h={int(r.oculta)}$, $\\alpha={r.alpha:g}$"


def macros(s, piv, rec, aucs, best, esc, h):
    pct = lambda v: f"{v*100:.1f}"
    L = ["% Generado por scripts/figuras_final.py -- no editar a mano"]
    clave = lambda m: "".join(w.capitalize() for w in m.replace("_", " ").split())
    filas = []
    for m, r in s.iterrows():
        k = clave(m)
        L += [rf"\newcommand{{\acc{k}}}{{{pct(r.acc)}}}", rf"\newcommand{{\sd{k}}}{{{pct(r.sd)}}}",
              rf"\newcommand{{\fone{k}}}{{{r.f1:.3f}}}", rf"\newcommand{{\gana{k}}}{{{int(r.gana_svm)}}}"]
        if not np.isnan(r.auc):
            L += [rf"\newcommand{{\auc{k}}}{{{r.auc:.3f}}}", rf"\newcommand{{\toptwo{k}}}{{{pct(r.top2)}}}"]
        if m in NOMBRES:
            filas.append((r.acc, f"{NOMBRES[m]} & {pct(r.acc)} $\\pm$ {pct(r.sd)} & {r.f1:.3f} & "
                                 f"{'--' if np.isnan(r.auc) else f'{r.auc:.3f}'} & "
                                 f"{'--' if np.isnan(r.top2) else pct(r.top2)} & "
                                 f"{'--' if m == 'svm_resumen' else f'{int(r.gana_svm)}/6'} \\\\"))
    L.append("\\newcommand{\\tablaModelos}{%\n" + "\n".join(f for _, f in sorted(filas, reverse=True)) + "\n}")
    L.append("\\newcommand{\\tablaRecall}{%\n" + "\n".join(
        f"{ES[c]} & {pct(rec['svm_resumen'][c]/100)} & {pct(rec[best][c]/100)} & {aucs[ES[c]]:.3f} \\\\"
        for c in range(8)) + "\n}")
    if len(esc):
        L.append("\\newcommand{\\tablaEscenarios}{%\n" + "\n".join(
            f"{r.familia} & {r.regimen} & {pct(r.acc)} $\\pm$ {pct(r.sd)} & {r.auc:.3f} \\\\" for r in esc.itertuples())
            + "\n}")
    el = pd.read_csv(OUT / "elecciones.csv")
    for reg, g in el.groupby("regimen"):
        L.append(f"\\newcommand{{\\tablaElecciones{clave(reg)}}}{{%\n" + "\n".join(
            f"{r.fold} & {'Large' if r.modelo_base == 'large' else 'Base+'} & "
            f"{r.pooling.replace('_', ', ').replace('mediadesv', 'media+desv.')} & {r.capa} & {r.clasificador} & "
            f"{hiper(r)} & {pct(r.cv)} \\\\" for r in g.itertuples()) + "\n}")
    # configuración a priori de la red (valores leídos del código) y su justificación
    from experimentos_red import EPOCAS, FIJO, LOTE, PACIENCIA
    razones = [
        ("Tasa de aprendizaje (pico OneCycle)", f"{FIJO['lr']:.0e}", "valor habitual con AdamW en redes conv/LSTM pequeñas; OneCycle la sube y la baja"),
        ("Weight decay (AdamW)", f"{FIJO['wd']:.0e}", "regularización fuerte: hay pocos hablantes y la CNN memorizaba"),
        ("Filtros conv. / unidades LSTM", f"{FIJO['filtros']} / {FIJO['oculta']}", "capacidad moderada para $\\approx$960 clips de entrenamiento por fold"),
        ("Dropout antes de la salida", f"{FIJO['drop']}", "valor estándar entre 0.2 y 0.5"),
        ("Time masking (máx. cuadros)", f"{FIJO['mascara']}", "16 cuadros $\\approx$ 370 ms, menos que una palabra (SpecAugment)"),
        ("Suavizado de etiquetas", f"{FIJO['suavizado']}", "evita confianza excesiva con clases parecidas"),
        ("Épocas / paciencia / lote", f"{EPOCAS} / {PACIENCIA} / {LOTE}", "el paro temprano con 4 actores de validación decide cuándo parar"),
    ]
    L.append("\\newcommand{\\tablaRedApriori}{%\n" + "\n".join(f"{a} & {v} & {j} \\\\" for a, v, j in razones) + "\n}")
    n_par = json.loads((OUT / "crnn_parametros.json").read_text())["fijo"] if (OUT / "crnn_parametros.json").exists() else 0
    L += [rf"\newcommand{{\nParamCrnn}}{{{n_par:,}}}".replace(",", "\\,"),
          rf"\newcommand{{\cnnTrainFinal}}{{{pct(h.acc_train.iloc[-1])}}}",
          rf"\newcommand{{\cnnValMax}}{{{pct(h.acc_val.max())}}}"]
    # ejemplos (scripts/ejemplos.py)
    ej = pd.read_csv(OUT / "ejemplos.csv").set_index("caso")
    for caso, pre in [("exito_normalizacion", "EjA"), ("exito_firma", "EjB"), ("mejora_valencia", "EjC"),
                      ("mejora_confiado", "EjD")]:
        r = ej.loc[caso]
        for campo, v in [("Archivo", r.filename), ("Actor", int(r.actor)), ("Genero", r.genero), ("Real", r.real),
                         ("Intensidad", r.intensidad), ("Base", r.pred_base), ("Sin", r.pred_sin),
                         ("Mejor", r.pred_mejor), ("PBase", pct(r.p_real_base)), ("PSin", pct(r.p_real_sin)),
                         ("PReal", pct(r.p_real_mejor)), ("PPred", pct(r.p_pred_mejor))]:
            L.append(rf"\newcommand{{\{pre}{campo}}}{{{v}}}")
    # Optuna (scripts/experimentos_red.py)
    fo = OUT / "crnn_optuna_elegidas.csv"
    if fo.exists():
        o = pd.read_csv(fo)
        L.append("\\newcommand{\\tablaOptuna}{%\n" + "\n".join(
            f"{r.fold} & {r.lr:.1e} & {r.wd:.1e} & {int(r.filtros)} & {int(r.oculta)} & {r.drop:.2f} & "
            f"{int(r.mascara)} & {r.suavizado:.1f} \\\\" for r in o.itertuples()) + "\n}")
    # identidad del hablante en los rasgos
    idt = identidad()
    for k, v in idt.items():
        if k != "capa":
            L.append(rf"\newcommand{{\id{clave(k)}}}{{{pct(v)}}}")
    L.append(rf"\newcommand{{\idCapa}}{{{idt['capa']}}}")
    # sugerencias implementadas
    act = activacion("seleccion_transductiva")
    L += [rf"\newcommand{{\actAlta}}{{{', '.join(act['alta'])}}}", rf"\newcommand{{\actBaja}}{{{', '.join(act['baja'])}}}",
          rf"\newcommand{{\accActivacion}}{{{pct(act['acc_activacion'])}}}",
          rf"\newcommand{{\errMismaActivacion}}{{{pct(act['errores_misma'])}}}",
          rf"\newcommand{{\nErrores}}{{{act['n_errores']}}}"]
    cal = calibracion_fig()
    if cal is not None:
        for (stat, n), r in cal.iterrows():
            L.append(rf"\newcommand{{\cal{'Media' if stat == 'media' else 'Z'}{ {2:'Dos',4:'Cuatro',8:'Ocho',16:'Dieciseis',30:'Treinta',60:'Sesenta'}[n]}}}{{{pct(r.acc)}}}")
        L.append(rf"\newcommand{{\calSin}}{{{pct(cal.loc['media'].acc_sin_normalizar.mean())}}}")
    pesos_fig()
    for reg in ["ninguna", "transductiva"]:       # capas ponderadas contra elegir una capa, fold a fold
        a_, b_ = f"capas_ponderadas_{reg}", f"seleccion_{reg}"
        if a_ in piv:
            L.append(rf"\newcommand{{\ganaCapasVsSel{clave(reg)}}}{{{int((piv[a_] > piv[b_]).sum())}}}")
    fe = OUT / "entre_corpus.csv"
    if fe.exists():
        e = pd.read_csv(fe)
        for r in e.itertuples():
            k = ("Ravdess" if r.evaluacion.startswith("RAVDESS") else "Savee") + ("Norm" if r.regimen == "transductiva" else "Sin")
            L += [rf"\newcommand{{\ec{k}Acc}}{{{pct(r.accuracy)}}}", rf"\newcommand{{\ec{k}Auc}}{{{r.auc_macro:.3f}}}",
                  rf"\newcommand{{\ec{k}Fone}}{{{r.f1_macro:.3f}}}", rf"\newcommand{{\ec{k}Sd}}{{{pct(r.sd)}}}"]
    (ROOT / "latex" / "resultados_final.tex").write_text("\n".join(L) + "\n")


def arquitecturas():
    """Capas, forma de salida y parámetros de la CNN de la referencia y de la Conv1D+BiLSTM, calculados con torch."""
    import sys
    import torch
    from torch import nn
    sys.path.insert(0, str(ROOT / "src"))
    from ser_model import ConvSER
    from experimentos_red import FIJO, N_CH, N_FR, red
    npar = lambda *ms: sum(p.numel() for m in ms for p in m.parameters())
    forma = lambda t: "$" + "\\times".join(str(d) for d in t.shape[1:]) + "$"
    torch.manual_seed(0)
    # CNN de la referencia con el ancho que eligió su búsqueda: un renglón por bloque Conv-ReLU-BN-MaxPool
    cnn = ConvSER(2376, len(ES), (64, 64, 32, 32, 16)).eval()
    x = torch.zeros(2, 1, 2376); f_cnn = [("Entrada (vector plano)", forma(x), 0)]
    bloques = []
    for m in cnn.features:
        if isinstance(m, nn.Conv1d):
            bloques.append([])
        bloques[-1].append(m)
    with torch.no_grad():
        for i, b in enumerate(bloques, 1):
            for m in b:
                x = m(x)
            c = b[0]
            f_cnn.append((f"Bloque {i}: Conv1D({c.out_channels}, $k={c.kernel_size[0]}$), ReLU, BN, MaxPool"
                          + (", Dropout" if any(isinstance(m, nn.Dropout) for m in b) else ""), forma(x), npar(*b)))
        h = list(cnn.head)
        x = h[0](x); f_cnn.append(("Aplanado", forma(x), 0))
        x = h[3](h[2](h[1](x))); f_cnn.append(("Densa 512, ReLU, BN", forma(x), npar(*h[1:4])))
        x = h[4](x); f_cnn.append(("Densa de salida (softmax)", forma(x), npar(h[4])))
    densa = npar(*h[1:4]) / npar(cnn)
    # Conv1D + BiLSTM con la configuración a priori
    r = red(FIJO).eval()
    x = torch.zeros(2, N_CH, N_FR); f_crnn = [("Entrada (22 canales $\\times$ 108 cuadros)", forma(x), 0)]
    conv = list(r.conv)
    with torch.no_grad():
        x = nn.Sequential(*conv[:4])(x)
        f_crnn.append((f"Conv1D({FIJO['filtros']}, $k=5$), BN, ReLU, Dropout 0.2", forma(x), npar(*conv[:4])))
        x = nn.Sequential(*conv[4:])(x)
        f_crnn.append((f"Conv1D({FIJO['filtros']}, $k=5$), BN, ReLU, MaxPool 2", forma(x), npar(*conv[4:])))
        o, _ = r.rnn(x.transpose(1, 2))
        f_crnn.append((f"BiLSTM ({FIJO['oculta']} por dirección)", forma(o), npar(r.rnn)))
        z = torch.cat([o.mean(1), o.amax(1)], 1)
        f_crnn.append(("Media y máximo en el tiempo", forma(z), 0))
        f_crnn.append((f"Dropout {FIJO['drop']}, lineal de salida (softmax)", forma(r.head(z)), npar(r.head)))
    return f_cnn, npar(cnn), densa, f_crnn, npar(r)



def apendice(res, piv):
    """Tablas del apéndice del reporte (se agregan a latex/resultados_final.tex)."""
    pct = lambda v: f"{v*100:.1f}"
    miles = lambda n: f"{n:,}".replace(",", "\\,")
    L = []
    fc, nc, densa, fr, nr = arquitecturas()
    tabla = lambda filas: "\n".join(f"{a} & {b} & {miles(c) if c else '--'} \\\\" for a, b, c in filas)
    L += ["\\newcommand{\\tablaArqCnn}{%\n" + tabla(fc) + "\n}", "\\newcommand{\\tablaArqCrnn}{%\n" + tabla(fr) + "\n}",
          rf"\newcommand{{\nParamCnn}}{{{miles(nc)}}}", rf"\newcommand{{\fracDensaCnn}}{{{densa*100:.0f}}}",
          rf"\newcommand{{\nParamCrnnTotal}}{{{miles(nr)}}}"]
    # exactitud por fold de los modelos principales
    por_fold = [("svm_resumen", "SVM, 289 descriptores"), ("svm_resumen_norm", "SVM, 289 descr. + norm."),
                ("crnn_fijo", "Conv1D+BiLSTM"), ("crnn_fijo_norm", "Conv1D+BiLSTM + norm."),
                ("seleccion_ninguna", "WavLM, selección"), ("seleccion_calibracion", "WavLM, selección, calibración"),
                ("seleccion_transductiva", "WavLM, selección + norm."),
                ("capas_ponderadas_transductiva", "WavLM, capas ponderadas + norm.")]
    L.append("\\newcommand{\\tablaPorFold}{%\n" + "\n".join(
        f"{n} & " + " & ".join(pct(piv.loc[k, m]) for k in range(1, 7)) + f" & {pct(piv[m].mean())} \\\\"
        for m, n in por_fold if m in piv) + "\n}")
    # etapa 1: cada familia (modelo x pooling) con regresión logística, en los tres regímenes
    s = res.groupby("modelo").accuracy.mean()
    regs = ["ninguna", "calibracion", "transductiva"]
    pool = {"todo_media": "todo el clip, media", "todo_mediadesv": "todo el clip, media+desv.",
            "voz_media": "solo voz, media", "voz_mediadesv": "solo voz, media+desv."}
    filas = []
    for b, nb in [("base", "Base+"), ("large", "Large")]:
        for p, np_ in pool.items():
            filas.append(f"{nb}, {np_} & " + " & ".join(pct(s[f'wavlm_{b}_{p}_logreg_{r}']) for r in regs) + " \\\\")
    filas.append("\\midrule")
    for m, n in [("wavlm_elegida_logreg", "Representación elegida + LogReg"),
                 ("wavlm_elegida_svm", "Representación elegida + SVM"),
                 ("wavlm_elegida_mlp", "Representación elegida + MLP"),
                 ("wavlm_ensamble_base_large", "Promedio Base+ y Large (LogReg)"),
                 ("seleccion", "\\textbf{Selección completa (etapas 1 y 2)}")]:
        filas.append(f"{n} & " + " & ".join(pct(s[f'{m}_{r}']) for r in regs) + " \\\\")
    L.append("\\newcommand{\\tablaFamilias}{%\n" + "\n".join(filas) + "\n}")
    # ablación de la red
    g = res.groupby("modelo").agg(acc=("accuracy", "mean"), sd=("accuracy", "std"), f1=("f1_macro", "mean"),
                                  auc=("auc_macro", "mean"))
    red_ = [("crnn_fijo", "sin", "sí", "a priori"), ("crnn_fijo_sin_aug", "sin", "no", "a priori"),
            ("crnn_fijo_norm", "transductiva", "sí", "a priori"), ("crnn_fijo_norm_sin_aug", "transductiva", "no", "a priori"),
            ("crnn_optuna_norm", "transductiva", "sí", "Optuna")]
    L.append("\\newcommand{\\tablaAblacionRed}{%\n" + "\n".join(
        f"{a} & {b} & {c} & {pct(g.loc[m, 'acc'])} $\\pm$ {pct(g.loc[m, 'sd'])} & {g.loc[m, 'f1']:.3f} & "
        f"{g.loc[m, 'auc']:.3f} \\\\" for m, a, b, c in red_) + "\n}")
    # pruebas de Optuna por fold
    filas = []
    for k in range(1, 7):
        f = OUT / f"crnn_optuna_pruebas_fold{k}.csv"
        if f.exists():
            t = pd.read_csv(f); comp = t[t.estado == "COMPLETE"]
            filas.append(f"{k} & {len(comp)} & {(t.estado == 'PRUNED').sum()} & {pct(t.valor.iloc[0])} & "
                         f"{pct(comp.valor.max())} & {pct(piv.loc[k, 'crnn_fijo_norm'])} & {pct(piv.loc[k, 'crnn_optuna_norm'])} \\\\")
    L.append("\\newcommand{\\tablaOptunaPruebas}{%\n" + "\n".join(filas) + "\n}")
    # calibración con pocos clips, completa
    f = OUT / "calibracion_pocos_clips.csv"
    if f.exists():
        d = pd.read_csv(f)
        r = d.groupby(["estadistico", "n", "fold"])[["acc", "acc_sin_normalizar"]].mean().groupby(["estadistico", "n"]).mean()
        sd = d.groupby(["estadistico", "n", "fold"]).acc.mean().groupby(["estadistico", "n"]).std()
        L.append("\\newcommand{\\tablaCalibracion}{%\n" + "\n".join(
            f"{n} & {pct(r.loc[('media', n), 'acc'])} $\\pm$ {pct(sd[('media', n)])} & "
            f"{pct(r.loc[('z', n), 'acc'])} $\\pm$ {pct(sd[('z', n)])} & {pct(r.loc[('media', n), 'acc_sin_normalizar'])} \\\\"
            for n in sorted(d.n.unique())) + "\n}")
    # capas ponderadas: elecciones por fold
    cp = res[res.modelo.str.startswith("capas_ponderadas")].copy()
    if len(cp):
        filas = []
        for k in range(1, 7):
            celdas = []
            for reg in ["ninguna", "transductiva"]:
                r = cp[(cp.modelo == f"capas_ponderadas_{reg}") & (cp.fold == k)].iloc[0]
                p = json.loads(r.params)
                celdas.append(f"{p['wd']:g} & {p['epocas']} & {pct(p['cv'])} & {pct(r.accuracy)}")
            filas.append(f"{k} & " + " & ".join(celdas) + " \\\\")
        L.append("\\newcommand{\\tablaCapasPonderadas}{%\n" + "\n".join(filas) + "\n}")
    # entre corpus, completa
    f = OUT / "entre_corpus.csv"
    if f.exists():
        e = pd.read_csv(f)
        L.append("\\newcommand{\\tablaEntreCorpus}{%\n" + "\n".join(
            f"{'sin normalizar' if r.regimen == 'ninguna' else 'transductiva'} & {r.evaluacion} & {pct(r.accuracy)} & "
            f"{r.f1_macro:.3f} & {r.auc_macro:.3f} & "
            + ("por fold" if np.isnan(r.capa) else f"capa {int(r.capa)}, $C={r.C:g}$") + " \\\\" for r in e.itertuples())
            + "\n}")
    return L


def main():
    res, s, piv = resultados()
    best = "seleccion_transductiva"
    h = curva_cnn(); escalera(s); comparacion(s); curvas_capas()
    rec = confusion_recall(best); aucs = roc(best); esc = escenarios()
    macros(s, piv, rec, aucs, best, esc, h)
    tex = ROOT / "latex" / "resultados_final.tex"
    tex.write_text(tex.read_text() + "% --- apéndice\n" + "\n".join(apendice(res, piv)) + "\n")
    print(s.sort_values("acc", ascending=False).round(3).to_string())
    print(esc.round(3).to_string())


if __name__ == "__main__":
    main()
