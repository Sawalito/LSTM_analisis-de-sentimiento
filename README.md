# Reconocimiento de emociones en la voz — RAVDESS

EDA y modelo de clasificación de emociones sobre el subconjunto de **habla** de RAVDESS
(1440 clips, 24 actores, 8 emociones), con los datos alojados en **Supabase**.

**Autores:** Saúl Ubaldo Rojas Vázquez, Karols Cisneros y Mónica.

## Entrega final (rama `entrega-final`)

- [Presentación final (PDF)](latex/presentacion_final.pdf) · [Reporte final (PDF)](latex/reporte_final.pdf)
- Protocolo: 6 folds de 4 actores (hablantes no vistos); toda elección de modelo, capa, pooling,
  clasificador e hiperparámetros se hace con validación interna por actor (`scripts/comun.py`).

| Procedimiento (6 folds por actor) | Accuracy | F1 macro | AUC macro |
|---|---|---|---|
| WavLM congelado, selección anidada, normalización por hablante (60 clips sin etiquetas) | 88.4 ± 5.1 % | 0.879 | 0.987 |
| WavLM congelado, selección anidada, sin normalizar (clip aislado de una persona nueva) | 82.8 ± 6.2 % | 0.822 | 0.979 |
| Ídem, calibrando con 2 clips neutrales (mismos 1392 clips; sin normalizar da 83.0 %) | 80.5 ± 6.7 % | — | 0.970 |
| SVM sobre 289 descriptores (base) | 51.6 ± 6.2 % | 0.500 | 0.864 |
| CNN Conv1D de la referencia (vector plano) | 39.2 ± 4.3 % | 0.377 | — |

Sugerencias implementadas (mismos 6 folds por actor):

- **Calibración con pocos clips** (`calibracion_pocos_clips.py`): normalizando al hablante nuevo con n clips sin
  etiquetar (restando la media), 70.9 % con 2, 83.7 % con 8, 86.0 % con 16 y 87.7 % con 60, contra 82.8 % sin
  normalizar.
- **Capas ponderadas** (`capas_ponderadas.py`): 89.0 % con normalización y 83.4 % sin ella; empata con elegir
  una capa (gana en 2 y 4 de 6 folds).
- **Otro corpus sin reentrenar** (`entre_corpus.py`, SAVEE, 7 clases): 50.0 % (AUC 0.869) frente a 84.9 % dentro
  de RAVDESS; lo aprendido depende del corpus.
- **Activación contra valencia**: el nivel de activación se acierta en el 96.0 % de los clips; 2 de cada 3
  errores quedan dentro del mismo nivel de activación.

Orden de ejecución (requiere `.env` con `SUPABASE_URL` y `SUPABASE_KEY`):

```bash
.venv/bin/python -c "import sys; sys.path[:0]=['scripts','src']; from tune_hyperparams import extract; from ravdess_data import *; extract(ensure_audio(load_metadata().sort_values('filename').reset_index(drop=True)))"
.venv/bin/python scripts/modelos_clasicos.py
.venv/bin/python scripts/wavlm_embeddings.py base && .venv/bin/python scripts/wavlm_embeddings.py large
.venv/bin/python scripts/wavlm_clasificadores.py
.venv/bin/python scripts/experimentos_red.py
.venv/bin/python scripts/calibracion_pocos_clips.py && .venv/bin/python scripts/capas_ponderadas.py
.venv/bin/python scripts/entre_corpus.py extraer && .venv/bin/python scripts/entre_corpus.py evaluar   # descarga SAVEE con kagglehub
.venv/bin/python scripts/ejemplos.py && .venv/bin/python scripts/figuras_final.py
cd latex && latexmk -pdf presentacion_final.tex reporte_final.tex
```

## Documentos

- [Reporte del análisis exploratorio (PDF)](latex/reporte.pdf)
- [Presentación (PDF)](latex/presentacion.pdf)
- Fuentes LaTeX en `latex/` y paquete listo para Overleaf en `overleaf_ravdess_eda.zip`

## Datos en Supabase (proyecto `ser-voz-emocional`)

| Recurso | Contenido |
|---|---|
| Bucket `ravdess-audio` (público, solo lectura) | 1440 WAV en `Actor_XX/<archivo>.wav` |
| Tabla `public.ravdess_clips` (RLS, solo lectura) | Metadatos por clip: actor, género, emoción, intensidad, frase, repetición, duración… |

Desde Python:

```python
import sys; sys.path.insert(0, "src")
from ravdess_data import load_metadata, ensure_audio
df = load_metadata()        # tabla completa desde Supabase
df = ensure_audio(df)       # descarga los WAV a ~/.cache/ravdess_supabase (borrable)
```

Las credenciales no están en el repositorio. Pídelas a los autores y defínelas como variables de entorno
`SUPABASE_URL` y `SUPABASE_KEY` (o en un archivo local `.env`, que está ignorado por git).

## Estructura

```
src/ravdess_data.py            acceso a Supabase (metadatos + audio bajo demanda)
src/features.py                descriptores acústicos para el EDA
src/ser_model.py               features, aumentación y red Conv1D (estilo notebook de referencia)
notebooks/01_eda.ipynb         análisis exploratorio (genera figuras y cifras para LaTeX)
notebooks/02_modelo.ipynb      entrenamiento y evaluación del modelo (local, CPU)
notebooks/02_modelo_kaggle.ipynb  misma versión, autocontenida para Kaggle con GPU
scripts/download_ravdess.py    descarga solo el audio de habla desde Kaggle (el dataset completo pesa ~24 GB)
scripts/upload_to_supabase.py  carga inicial a Supabase (ya ejecutada)
scripts/build_*_notebook.py    generan los notebooks (build_kaggle_notebook.py incrusta src/)
latex/                         reporte.tex y presentacion.tex (Overleaf)
overleaf_ravdess_eda.zip       el proyecto LaTeX listo para subir a Overleaf
resultados_modelo/             métricas y matrices de confusión del modelo
models/                        pesos entrenados (PyTorch)
data/                          descriptores acústicos por clip (CSV) y cifras del EDA (JSON)
```

## Reproducir

```bash
uv venv .venv && uv pip install -r requirements.txt   # torch: --index-url https://download.pytorch.org/whl/cpu
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_eda.ipynb     # actualiza latex/figures y latex/resultados_eda.tex
jupyter nbconvert --to notebook --execute --inplace 02_modelo.ipynb
```

## Resultados preliminares del modelo (CPU, red a 1/4 de ancho)

| Protocolo | Accuracy | F1 macro |
|---|---|---|
| A — actores no vistos (21–24 en prueba) | 34.2 % | 0.30 |
| B — división aleatoria por clip | 63.9 % | 0.64 |

Pendiente: entrenamiento en Kaggle con GPU y el ancho original de la referencia.

## Entrenar en Kaggle

1. *File → Import Notebook* → `notebooks/02_modelo_kaggle.ipynb`.
2. *Settings → Accelerator*: GPU (T4 o P100).
3. Datos: *Add Input* → `orvile/ravdess-dataset` (sin internet), **o** *Settings → Internet* **On** y los secretos
   `SUPABASE_URL` y `SUPABASE_KEY` en *Add-ons → Secrets* para leer de Supabase.
4. *Run All*. Resultados en la pestaña *Output*: `resultados_modelo/`, `models/` y `resultados_modelo_kaggle.zip`.

Con GPU usa el ancho original de la referencia (512-512-256-256-128).

## Overleaf

Subir `overleaf_ravdess_eda.zip` (New Project → Upload Project). Compilador: pdfLaTeX.
Ambos documentos quedan en el mismo proyecto (`reporte.tex` y `presentacion.tex` en la raíz);
se alterna entre ellos con *Menu → Main document*. Las cifras del texto vienen de
`latex/resultados_eda.tex`, generado por el notebook de EDA.

## Licencia de los datos

RAVDESS — Livingstone & Russo (2018), PLoS ONE 13(5): e0196391. CC BY-NC-SA 4.0 (uso no comercial).
# LSTM_analisis-de-sentimiento

## Búsqueda de hiperparámetros (validación cruzada anidada por actor)

`scripts/tune_hyperparams.py` lee los datos de Supabase y evalúa con 6 folds de 4 actores consecutivos
(1–4, …, 21–24). Los hiperparámetros se eligen solo con los actores de entrenamiento de cada fold.
Estos folds pueden no coincidir con los de E2/E3, así que la comparación válida es contra `logreg_plano`.

| Modelo | Accuracy (media ± desv.) | F1 macro |
|---|---|---|
| SVM-RBF sobre descriptores por clip (289) | 51.6 ± 6.2 % | 0.500 |
| LogReg sobre descriptores por clip | 51.1 ± 5.8 % | 0.487 |
| SVM sobre vector plano + PCA | 48.4 ± 3.3 % | 0.473 |
| LogReg sobre vector plano (baseline) | 45.1 ± 3.0 % | 0.431 |
| CNN 64-64-32-32-16, 2 configs, ≤15 épocas (~30 min CPU) | 39.2 ± 4.3 % | 0.377 |

La CNN llega a 100 % en entrenamiento hacia la época 11 mientras la validación se queda en ~41 %:
sobreajusta, así que más épocas no la mejoran.

Modelos: `models/svm_resumen.joblib` (final, 1440 clips; descriptores con `ser_model.summary_features`)
y `models/cnn_tuned_folds.pt` (mejor CNN de cada fold con su escalador). Detalle en `resultados_tuning/`.

```bash
.venv/bin/python scripts/tune_hyperparams.py                                   # modelos clásicos
.venv/bin/python scripts/tune_hyperparams.py --cnn 2 --small --epochs 15 --budget-min 55   # + CNN
```
