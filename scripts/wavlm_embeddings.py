"""Embeddings congelados de WavLM (Base+ y Large) por clip y por capa.

Modelos (ninguno vio RAVDESS ni fue ajustado para emociones; se excluyen a propósito checkpoints como
emotion2vec+ o los "*-ravdess" del Hub, que serían fuga de datos):
  - microsoft/wavlm-base-plus : 12 capas transformer, 768 dims, 94 mil horas de habla en inglés.
  - microsoft/wavlm-large     : 24 capas transformer, 1024 dims, mismos datos de preentrenamiento.

Por cada clip (completo, 16 kHz, mono) y cada capa (incluida la salida convolucional, capa 0) se guardan:
  todo_media, todo_desv : media y desviación en el tiempo sobre todos los cuadros (20 ms).
  voz_media,  voz_desv  : lo mismo, pero solo sobre cuadros con voz. La máscara sale de
                           librosa.effects.split(top_db=30), el mismo umbral del EDA, donde ~50 % del
                           clip resultó ser silencio. No usa etiquetas.
Salida: data/cache/wavlm_<base|large>.npz en float16, forma (1440, capas, dims) por variante.

Uso: .venv/bin/python scripts/wavlm_embeddings.py base|large
"""
import sys
import time
import warnings

import numpy as np

from comun import CACHE, cargar

MODELOS = {"base": "microsoft/wavlm-base-plus", "large": "microsoft/wavlm-large"}
HOP, WIN = 320, 400   # salto y ventana efectivos de la parte convolucional de WavLM a 16 kHz


def mascara_voz(y, n_cuadros):
    import librosa
    voz = np.zeros(len(y), bool)
    for a, b in librosa.effects.split(y, top_db=30):
        voz[a:b] = True
    centros = np.minimum(np.arange(n_cuadros) * HOP + WIN // 2, len(y) - 1)
    m = voz[centros]
    return m if m.sum() >= 5 else np.ones(n_cuadros, bool)


def main():
    import librosa
    import torch
    from transformers import AutoFeatureExtractor, WavLMModel
    from ravdess_data import ensure_audio, load_metadata
    warnings.filterwarnings("ignore")
    cual = sys.argv[1]
    torch.set_num_threads(16)
    meta = cargar()
    df = ensure_audio(load_metadata().sort_values("filename").reset_index(drop=True), workers=4)
    assert list(df.filename) == list(meta.filename)
    fe = AutoFeatureExtractor.from_pretrained(MODELOS[cual])
    model = WavLMModel.from_pretrained(MODELOS[cual]).eval()
    L, D = model.config.num_hidden_layers + 1, model.config.hidden_size
    out = {k: np.zeros((len(df), L, D), np.float16) for k in ("todo_media", "todo_desv", "voz_media", "voz_desv")}
    frac_voz = np.zeros(len(df), np.float32)
    t0 = time.time()
    with torch.inference_mode():
        for i, p in enumerate(df.path):
            y, _ = librosa.load(p, sr=16000, mono=True)
            hs = torch.stack(model(**fe(y, sampling_rate=16000, return_tensors="pt"),
                                   output_hidden_states=True).hidden_states)[:, 0]   # (L, T, D)
            m = torch.from_numpy(mascara_voz(y, hs.shape[1]))
            frac_voz[i] = m.float().mean()
            out["todo_media"][i], out["todo_desv"][i] = hs.mean(1).numpy(), hs.std(1).numpy()
            out["voz_media"][i], out["voz_desv"][i] = hs[:, m].mean(1).numpy(), hs[:, m].std(1).numpy()
            if i % 200 == 0:
                print(f"  {i}/{len(df)} ({time.time()-t0:.0f}s)", flush=True)
    np.savez(CACHE / f"wavlm_{cual}.npz", filename=meta.filename.values, frac_voz=frac_voz, **out)
    print(f"wavlm_{cual}: {L} capas x {D} dims en {time.time()-t0:.0f}s; fracción con voz media {frac_voz.mean():.2f}")


if __name__ == "__main__":
    main()
