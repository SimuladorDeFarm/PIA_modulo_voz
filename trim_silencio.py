"""Trim de silencio de inicio y fin de cada audio del dataset.

Toma el dataset actual ("RMS ajustado", mono + 16 kHz) y, para cada .wav,
recorta el silencio del inicio y del final del clip. Los silencios internos
(pausas dentro del habla) NO se tocan, porque pueden ser parte natural de la
prosodia. Los archivos de entrada no se modifican: la salida se escribe en una
carpeta nueva con la misma estructura por actor.

La detección de silencio es relativa al pico del propio clip: se mide la
energía (RMS) en ventanas y se descartan, por los extremos, las ventanas que
estén más de `top_db` por debajo del frame más fuerte. Como el dataset ya está
normalizado por RMS, el umbral es consistente entre archivos.
"""

import csv
import os
from pathlib import Path

import numpy as np
import soundfile as sf

from .src import config


def _rms_por_frame(data, frame_length, hop_length):
    """RMS de cada ventana del audio."""
    if len(data) < frame_length:
        # Clip más corto que una ventana: un único frame con todo el clip.
        return np.array([np.sqrt(np.mean(np.square(data)))]) if len(data) else np.array([0.0])

    n_frames = 1 + (len(data) - frame_length) // hop_length
    rms = np.empty(n_frames)
    for i in range(n_frames):
        inicio = i * hop_length
        frame = data[inicio:inicio + frame_length]
        rms[i] = np.sqrt(np.mean(np.square(frame)))
    return rms


def detectar_limites(data, frame_length, hop_length, top_db):
    """Devuelve (inicio, fin) en muestras del segmento con habla.

    Si el clip es todo silencio, devuelve el clip completo (no recorta nada).
    """
    if len(data) == 0:
        return 0, 0

    rms = _rms_por_frame(data, frame_length, hop_length)
    ref = rms.max()
    if ref <= 0:
        return 0, len(data)   # todo silencio: no recortar

    db = 20 * np.log10(np.maximum(rms, 1e-10) / ref)
    no_silencio = np.nonzero(db > -top_db)[0]
    if len(no_silencio) == 0:
        return 0, len(data)

    inicio_frame, fin_frame = no_silencio[0], no_silencio[-1]
    inicio_muestra = inicio_frame * hop_length
    fin_muestra = min(len(data), fin_frame * hop_length + frame_length)
    return int(inicio_muestra), int(fin_muestra)


def recortar_archivo(ruta_origen, ruta_destino):
    """Recorta un archivo y lo guarda. Devuelve métricas del recorte."""
    data, sr = sf.read(ruta_origen)
    if data.ndim > 1:                       # defensivo: el dataset ya es mono
        data = data.mean(axis=1)

    inicio, fin = detectar_limites(
        data, config.FRAME_LENGTH, config.HOP_LENGTH, config.TRIM_TOP_DB
    )
    data_trim = data[inicio:fin]

    os.makedirs(os.path.dirname(ruta_destino), exist_ok=True)
    sf.write(ruta_destino, data_trim, sr)

    return {
        "dur_original_s": len(data) / sr,
        "dur_final_s": len(data_trim) / sr,
        "recorte_inicio_s": inicio / sr,
        "recorte_fin_s": (len(data) - fin) / sr,
    }


def trim_dataset(entrada=None, salida=None, reporte=None):
    """Aplica el trim a todo el dataset y escribe el reporte CSV.

    Devuelve la lista de filas del reporte (una por archivo).
    """
    entrada = Path(entrada or config.DATASET_RMS_PATH)
    salida = Path(salida or config.DATASET_TRIM_PATH)
    reporte = Path(reporte or config.TRIM_REPORT_CSV)

    if not entrada.exists():
        raise FileNotFoundError(f"No existe el dataset de entrada: {entrada}")

    filas = []
    sospechosos = []

    for ruta_origen in sorted(_iter_wav(entrada)):
        rel = os.path.relpath(ruta_origen, entrada)
        ruta_destino = salida / rel
        m = recortar_archivo(ruta_origen, ruta_destino)

        actor = Path(rel).parts[0] if len(Path(rel).parts) > 1 else ""
        fila = {
            "actor": actor,
            "archivo": os.path.basename(rel),
            "dur_original_s": round(m["dur_original_s"], 4),
            "dur_final_s": round(m["dur_final_s"], 4),
            "recorte_inicio_s": round(m["recorte_inicio_s"], 4),
            "recorte_fin_s": round(m["recorte_fin_s"], 4),
        }
        filas.append(fila)
        if m["dur_final_s"] < config.MIN_DURACION_S:
            sospechosos.append(fila)

    _escribir_reporte(reporte, filas)
    _imprimir_resumen(filas, sospechosos, salida, reporte)
    return filas


def _iter_wav(root):
    for raiz, _, archivos in os.walk(root):
        for archivo in archivos:
            if archivo.endswith(".wav"):
                yield os.path.join(raiz, archivo)


def _escribir_reporte(ruta, filas):
    if not filas:
        return
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    campos = ["actor", "archivo", "dur_original_s", "dur_final_s",
              "recorte_inicio_s", "recorte_fin_s"]
    with open(ruta, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=campos)
        writer.writeheader()
        writer.writerows(filas)


def _imprimir_resumen(filas, sospechosos, salida, reporte):
    if not filas:
        print("No se encontraron archivos .wav para procesar.")
        return

    recorte_total = sum(f["recorte_inicio_s"] + f["recorte_fin_s"] for f in filas)
    print("=== TRIM DE SILENCIO ===")
    print(f"Archivos procesados   : {len(filas)}")
    print(f"Salida                : {salida}")
    print(f"Reporte               : {reporte}")
    print(f"Recorte total         : {recorte_total:.2f} s")
    print(f"Recorte promedio/clip : {recorte_total / len(filas):.3f} s")

    if sospechosos:
        print(f"\n⚠️ {len(sospechosos)} clip(s) quedaron bajo "
              f"{config.MIN_DURACION_S}s tras el trim (revisar):")
        for f in sospechosos:
            print(f"  {f['actor']}/{f['archivo']} → {f['dur_final_s']}s")
    else:
        print(f"\n✅ Ningún clip quedó bajo {config.MIN_DURACION_S}s tras el trim")
