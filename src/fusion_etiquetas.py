"""Fusión de etiquetas a la taxonomía unificada de 7 emociones.

RAVDESS trae 8 categorías porque separa "calmado" de "neutral". Ningún otro
módulo del sistema (rostro, texto) tiene equivalente a "calmado", así que se
fusiona con "neutral" para dejar las 7 emociones comunes (Ekman + neutral).

La etiqueta de cada clip se deriva de su nombre de archivo RAVDESS (tercer
campo = código de emoción), no de un CSV externo. Este paso genera el
"dataset final": copia el audio ya preprocesado (mono, 16 kHz, normalizado y
con silencio recortado) a `dataset_final/` y escribe un índice `etiquetas.csv`
con la emoción ya fusionada de cada archivo. Así la fusión queda persistida y
no hay que recalcularla en cada experimento.
"""

import csv
import os
import shutil
from collections import Counter
from pathlib import Path

from . import config


def emocion_desde_nombre(nombre_archivo):
    """Devuelve la emoción (7 clases) a partir del nombre RAVDESS.

    Lanza ValueError si el nombre no sigue el patrón esperado o el código de
    emoción es desconocido.
    """
    base = os.path.basename(nombre_archivo)
    partes = base.replace(".wav", "").split("-")
    if len(partes) < 3:
        raise ValueError(f"Nombre RAVDESS inesperado: {base}")
    codigo = partes[2]
    if codigo not in config.MAPA_EMOCION_RAVDESS:
        raise ValueError(f"Código de emoción desconocido '{codigo}' en {base}")
    return config.MAPA_EMOCION_RAVDESS[codigo]


def fusionar_etiquetas(entrada=None, salida=None, csv_salida=None):
    """Construye el dataset final con etiquetas fusionadas.

    Copia el audio de `entrada` a `salida` (misma estructura por actor) y
    escribe el índice `csv_salida` con la emoción de 7 clases de cada archivo.
    Devuelve la lista de filas del índice.
    """
    entrada = Path(entrada or config.DATASET_TRIM_PATH)
    salida = Path(salida or config.DATASET_FINAL_PATH)
    csv_salida = Path(csv_salida or config.ETIQUETAS_FINAL_CSV)

    if not entrada.exists():
        raise FileNotFoundError(f"No existe el dataset de entrada: {entrada}")

    filas = []
    conteo_codigos = Counter()   # código RAVDESS crudo (para mostrar la fusión)

    for ruta_origen in sorted(_iter_wav(entrada)):
        rel = os.path.relpath(ruta_origen, entrada)
        partes_rel = Path(rel).parts
        actor = partes_rel[0] if len(partes_rel) > 1 else ""
        archivo = os.path.basename(rel)

        codigo = archivo.split("-")[2]
        conteo_codigos[codigo] += 1
        emocion = emocion_desde_nombre(archivo)

        ruta_destino = salida / rel
        os.makedirs(os.path.dirname(ruta_destino), exist_ok=True)
        shutil.copy2(ruta_origen, ruta_destino)

        filas.append({"actor": actor, "archivo": archivo, "emocion": emocion})

    _escribir_csv(csv_salida, filas)
    _imprimir_resumen(filas, conteo_codigos, salida, csv_salida)
    return filas


def _iter_wav(root):
    for raiz, _, archivos in os.walk(root):
        for archivo in archivos:
            if archivo.endswith(".wav"):
                yield os.path.join(raiz, archivo)


def _escribir_csv(ruta, filas):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["actor", "archivo", "emocion"])
        writer.writeheader()
        writer.writerows(filas)


def _imprimir_resumen(filas, conteo_codigos, salida, csv_salida):
    print("=== FUSIÓN DE ETIQUETAS (calmado → neutral) ===")
    print(f"Archivos procesados : {len(filas)}")
    print(f"Dataset final       : {salida}")
    print(f"Índice de etiquetas : {csv_salida}")

    neutral_orig = conteo_codigos.get("01", 0)
    calmado = conteo_codigos.get("02", 0)
    print("\n--- Fusión ---")
    print(f"  neutral (01)        : {neutral_orig}")
    print(f"  calmado (02)        : {calmado}")
    print(f"  neutral fusionado   : {neutral_orig + calmado}")

    print("\n--- Distribución final (7 emociones) ---")
    conteo = Counter(f["emocion"] for f in filas)
    for emocion in config.EMOCIONES_7:
        print(f"  {emocion:<10}: {conteo.get(emocion, 0)}")

    n_clases = len(conteo)
    assert n_clases == 7, f"⚠️ Se esperaban 7 clases, hay {n_clases}: {sorted(conteo)}"
    assert "calm" not in conteo and "calmado" not in conteo, \
        "⚠️ Quedó 'calmado' sin fusionar"
    print("\n✅ Dataset final con 7 emociones y 'calmado' fusionado en 'neutral'")
