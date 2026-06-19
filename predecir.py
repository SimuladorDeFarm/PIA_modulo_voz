"""Probar el modelo entrenado sobre uno o varios audios (SOLO inferencia).

Separado de main.py a propósito: main.py entrena, este script solo predice.

Uso:
    python predecir.py ruta/al/audio.wav
    python predecir.py dataset_final/Actor_01/03-01-04-01-01-01-01.wav
    python predecir.py audio1.wav audio2.wav        # varios a la vez
"""

import argparse
from pathlib import Path

from src.inferencia import NOMBRES_ES, Predictor


def parse_args():
    p = argparse.ArgumentParser(description="Predecir la emoción de un audio")
    p.add_argument("audios", nargs="+", help="Ruta(s) a archivo(s) .wav")
    p.add_argument("--checkpoint", default=None, help="Ruta del modelo entrenado")
    p.add_argument("--cpu", action="store_true", help="Forzar CPU")
    return p.parse_args()


def _imprimir(ruta, resultado):
    print(f"\n🎧 {ruta}")
    print(f"   → {resultado['emocion_es'].upper()} "
          f"(confianza {resultado['confianza'] * 100:.1f}%)")
    print("   Probabilidades por emoción:")
    for emocion, prob in resultado["ranking"]:
        barra = "█" * int(round(prob * 30))
        nombre = NOMBRES_ES.get(emocion, emocion)
        print(f"     {nombre:<10} {prob * 100:5.1f}%  {barra}")


def main():
    args = parse_args()
    device = "cpu" if args.cpu else None

    print("Cargando modelo (HuBERT + cabeza clasificadora)...")
    predictor = Predictor(ruta_checkpoint=args.checkpoint, device=device)
    meta = predictor.metadata
    if meta:
        print(f"Modelo del {meta.get('fecha', '?')} | "
              f"F1 macro test: {meta.get('metricas', {}).get('test', {}).get('f1_macro', '?')}")

    for ruta in args.audios:
        if not Path(ruta).exists():
            print(f"\n⚠️ No existe: {ruta}")
            continue
        _imprimir(ruta, predictor.predecir(ruta))


if __name__ == "__main__":
    main()
