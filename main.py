"""Punto de entrada único del Módulo de Voz — selector de pasos del pipeline.

Funciona como las celdas de un notebook de Colab, pero por parámetros: se elige
con pinzas qué paso(s) ejecutar, o se corre el pipeline completo con `--full`.
Los pasos se ejecutan SIEMPRE en el orden correcto, sin importar el orden en que
se pasen los flags:

    trim → fusión → (HuBERT) → embeddings → entrenar → test

Cada paso carga por su cuenta lo que necesita (el dataset de su carpeta de
entrada, HuBERT, los embeddings cacheados, el split por actor…), así que esas
cosas "que siempre se hacen" no necesitan un flag aparte: van implícitas en el
paso que las requiere.

Pasos y su efecto:
  -s / --trim        Recorta silencio inicio/fin   dataset_rms   → dataset_trim/
  -f / --fusion      Fusiona etiquetas a 7 clases  dataset_trim  → dataset_final/ (+ etiquetas.csv)
  -H / --hubert      Carga y verifica HuBERT congelado (chequeo de sanidad)
  -e / --embeddings  Extrae embeddings con HuBERT   dataset_final → embeddings/embeddings.npz
  -r / --train       Entrena la cabeza clasificadora y guarda el mejor checkpoint
  -t / --test        Evalúa el checkpoint guardado en el split de prueba (métricas)
  -a / --full        Atajo: ejecuta trim + fusión + embeddings + train + test
  -z / --forzar      Recalcula los embeddings aunque ya estén en caché

Uso:
    python main.py --full              # primera vez: corre todo el pipeline
    python main.py -e -r               # solo extraer embeddings y entrenar
    python main.py --test              # solo medir el rendimiento del modelo
    python main.py -h                  # ayuda (lista de pasos)
"""

import argparse


def construir_parser():
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Módulo de Voz: selector de pasos del pipeline. Elige qué "
                    "ejecutar con los flags de abajo, o usa --full para correr "
                    "todo. Sin flags, muestra esta ayuda.",
        epilog="Los pasos siempre se ejecutan en orden: "
               "trim → fusión → embeddings → entrenar → test. "
               "Ejemplos: 'python main.py --full' (todo), "
               "'python main.py -e -r' (embeddings + entrenar), "
               "'python main.py -t' (solo test).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-s", "--trim", action="store_true",
                        help="Recorta el silencio de inicio/fin (dataset_rms → dataset_trim).")
    parser.add_argument("-f", "--fusion", action="store_true",
                        help="Fusiona etiquetas a 7 clases, calmado→neutral "
                             "(dataset_trim → dataset_final).")
    parser.add_argument("-H", "--hubert", action="store_true",
                        help="Carga y verifica HuBERT congelado (chequeo de sanidad).")
    parser.add_argument("-e", "--embeddings", action="store_true",
                        help="Extrae los embeddings con HuBERT (dataset_final → embeddings.npz).")
    parser.add_argument("-r", "--train", action="store_true",
                        help="Entrena la cabeza clasificadora y guarda el mejor checkpoint.")
    parser.add_argument("-t", "--test", action="store_true",
                        help="Evalúa el checkpoint guardado en el split de prueba (métricas).")
    parser.add_argument("-a", "--full", action="store_true",
                        help="Ejecuta el pipeline completo: trim + fusión + embeddings + train + test.")
    parser.add_argument("-z", "--forzar", action="store_true",
                        help="Recalcula los embeddings aunque ya existan en caché.")
    return parser


def main():
    parser = construir_parser()
    args = parser.parse_args()

    if args.full:
        args.trim = args.fusion = args.embeddings = args.train = args.test = True

    # Sin ningún paso seleccionado: mostrar la ayuda (lista de pasos) y salir.
    if not any([args.trim, args.fusion, args.hubert, args.embeddings,
                args.train, args.test]):
        parser.print_help()
        return

    # Los imports son perezosos a propósito: así correr solo --trim no carga
    # torch/transformers, y mostrar la ayuda no carga nada pesado.
    if args.trim:
        from src.trim_silencio import trim_dataset
        trim_dataset()

    if args.fusion:
        from src.fusion_etiquetas import fusionar_etiquetas
        fusionar_etiquetas()

    # HuBERT se carga una sola vez si lo pide el chequeo (-H) o los embeddings.
    # En --full no se pide -H, así que solo lo carga el paso de embeddings.
    modelo_hubert = dispositivo = None
    if args.hubert or args.embeddings:
        from src.modelo import cargar_hubert
        modelo_hubert, dispositivo = cargar_hubert()

    if args.embeddings:
        from src.embeddings import extraer_embeddings
        extraer_embeddings(modelo_hubert, dispositivo, forzar=args.forzar)

    if args.train:
        from src.entrenamiento import entrenar
        entrenar()

    if args.test:
        from src.entrenamiento import evaluar_test
        evaluar_test()


if __name__ == "__main__":
    main()
