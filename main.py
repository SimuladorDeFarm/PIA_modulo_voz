"""Punto de entrada único del Módulo de Voz.

Siempre se ejecuta este archivo. Paso actual: entrenar la cabeza clasificadora
sobre los embeddings cacheados (split por actor en memoria, semilla fija) y
guardar el mejor checkpoint según F1 macro en validación.

Pasos previos del pipeline, ya ejecutados y persistidos en disco (sus scripts
siguen en `src/` por si hay que reejecutarlos, pero no corren por defecto):
  - Trim de silencio          → `src/trim_silencio.py`   (resultado: dataset_trim/)
  - Fusión de etiquetas (7)   → `src/fusion_etiquetas.py`(resultado: dataset_final/)
  - Carga de HuBERT (congelado)→ `src/modelo.py`
  - Extracción de embeddings  → `src/embeddings.py`       (resultado: embeddings/embeddings.npz)

Uso:
    python main.py
"""

from src.entrenamiento import entrenar


def main():
    entrenar()


if __name__ == "__main__":
    main()
