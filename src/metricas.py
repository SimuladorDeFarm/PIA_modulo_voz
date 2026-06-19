"""Métricas de clasificación (sin dependencias externas).

Se calculan a mano sobre numpy para no añadir scikit-learn: accuracy, F1 por
clase y F1 macro (promedio simple de los F1 por clase, que penaliza el mal
desempeño en las clases minoritarias) y la matriz de confusión.
"""

import numpy as np


def f1_por_clase(y_true, y_pred, num_clases):
    """Devuelve un array con el F1 de cada clase (0..num_clases-1)."""
    f1 = np.zeros(num_clases, dtype=np.float64)
    for c in range(num_clases):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1[c] = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return f1


def f1_macro(y_true, y_pred, num_clases):
    """F1 macro = promedio de los F1 por clase."""
    return float(np.mean(f1_por_clase(y_true, y_pred, num_clases)))


def accuracy(y_true, y_pred):
    return float(np.mean(y_true == y_pred))


def matriz_confusion(y_true, y_pred, num_clases):
    """Matriz [real, predicho]."""
    m = np.zeros((num_clases, num_clases), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[t, p] += 1
    return m


def reporte(y_true, y_pred, nombres_clase):
    """Imprime F1 por clase, F1 macro, accuracy y la matriz de confusión."""
    num = len(nombres_clase)
    f1s = f1_por_clase(y_true, y_pred, num)

    print(f"{'clase':<10}{'F1':>8}{'soporte':>10}")
    for c, nombre in enumerate(nombres_clase):
        soporte = int(np.sum(y_true == c))
        print(f"{nombre:<10}{f1s[c]:>8.3f}{soporte:>10}")
    print(f"{'-' * 28}")
    print(f"{'accuracy':<10}{accuracy(y_true, y_pred):>8.3f}")
    print(f"{'F1 macro':<10}{float(np.mean(f1s)):>8.3f}")

    print("\nMatriz de confusión (filas=real, columnas=predicho):")
    m = matriz_confusion(y_true, y_pred, num)
    encabezado = "".join(f"{n[:4]:>6}" for n in nombres_clase)
    print(f"{'':<10}{encabezado}")
    for c, nombre in enumerate(nombres_clase):
        fila = "".join(f"{v:>6}" for v in m[c])
        print(f"{nombre:<10}{fila}")
