"""Carga de embeddings y split por actor (en memoria).

Los embeddings ya están en caché (`embeddings.npz`). Aquí se cargan y se
reparten en train / val / test **por actor**: un actor entero cae en un solo
split, para que el modelo no vea la misma voz en entrenamiento y evaluación
(evita el data leakage descrito en la sección 5.2 de CLAUDE.md). El reparto se
estratifica por género (actores impares = hombres, pares = mujeres en RAVDESS)
para mantener el balance 12 H / 12 M, y usa una semilla fija para ser
reproducible.

El split no se persiste a disco: se hace en memoria en cada ejecución a partir
de la misma semilla, así que siempre da el mismo resultado.
"""

import numpy as np

from . import config


def cargar_embeddings(ruta=None):
    """Carga el .npz de embeddings. Devuelve (X, actores, emociones, archivos)."""
    ruta = ruta or config.EMBEDDINGS_FILE
    if not ruta.exists():
        raise FileNotFoundError(
            f"No existe la caché de embeddings: {ruta}. "
            "Genera los embeddings antes de entrenar (paso de extracción).")
    datos = np.load(ruta, allow_pickle=True)
    return datos["X"], datos["actor"], datos["emocion"], datos["archivo"]


def _num_actor(nombre):
    """'Actor_07' → 7."""
    return int(str(nombre).split("_")[1])


def split_por_actor(actores, seed=None):
    """Reparte los actores únicos en (train, val, test) estratificado por género.

    Devuelve tres conjuntos (sets) de nombres de actor.
    """
    seed = config.SEED if seed is None else seed
    rng = np.random.default_rng(seed)
    unicos = sorted(set(actores), key=_num_actor)

    hombres = [a for a in unicos if _num_actor(a) % 2 == 1]
    mujeres = [a for a in unicos if _num_actor(a) % 2 == 0]

    def repartir(grupo):
        g = list(grupo)
        rng.shuffle(g)
        n = len(g)
        n_test = round(n * config.TEST_FRAC)
        n_val = round(n * config.VAL_FRAC)
        test = g[:n_test]
        val = g[n_test:n_test + n_val]
        train = g[n_test + n_val:]
        return train, val, test

    th, vh, sh = repartir(hombres)
    tm, vm, sm = repartir(mujeres)
    return set(th + tm), set(vh + vm), set(sh + sm)


def preparar_splits(ruta=None, seed=None):
    """Carga embeddings, hace el split por actor y codifica las etiquetas.

    Devuelve un dict con, por cada split, (X, y) en numpy, más metadatos útiles
    (actores de cada split y el mapeo clase→índice).
    """
    X, actores, emociones, _ = cargar_embeddings(ruta)
    train_a, val_a, test_a = split_por_actor(actores, seed)

    # Sin solapamiento de actores entre splits.
    assert not (train_a & val_a) and not (train_a & test_a) and not (val_a & test_a), \
        "⚠️ Hay actores compartidos entre splits (data leakage)"

    clase_a_idx = {emocion: i for i, emocion in enumerate(config.EMOCIONES_7)}
    y = np.array([clase_a_idx[e] for e in emociones], dtype=np.int64)

    def subset(conjunto_actores):
        mask = np.array([a in conjunto_actores for a in actores])
        return X[mask].astype(np.float32), y[mask]

    Xtr, ytr = subset(train_a)
    Xva, yva = subset(val_a)
    Xte, yte = subset(test_a)

    return {
        "train": (Xtr, ytr),
        "val": (Xva, yva),
        "test": (Xte, yte),
        "actores": {"train": sorted(train_a, key=_num_actor),
                    "val": sorted(val_a, key=_num_actor),
                    "test": sorted(test_a, key=_num_actor)},
        "clase_a_idx": clase_a_idx,
    }
