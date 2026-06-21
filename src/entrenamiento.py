"""Entrenamiento de la cabeza clasificadora sobre los embeddings.

Loop estándar: forward → loss → backward → update, con mini-batches sobre el
split de train. Al final de cada época se evalúa en validación y se guarda el
mejor checkpoint según F1 macro (la métrica que mejor refleja el desempeño con
clases algo desbalanceadas, ver sección 5.2 de CLAUDE.md). Al terminar, se
recarga el mejor modelo y se reporta su desempeño en el split de prueba.

HuBERT no interviene aquí: se entrena solo la cabeza sobre embeddings cacheados.
"""

import json
from datetime import date

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from . import config
from .clasificador import CabezaEmocion
from .datos import preparar_splits
from .metricas import accuracy, f1_macro, f1_por_clase, matriz_confusion, reporte


def fijar_semilla(seed=None):
    seed = config.SEED if seed is None else seed
    np.random.seed(seed)
    torch.manual_seed(seed)


def _tensores(split):
    X, y = split
    return torch.from_numpy(X), torch.from_numpy(y)


@torch.no_grad()
def evaluar(modelo, X, y, criterio, dispositivo):
    """Evalúa en un split completo. Devuelve (loss, acc, f1_macro, predicciones)."""
    modelo.eval()
    logits = modelo(X.to(dispositivo))
    loss = criterio(logits, y.to(dispositivo)).item()
    pred = logits.argmax(dim=1).cpu().numpy()
    y_np = y.numpy()
    return loss, accuracy(y_np, pred), f1_macro(y_np, pred, config.NUM_CLASSES), pred


def entrenar(ruta_embeddings=None, salida_checkpoint=None):
    """Entrena la cabeza clasificadora y guarda el mejor checkpoint."""
    fijar_semilla()
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    salida_checkpoint = salida_checkpoint or config.CHECKPOINT_FILE

    datos = preparar_splits(ruta_embeddings)
    Xtr, ytr = _tensores(datos["train"])
    Xva, yva = _tensores(datos["val"])
    Xte, yte = _tensores(datos["test"])

    print("=== ENTRENAMIENTO DE LA CABEZA CLASIFICADORA ===")
    print(f"Dispositivo : {dispositivo}")
    print(f"Train : {len(ytr):4d} clips | actores: {datos['actores']['train']}")
    print(f"Val   : {len(yva):4d} clips | actores: {datos['actores']['val']}")
    print(f"Test  : {len(yte):4d} clips | actores: {datos['actores']['test']}\n")

    g = torch.Generator().manual_seed(config.SEED)
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=config.BATCH_SIZE,
                        shuffle=True, generator=g)

    modelo = CabezaEmocion().to(dispositivo)
    criterio = nn.CrossEntropyLoss()
    optimizador = torch.optim.Adam(modelo.parameters(), lr=config.LEARNING_RATE,
                                   weight_decay=config.WEIGHT_DECAY)

    mejor_f1 = -1.0
    mejor_epoca = -1

    for epoca in range(1, config.EPOCHS + 1):
        modelo.train()
        perdida_acum = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(dispositivo), yb.to(dispositivo)
            optimizador.zero_grad()
            loss = criterio(modelo(xb), yb)
            loss.backward()
            optimizador.step()
            perdida_acum += loss.item() * len(xb)
        perdida_train = perdida_acum / len(ytr)

        val_loss, val_acc, val_f1, _ = evaluar(modelo, Xva, yva, criterio, dispositivo)

        marca = ""
        if val_f1 > mejor_f1:
            mejor_f1, mejor_epoca = val_f1, epoca
            _guardar_checkpoint(modelo, datos, val_f1, epoca, salida_checkpoint)
            marca = "  ← mejor (checkpoint guardado)"

        if epoca % 5 == 0 or epoca == 1 or marca:
            print(f"Época {epoca:3d} | train_loss {perdida_train:.4f} | "
                  f"val_loss {val_loss:.4f} | val_acc {val_acc:.3f} | "
                  f"val_F1 {val_f1:.3f}{marca}")

    print(f"\nMejor F1 macro en validación: {mejor_f1:.3f} (época {mejor_epoca})")
    print(f"Checkpoint: {salida_checkpoint}")

    _evaluar_test(modelo, datos, Xte, yte, criterio, dispositivo, salida_checkpoint)
    return salida_checkpoint


def evaluar_test(ruta_embeddings=None, ruta_checkpoint=None):
    """Mide el rendimiento de un modelo YA entrenado sobre el split de prueba.

    No reentrena: carga la cabeza clasificadora desde el checkpoint guardado y la
    evalúa sobre el split de test (reconstruido con la misma semilla, así que es
    el mismo test que nunca vio el modelo durante el entrenamiento). Imprime las
    métricas clave (accuracy, F1 macro, F1 por clase y matriz de confusión) y las
    deja en un JSON para que queden trazables.
    """
    fijar_semilla()
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ruta_checkpoint = ruta_checkpoint or config.CHECKPOINT_FILE

    if not ruta_checkpoint.exists():
        raise FileNotFoundError(
            f"No existe el checkpoint: {ruta_checkpoint}. "
            "Entrena el modelo antes de evaluarlo (python main.py).")

    # weights_only=False: es nuestro propio checkpoint y guarda metadatos además
    # de los pesos (mismo criterio que en _evaluar_test).
    estado = torch.load(ruta_checkpoint, map_location=dispositivo, weights_only=False)
    modelo = CabezaEmocion(
        dim_entrada=estado["embedding_dim"],
        dim_oculta=estado["hidden_dim"],
        num_clases=len(estado["emociones"]),
        dropout=estado["dropout"],
    ).to(dispositivo)
    modelo.load_state_dict(estado["model_state"])

    datos = preparar_splits(ruta_embeddings)
    Xte, yte = _tensores(datos["test"])
    criterio = nn.CrossEntropyLoss()

    print("=== EVALUACIÓN EN TEST (modelo guardado) ===")
    print(f"Dispositivo : {dispositivo}")
    print(f"Checkpoint  : {ruta_checkpoint}")
    print(f"Mejor época : {estado.get('epoca', '?')} "
          f"(val F1 macro {estado.get('val_f1_macro', float('nan')):.3f})")
    actores_test = [str(a) for a in datos["actores"]["test"]]
    print(f"Test  : {len(yte):4d} clips | actores: {actores_test}\n")

    test_loss, test_acc, test_f1, pred = evaluar(modelo, Xte, yte, criterio, dispositivo)
    print(f"Test loss     : {test_loss:.4f}")
    print(f"Test accuracy : {test_acc:.3f}")
    print(f"Test F1 macro : {test_f1:.3f}\n")
    reporte(yte.numpy(), pred, config.EMOCIONES_7)

    metricas_test = {
        "loss": round(test_loss, 4),
        "accuracy": round(test_acc, 4),
        "f1_macro": round(test_f1, 4),
        "f1_por_clase": {
            emocion: round(float(v), 4) for emocion, v in
            zip(config.EMOCIONES_7,
                f1_por_clase(yte.numpy(), pred, config.NUM_CLASSES))
        },
        "matriz_confusion": matriz_confusion(
            yte.numpy(), pred, config.NUM_CLASSES).tolist(),
        "soporte": {
            emocion: int(np.sum(yte.numpy() == i))
            for i, emocion in enumerate(config.EMOCIONES_7)
        },
    }

    reporte_json = {
        "fecha": date.today().isoformat(),
        "checkpoint": str(ruta_checkpoint.name),
        "split": "test",
        "actores_test": actores_test,
        "emociones": config.EMOCIONES_7,
        "metricas": metricas_test,
    }
    ruta_reporte = ruta_checkpoint.with_name(
        ruta_checkpoint.stem + "_metricas_test.json")
    with open(ruta_reporte, "w") as f:
        json.dump(reporte_json, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Métricas de test guardadas: {ruta_reporte}")

    return metricas_test


def _guardar_checkpoint(modelo, datos, val_f1, epoca, ruta):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": modelo.state_dict(),
        "emociones": config.EMOCIONES_7,
        "clase_a_idx": datos["clase_a_idx"],
        "embedding_dim": config.EMBEDDING_DIM,
        "hidden_dim": config.HIDDEN_DIM,
        "dropout": config.DROPOUT,
        "val_f1_macro": val_f1,
        "epoca": epoca,
        "actores": datos["actores"],
    }, ruta)


def _evaluar_test(modelo, datos, Xte, yte, criterio, dispositivo, ruta_checkpoint):
    print("\n=== EVALUACIÓN EN TEST (mejor checkpoint) ===")
    # weights_only=False: es nuestro propio checkpoint de confianza y guarda
    # metadatos (nombres de actor, mapeos) además de los pesos.
    estado = torch.load(ruta_checkpoint, map_location=dispositivo, weights_only=False)
    modelo.load_state_dict(estado["model_state"])
    _, test_acc, test_f1, pred = evaluar(modelo, Xte, yte, criterio, dispositivo)
    print(f"Test accuracy : {test_acc:.3f}")
    print(f"Test F1 macro : {test_f1:.3f}\n")
    reporte(yte.numpy(), pred, config.EMOCIONES_7)

    metricas_test = {
        "accuracy": round(test_acc, 4),
        "f1_macro": round(test_f1, 4),
        "f1_por_clase": {
            emocion: round(float(v), 4) for emocion, v in
            zip(config.EMOCIONES_7,
                f1_por_clase(yte.numpy(), pred, config.NUM_CLASSES))
        },
    }
    _guardar_modelo_final(estado, datos, metricas_test, ruta_checkpoint)


def _guardar_modelo_final(estado, datos, metricas_test, ruta_checkpoint):
    """Completa el checkpoint con metadata (punto 6) y escribe un JSON legible.

    Reúne en un solo lugar: dataset usado, fecha, métricas de validación y test,
    e hiperparámetros, para que el modelo guardado sea autodescriptivo.
    """
    metadata = {
        "fecha": date.today().isoformat(),
        "modelo_base": config.HUBERT_MODEL_NAME,
        "dataset": str(config.DATASET_FINAL_PATH.name),
        "embeddings": str(config.EMBEDDINGS_FILE.name),
        "emociones": config.EMOCIONES_7,
        "split_por_actor": datos["actores"],
        "hiperparametros": {
            "seed": config.SEED,
            "epochs": config.EPOCHS,
            "batch_size": config.BATCH_SIZE,
            "learning_rate": config.LEARNING_RATE,
            "weight_decay": config.WEIGHT_DECAY,
            "hidden_dim": config.HIDDEN_DIM,
            "dropout": config.DROPOUT,
            "embedding_dim": config.EMBEDDING_DIM,
        },
        "metricas": {
            "val_f1_macro": round(float(estado["val_f1_macro"]), 4),
            "mejor_epoca": int(estado["epoca"]),
            "test": metricas_test,
        },
    }

    # Reescribir el checkpoint incluyendo la metadata completa.
    estado["metadata"] = metadata
    torch.save(estado, ruta_checkpoint)

    ruta_json = ruta_checkpoint.with_suffix(".json")
    with open(ruta_json, "w") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Modelo final guardado: {ruta_checkpoint}")
    print(f"✅ Metadata (legible)  : {ruta_json}")
