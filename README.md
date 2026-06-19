# Módulo de Voz — Reconocimiento de Emociones (NeuroEmoInnovat)

Modelo que, a partir de un archivo de audio con voz, predice qué **emoción**
expresa la persona, junto con la **confianza** de la predicción.

Reconoce **7 emociones**: `neutral`, `felicidad`, `tristeza`, `enojo`,
`miedo`, `disgusto`, `sorpresa`.

## ¿Cómo funciona? (en una línea)

Usa **HuBERT** (un modelo de voz pre-entrenado, congelado) para convertir cada
audio en un vector numérico de 768 dimensiones, y una pequeña **red
clasificadora** entrenada por nosotros que traduce ese vector a una de las 7
emociones. El modelo se entrenó con el dataset **RAVDESS** (24 actores).

---

## Requisitos de instalación

- **Python 3.14**
- Dependencias (en `requirements.txt`): `torch`, `transformers`, `numpy`,
  `soundfile`.
- Conexión a internet **la primera vez** (descarga los pesos de HuBERT, ~360 MB,
  que quedan en caché local).

## Instalación

```bash
# 1. Crear y activar un entorno virtual
python -m venv .venv
source .venv/bin/activate        # Linux / macOS

# 2. Instalar dependencias
pip install -r requirements.txt
```

---

## Uso

Hay **dos puntos de entrada separados** (entrenar e inferir no se mezclan):

### 1. Probar el modelo con un audio (inferencia) — lo más común

```bash
python predecir.py RUTA_DEL_AUDIO.wav
```

Ejemplo con un audio del dataset:

```bash
python predecir.py dataset_final/Actor_01/03-01-05-01-01-01-01.wav
```

También puedes pasar **varios audios** a la vez:

```bash
python predecir.py audio1.wav audio2.wav audio3.wav
```

Opciones: `--cpu` (forzar CPU), `--checkpoint RUTA` (usar otro modelo).

> ⚠️ **Formato del audio:** actualmente el audio debe estar en **mono y 16 kHz**
> (como los de `dataset_final/`). El soporte para audios crudos (resampleo y
> normalización al vuelo) es un módulo pendiente.

### 2. Re-entrenar el modelo

```bash
python main.py
```

Entrena la red clasificadora sobre los embeddings cacheados, evalúa en el set
de prueba y guarda el mejor modelo en `modelos/clasificador_voz.pt`.

---

## Entrada y salida (Input / Output)

**Input:** la ruta a un archivo de audio `.wav` con voz (mono, 16 kHz).

**Output:** por pantalla, la emoción predicha, su confianza y el ranking de las
7 emociones. Ejemplo real:

```
🎧 dataset_final/Actor_01/03-01-05-01-01-01-01.wav
   → ENOJO (confianza 65.3%)
   Probabilidades por emoción:
     enojo       65.3%  ████████████████████
     miedo       21.0%  ██████
     sorpresa     7.4%  ██
     felicidad    4.2%  █
     disgusto     1.1%
     tristeza     0.9%
     neutral      0.1%
```

Lectura: el modelo cree con un **65.3 %** de confianza que la voz expresa
**enojo**; las barras muestran cuánta probabilidad le asigna a cada emoción.

---

## Estructura del proyecto

```
main.py              Entrenar la cabeza clasificadora
predecir.py          Inferencia: predecir emoción de un audio
requirements.txt     Dependencias
src/
  config.py          Rutas, constantes e hiperparámetros
  trim_silencio.py   Recorte de silencio inicio/fin del audio
  fusion_etiquetas.py Fusión de etiquetas a 7 emociones (calmado → neutral)
  modelo.py          Carga de HuBERT pre-entrenado (congelado)
  embeddings.py      Extracción de embeddings + caché
  datos.py           Carga de embeddings y split por actor (en memoria)
  clasificador.py    La red clasificadora (densa + dropout → 7 clases)
  metricas.py        Accuracy, F1 por clase, F1 macro, matriz de confusión
  entrenamiento.py   Loop de entrenamiento y evaluación
  inferencia.py      Lógica de predicción reutilizable
modelos/             Modelo entrenado (.pt) + metadata (.json)
```

---

## Desempeño actual

Evaluado en el set de prueba (actores que el modelo nunca vio):

- **Accuracy:** 0.68 · **F1 macro:** 0.68
- Va bien en `neutral`, `enojo` y `disgusto`; la clase más débil es `tristeza`
  (se confunde con `neutral`).

Las métricas completas (por clase, hiperparámetros, fecha) quedan guardadas en
`modelos/clasificador_voz.json`.
