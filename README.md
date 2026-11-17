# Proyecto Braille

Lectura de texto Braille en fotos. El proyecto tiene dos partes:

- **Detección con YOLO:** una red neuronal localiza en la foto las zonas donde hay Braille.
- **Lectura con visión clásica:** filtros, bordes (Sobel) y análisis de manchas localizan los puntos en relieve, los agrupan en celdas de 6 puntos y los traducen a texto.

Todo el trabajo está en notebooks de Jupyter dentro de `notebooks/`, numerados en el orden en que se ejecutan.

## Requisitos

- **Linux** (probado en Ubuntu) con **[Miniconda](https://docs.conda.io/en/latest/miniconda.html)** o Anaconda.
- **GPU NVIDIA con CUDA** para entrenar YOLO (probado con una RTX 4060 de 8 GB). Sin GPU, todo funciona salvo que el entrenamiento es muy lento: ver *Problemas frecuentes*.
- **VS Code** con las extensiones **Python** y **Jupyter** (o JupyterLab, ver más abajo).
- ~1 GB libre en disco y conexión a internet (para descargar los datasets de Kaggle y las librerías).

## Instalación

1. **Clona o copia el repositorio** y entra en la carpeta:
   ```bash
   cd Braille_Proyecto
   ```
2. **Crea el entorno de Python** con todas las librerías (Python 3.14, OpenCV, PyTorch, Ultralytics…). Tarda unos minutos:
   ```bash
   conda env create -f environment.yml
   ```
3. **Abre la carpeta en VS Code** (`code .`), abre cualquier notebook de `notebooks/` y, arriba a la derecha, en **Select Kernel** elige **Python Environments → vision**.

   ¿Prefieres JupyterLab? `conda activate vision`, `pip install jupyterlab`, y `jupyter lab` desde la carpeta del proyecto.

## Puesta en marcha

Ejecuta los notebooks en este orden. Cada uno explica al principio qué hace y cómo usarlo.

| Paso | Notebook | Qué hace | Tiempo |
|---|---|---|---|
| 1 | `01_descargar_datasets.ipynb` | Descarga de Kaggle las fotos con Braille a `imagenes/` | Unos minutos |
| 2 | `02_deteccion_yolo.ipynb` | Prepara las etiquetas, entrena YOLO, muestra sus métricas y lo prueba | ~20–25 min (entrenamiento) |
| 3 | `03_lectura_braille.ipynb` | Localiza los puntos y traduce el Braille a texto | Segundos |

1. **`01_descargar_datasets.ipynb`**: pulsa *Run All*. Descarga el dataset de palabras (~350 MB), que es el que usan los demás notebooks. El de letras es opcional; el notebook explica cómo descargarlo.
2. **`02_deteccion_yolo.ipynb`**: la primera vez, *Run All*. Entrena el modelo (100 épocas) y lo guarda en `modelo_yolo/`. Una vez entrenado, **no vuelvas a ejecutar la celda *Entrenar*** salvo que quieras sustituir el modelo; para ver resultados o probarlo basta con ejecutar *Configuración* y las secciones finales.
3. **`03_lectura_braille.ipynb`**: *Run All*. Muestra paso a paso cómo lee el Braille de una foto. No depende del notebook 02: solo necesita el dataset del paso 1.

Resultado del modelo YOLO actual sobre las 400 imágenes de validación: precisión 0,990 · recall 0,983 · mAP50 0,992 · mAP50-95 0,809.

## Estructura

```
Braille_Proyecto/
├── README.md
├── environment.yml              librerías del entorno "vision"
├── imagenes/                    (se crea con el notebook 01, no está en Git)
│   ├── dataset_letras/          letras Braille A–Z, de Kaggle (opcional)
│   └── dataset_palabras/        fotos de palabras Braille con etiquetas, de Kaggle
├── modelo_yolo/                 (se crea con el notebook 02, no está en Git)
│                                pesos (weights/best.pt), métricas y gráficas del entrenamiento
└── notebooks/
    ├── configuracion.py         librerías comunes y rutas del proyecto
    ├── 01_descargar_datasets.ipynb
    ├── 02_deteccion_yolo.ipynb
    └── 03_lectura_braille.ipynb
```

### `notebooks/configuracion.py`

Reúne las librerías que usan varios notebooks (`Path`, `cv`, `np`, `plt`) y todas las rutas del proyecto (`RAIZ`, `IMAGENES`, `DATASET_LETRAS`, `DATASET_PALABRAS`, `DATASET_YOLO`, `MODELO`, `PESOS`). Cada notebook lo carga en su primera celda con `from configuracion import *`; no hay que ejecutarlo a mano.

Si cambias una carpeta de sitio, solo hay que tocar este archivo. Después, **reinicia el kernel** de los notebooks abiertos (*Restart*) para que lo vuelvan a leer.

### Qué no está en Git

Los datasets (`imagenes/`), el modelo entrenado (`modelo_yolo/`), los pesos (`*.pt`) y las cachés de YOLO (`*.cache`) no se suben al repositorio porque ocupan mucho y se regeneran con los notebooks 01 y 02.

## Problemas frecuentes

- **No aparece el kernel `vision`:** comprueba que el entorno existe (`conda env list`) y recarga VS Code (*Developer: Reload Window*).
- **`ModuleNotFoundError: No module named 'configuracion'`:** el notebook no se está ejecutando desde `notebooks/`. Ábrelo desde esa carpeta; en VS Code es el comportamiento por defecto.
- **Kaggle pide iniciar sesión o da error 403:** crea una cuenta en [kaggle.com](https://www.kaggle.com), acepta las condiciones de cada dataset en su página y descarga tu token (*Settings → API → Create New Token*) en `~/.kaggle/kaggle.json`. No guardes el token en el repositorio.
- **No tengo GPU NVIDIA:** en `02_deteccion_yolo.ipynb`, cambia `device=0` por `device="cpu"` en las celdas *Entrenar* y *Probar el modelo*. El entrenamiento en CPU puede tardar horas.
- **El entrenamiento se queda parado al empezar:** en la celda *Entrenar*, cambia `workers=2` por `workers=0`.
- **`CUDA out of memory` al entrenar:** baja `batch=16` a `batch=8`.
- **`FileNotFoundError` con `best.pt` o `results.csv`:** el modelo aún no está entrenado. Ejecuta la sección *2. Entrenar* del notebook 02.
