# Proyecto Braille

Lectura de texto Braille en fotos, en dos partes:

1. **Detección con YOLO:** una red neuronal (YOLO11n) localiza en la foto las zonas donde hay Braille.
2. **Lectura con visión clásica:** cada zona se recorta, se binariza, se detectan los puntos en relieve, se agrupan en celdas de 2 × 3 y cada celda se traduce a una letra. La agrupación en celdas sigue el método de Khanam y Usmani (2021), *Optical Braille Recognition using Circular Hough Transform* ([arXiv:2107.00993](https://arxiv.org/abs/2107.00993)).

Todo el trabajo está en notebooks de Jupyter dentro de `notebooks/`, numerados en el orden en que se usan.

## Requisitos

- **Linux** (probado en Ubuntu) con **[Miniconda](https://docs.conda.io/en/latest/miniconda.html)** o Anaconda.
- **GPU NVIDIA con CUDA** para entrenar YOLO (probado con una RTX 4060 de 8 GB). El resto de notebooks usa la GPU si la hay y, si no, la CPU. Sin GPU todo funciona, pero el entrenamiento es muy lento: ver *Problemas frecuentes*.
- **VS Code** con las extensiones **Python** y **Jupyter** (o JupyterLab, ver más abajo).
- ~1 GB libre en disco y conexión a internet (para descargar los datasets de Kaggle y las librerías).

## Instalación

1. **Clona el repositorio** y entra en la carpeta:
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

La primera vez, sigue estos pasos en orden. Cada notebook explica al principio qué hace y cómo usarlo.

| Paso | Notebook | Qué hace | Tiempo |
|---|---|---|---|
| 1 | `01_descargar_datasets.ipynb` | Descarga de Kaggle las fotos con Braille a `imagenes/` | Unos minutos |
| 2 | `04_limpieza_dataset.ipynb` (solo la celda 5) | Quita del dataset las fotos defectuosas que ya ha detectado el equipo | Segundos |
| 3 | `02_deteccion_yolo.ipynb` | Prepara las etiquetas, entrena YOLO, muestra sus métricas y lo prueba | ~20–25 min (entrenamiento) |
| 4 | `03_lectura_braille_completo.ipynb` | Detecta las zonas con YOLO y traduce el Braille a texto | Segundos |

1. **`01_descargar_datasets.ipynb`**: pulsa *Run All*. Descarga el dataset de palabras (~350 MB, 2000 fotos), que es el que usan los demás notebooks. El de letras es opcional; el notebook explica cómo descargarlo.
2. **`04_limpieza_dataset.ipynb`**: ejecuta **solo** la celda de *Configuración* y la sección **5. Borrar todo lo de `borrados_dataset.txt`**. Borra las fotos de la lista compartida (ahora 8), para que todos trabajemos con el mismo dataset: deben quedar 1992 fotos (1592 de entrenamiento y 400 de validación).
3. **`02_deteccion_yolo.ipynb`**: la primera vez, *Run All*. Entrena el modelo (100 épocas) y lo guarda en `modelo_yolo/`. Una vez entrenado, **no vuelvas a ejecutar la celda *Entrenar*** salvo que quieras sustituir el modelo. Para ver resultados o probarlo, basta con ejecutar *Configuración* y las secciones finales.
4. **`03_lectura_braille_completo.ipynb`**: cambia `INDICE` en *1. Cargar la imagen* (de 0 a 1991, la misma numeración que en el notebook 02) y pulsa *Run All*. Muestra paso a paso cómo se lee cada zona y, al final, cada celda en rojo con su letra.

### Modelo YOLO actual

Entrenado el 17-11-2026 con las 2000 fotos del dataset, **antes de la limpieza**. Sobre las 400 imágenes de validación: precisión 0,990 · recall 0,983 · mAP50 0,992 · mAP50-95 0,809. Al reentrenar con el dataset limpio, las métricas pueden cambiar ligeramente.

## Limpieza del dataset en equipo

`04_limpieza_dataset.ipynb` sirve para revisar fotos una a una y quitar las que están mal (borrosas, mal etiquetadas, sin Braille…):

- **1. Ver la imagen**: muestra la foto número `INDICE` con sus etiquetas (cajas de YOLO en verde, palabras originales en rojo).
- **1b**: pasa esa foto por el algoritmo completo del notebook 03 y compara lo que lee con la etiqueta.
- **2. Borrar**: borra la foto y sus etiquetas, y apunta su nombre en `notebooks/borrados_dataset.txt`.
- **4. Guardar la lista**: deja `borrados_dataset.txt` ordenado y completo.

⚠️ **Borrar no tiene vuelta atrás**, porque no hay papelera. Si te equivocas, borra `imagenes/dataset_palabras/` y vuelve a ejecutar el notebook 01 y la sección *1. Preparar etiquetas YOLO* del 02.

**Para compartir los borrados:**
- **Quien borra**: hace commit y push de `notebooks/borrados_dataset.txt`.
- **El resto**: después de `git pull`, ejecuta la celda de *Configuración* y la sección **5** del notebook 04, que borra las mismas fotos en su ordenador.

## Estructura

```
Braille_Proyecto/
├── README.md
├── environment.yml                     librerías del entorno "vision"
├── imagenes/                           (se crea con el notebook 01, no está en Git)
│   ├── dataset_letras/                 letras Braille A–Z, de Kaggle (opcional)
│   └── dataset_palabras/               fotos de palabras Braille con etiquetas, de Kaggle
├── modelo_yolo/                        (se crea con el notebook 02, no está en Git)
│                                       pesos (weights/best.pt), métricas y gráficas del entrenamiento
└── notebooks/
    ├── configuracion.py                librerías comunes y rutas del proyecto
    ├── 01_descargar_datasets.ipynb
    ├── 02_deteccion_yolo.ipynb
    ├── 03_lectura_braille_completo.ipynb   lectura completa: YOLO + visión clásica
    ├── 04_limpieza_dataset.ipynb
    ├── borrados_dataset.txt            fotos quitadas del dataset (lista compartida)
    ├── 03_lectura_braille.ipynb        versión anterior del 03 (solo los pasos 1–4)
    └── sucio.ipynb                     borradores del primer método (Sobel + Hough)
```

`03_lectura_braille.ipynb` y `sucio.ipynb` no forman parte de la puesta en marcha; se conservan como referencia. `sucio.ipynb` no se puede ejecutar solo: no carga `configuracion.py` ni ninguna imagen.

### `notebooks/configuracion.py`

Reúne las librerías que usan varios notebooks (`Path`, `cv`, `np`, `plt`) y todas las rutas del proyecto (`RAIZ`, `IMAGENES`, `DATASET_LETRAS`, `DATASET_PALABRAS`, `DATASET_YOLO`, `MODELO`, `PESOS`). Cada notebook lo carga en su primera celda con `from configuracion import *`; no hay que ejecutarlo a mano.

Si cambias una carpeta de sitio, solo hay que tocar este archivo. Después, **reinicia el kernel** de los notebooks abiertos (*Restart*) para que lo vuelvan a leer.

### Qué no está en Git

No se suben al repositorio, porque ocupan mucho y se regeneran con los notebooks 01 y 02:
- los datasets (`imagenes/`);
- el modelo entrenado (`modelo_yolo/`);
- los pesos (`*.pt`);
- las cachés de YOLO (`*.cache`).

## Problemas frecuentes

- **No aparece el kernel `vision`:** comprueba que el entorno existe (`conda env list`) y recarga VS Code (*Developer: Reload Window*).
- **`ModuleNotFoundError: No module named 'configuracion'`:** el notebook no se está ejecutando desde `notebooks/`. Ábrelo desde esa carpeta; en VS Code es el comportamiento por defecto.
- **Kaggle pide iniciar sesión o da error 403:** crea una cuenta en [kaggle.com](https://www.kaggle.com), acepta las condiciones de cada dataset en su página y descarga tu token (*Settings → API → Create New Token*) en `~/.kaggle/kaggle.json`. No guardes el token en el repositorio.
- **No tengo GPU NVIDIA:** en `02_deteccion_yolo.ipynb`, cambia `device=0` por `device="cpu"` en las celdas *Entrenar* y *Probar el modelo*. El entrenamiento en CPU puede tardar horas. Los notebooks 03 y 04 ya eligen la CPU solos.
- **El entrenamiento se queda parado al empezar:** en la celda *Entrenar*, cambia `workers=2` por `workers=0`.
- **`CUDA out of memory` al entrenar:** baja `batch=16` a `batch=8`.
- **`FileNotFoundError` con `best.pt` o `results.csv`:** el modelo aún no está entrenado. Ejecuta la sección *2. Entrenar* del notebook 02.
- **`IndexError` al cambiar `INDICE`:** el número está fuera de rango. Con el dataset limpio va de 0 a 1991.
- **El 04 dice `No encuentro estas celdas en …` (sección 1b):** `NOTEBOOK_03` tiene que ser `"03_lectura_braille_completo.ipynb"`. La sección 1b busca sus celdas por su identificador interno (`recortar`, `binarizar`…), así que no borres esas celdas del 03 completo ni las sustituyas por otras nuevas.
