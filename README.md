# Proyecto Braille

Lectura de texto Braille en fotos, en dos partes:

1. **Detección con YOLO:** una red neuronal (YOLO11n) localiza en la foto las zonas donde hay Braille.
2. **Lectura con visión clásica:** cada zona se recorta y se binariza, se detectan los puntos en relieve, se colocan en celdas de 2 × 3 y cada celda se traduce a una letra (Braille inglés contraído, UEB). Las celdas se forman con dos métodos y se elige la lectura más normal:
   - el de Khanam y Usmani (2021), *Optical Braille Recognition using Circular Hough Transform* ([arXiv:2107.00993](https://arxiv.org/abs/2107.00993)), que agrupa los puntos cercanos;
   - otro que ajusta una rejilla Braille a todos los puntos de la zona a la vez.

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

| Paso | Qué | Qué hace | Tiempo |
|---|---|---|---|
| 1 | `01_descargar_datasets.ipynb` | Descarga de Kaggle las fotos con Braille a `imagenes/` | Unos minutos |
| 2 | Comando de abajo | Quita del dataset las 8 fotos defectuosas | Segundos |
| 3 | `02_deteccion_yolo.ipynb` | Prepara las etiquetas, entrena YOLO, muestra sus métricas y lo prueba | ~20–25 min (entrenamiento) |
| 4 | `03_lectura_braille.ipynb` | Detecta las zonas con YOLO y traduce el Braille a texto | Segundos |
| 5 | `04_evaluacion_val.ipynb` | Mide cuántas palabras lee bien el 03 | ~2 min |

1. **`01_descargar_datasets.ipynb`**: pulsa *Run All*. Descarga el dataset de palabras (~350 MB, 2000 fotos), que es el que usan los demás notebooks. El de letras es opcional; el notebook explica cómo descargarlo.
2. **Quitar las fotos defectuosas.** El equipo quitó 8 fotos defectuosas (`0000114` a `0000121`, todas de `train`). Bórralas tú también, para trabajar con el mismo dataset y que el notebook 04 evalúe las mismas fotos. Desde la carpeta del proyecto:
   ```bash
   cd imagenes/dataset_palabras/Braille
   for n in 0000114 0000115 0000116 0000117 0000118 0000119 0000120 0000121; do
     rm -f images/*/$n.* labels/*/$n.* labels_original/*/$n.*
   done
   find . -name "*.cache" -delete
   ls images/train | wc -l      # debe dar 1592
   ```
   Deben quedar 1992 fotos: 1592 de entrenamiento y 400 de validación. Los notebooks 01 y 02 todavía dicen que esto se hace con `04_limpieza_dataset.ipynb`. Ese notebook ya no existe: este comando borra lo mismo que borraba él.
3. **`02_deteccion_yolo.ipynb`**: la primera vez, *Run All*. Entrena el modelo (100 épocas) y lo guarda en `modelo_yolo/`. Una vez entrenado, **no vuelvas a ejecutar la celda *Entrenar*** salvo que quieras sustituir el modelo. Para ver resultados o probarlo, basta con ejecutar *Configuración* y las secciones finales.
4. **`03_lectura_braille.ipynb`**: cambia `INDICE` en *1. Cargar la imagen* (de 0 a 1991, la misma numeración que en el notebook 02) y pulsa *Run All*. Muestra paso a paso cómo se lee cada zona y, al final, cada celda en rojo con su letra.
5. **`04_evaluacion_val.ipynb`**: pulsa *Run All*. Pasa el notebook 03 por las fotos de `train` y cuenta las palabras completas que lee bien (ver *Resultados*).

### Modelo YOLO actual

Entrenado el 17-11-2026 con las 2000 fotos del dataset, **antes de quitar las 8 defectuosas**. Sobre las 400 imágenes de validación: precisión 0,990 · recall 0,983 · mAP50 0,992 · mAP50-95 0,809. Al reentrenar con el dataset limpio, las métricas pueden cambiar ligeramente.

## Cómo se lee el Braille (notebook 03)

| Sección | Qué hace |
|---|---|
| 1. Cargar la imagen y YOLO | YOLO encuentra las zonas con Braille (una por palabra) |
| 2. Recortar | Recorta cada zona, gira las verticales y lleva su lado corto a `LADO` píxeles, para que los puntos tengan siempre un tamaño parecido |
| 3. Binarizar | Prueba 16 combinaciones (con y sin filtro de media, 4 tamaños de disco, top-hat y black-hat) con Otsu y las ordena por cuántas manchas con forma de punto alineadas tienen. Usa la mejor y guarda las 4 primeras por si la lectura sale rara |
| 4. Detectar los puntos | Se queda con las manchas redondas o con forma de media luna de tamaño parecido. Las descartadas se guardan como *dudosas* |
| 5. Filas y columnas | Quita los puntos que no tienen ningún otro en su fila o su columna (pasan a ser dudosos) |
| 6. Celdas y traducción | Lee la zona con los dos métodos, tal cual y girada 180°, y recupera los puntos dudosos que caen justo en un hueco de la rejilla. Se queda con la lectura con menos celdas desconocidas, signos y espacios. Si aun así sale rara, prueba las otras binarizaciones |
| 7. Ver las celdas | Dibuja cada celda en rojo con su letra |

El notebook 04 ejecuta las celdas de las secciones 2 a 6 buscándolas por su identificador interno (`recortar`, `binarizar`, `detectar-puntos`, `rejilla`, `celdas-traduccion`). Si cambias el 03, no borres esas celdas ni las sustituyas por otras nuevas.

## Resultados (notebook 04)

El 04 empareja cada palabra de `labels_original` con la zona de YOLO que más se solapa con ella (al menos un 50 %). Cuenta como acierto si la lectura es exactamente la palabra, en minúsculas y sin el `#` del signo de número. Por defecto solo evalúa las **300 primeras fotos de `train`** (`LIMITE = 300`). Con `LIMITE = None` las evalúa todas, pero tarda unas cinco veces más. Guarda cada palabra con lo leído en `notebooks/evaluacion_train.csv`.

| Fotos | Palabras acertadas |
|---|---|
| 300 primeras de `train` (lo que mide el 04) | **766 de 1053 (72,7 %)** |
| 400 de `val` (mismo código, cambiando `train` por `val`) | 880 de 1919 (45,9 %) |

Medido el 08-12-2026 con el dataset limpio y el modelo YOLO actual. Antes de añadir el método de la rejilla y los puntos dudosos, el 03 acertaba 671 de 1053 (63,7 %) en el 04 y 674 de 1919 (35,1 %) en `val`.

Al leer estas cifras, ten en cuenta que:

- En esas 300 fotos todos los fallos son de lectura: YOLO encuentra todas las palabras.
- Las 300 primeras fotos de `train` son sobre todo carteles, y muchas son la misma escena repetida, así que no representan bien el resto del dataset: en `val` se acierta bastante menos.
- Los parámetros del 03 se ajustaron mirando las dos cifras, así que no hay un conjunto de prueba "limpio".
- El 03 no usa las etiquetas ni una lista de palabras del dataset: solo la imagen.
- Hay dos decisiones a favor de este dataset:
  - una letra sola se lee como letra (en UEB, por ejemplo, una `b` sola significa *but*);
  - la lectura girada 180° solo se elige si es mucho mejor que la derecha, así que una foto que esté de verdad al revés casi siempre se leerá mal.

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
    ├── 03_lectura_braille.ipynb        lectura completa: YOLO + visión clásica
    └── 04_evaluacion_val.ipynb         palabras acertadas por el 03
```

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
- **El 04 da cifras distintas a las de *Resultados*:** comprueba que has quitado las 8 fotos defectuosas (paso 2 de la puesta en marcha). Están entre las 300 primeras de `train`, así que sin quitarlas el 04 evalúa otras fotos.
- **El 04 dice `No encuentro estas celdas en …`:** `NOTEBOOK_03` tiene que ser `"03_lectura_braille.ipynb"`, y en el 03 tienen que seguir existiendo las celdas `recortar`, `binarizar`, `detectar-puntos`, `rejilla` y `celdas-traduccion`.
- **El ordenador se congela al ejecutar los notebooks:** se ha llenado la RAM. Cada kernel del 03 o del 04 carga PyTorch y YOLO, así que no tengas los dos abiertos a la vez. Medido en un portátil de 16 GB, una pasada del 04 usa entre 1,3 y 2 GB. En Linux puedes abrir VS Code con un tope de memoria, para que, si se llena, solo se cierre el programa y no se congele todo el equipo: `systemd-run --user --scope -p MemoryMax=10G -p MemorySwapMax=2G code .`
