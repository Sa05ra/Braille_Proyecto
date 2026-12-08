# Proyecto Braille

[![Python](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/) [![YOLO11](https://img.shields.io/badge/YOLO-11n-orange.svg)](https://docs.ultralytics.com/) [![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-orange.svg)](https://jupyter.org/)

Sistema de lectura de texto Braille a partir de fotografías. Combina **detección de palabras con YOLO11n** y **reconocimiento clásico con visión por computador** para localizar, recortar y traducir las celdas Braille a texto.

## Tecnologías principales

- **YOLO11n / Ultralytics:** detección de las zonas Braille en las fotografías.
- **PyTorch y CUDA:** entrenamiento acelerado con GPU NVIDIA.
- **OpenCV:** binarización, detección de puntos y ajuste de rejillas Braille.
- **NumPy y Matplotlib:** procesamiento numérico y visualización.
- **Jupyter Notebooks:** flujo completo reproducible, desde el dataset hasta la evaluación.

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
| 2 | `07_preparar_dataset.ipynb` | Deja el dataset igual que el del equipo: sin fotos repetidas ni defectuosas, con `train`/`val` repartidos por escenas y con las etiquetas de YOLO | Unos minutos |
| 3 | `02_deteccion_yolo.ipynb` | Entrena YOLO, muestra sus métricas y lo prueba | ~7–10 min (entrenamiento, con GPU) |
| 4 | `03_lectura_braille.ipynb` | Detecta las zonas con YOLO y traduce el Braille a texto | Segundos |
| 5 | `04_evaluacion_val.ipynb` | Mide cuántas palabras lee bien el 03 | Unos minutos |

1. **`01_descargar_datasets.ipynb`**: pulsa *Run All*. Descarga el dataset de palabras (~350 MB, 2000 fotos), que es el que usan los demás notebooks. El de letras es opcional (ningún notebook lo usa); el notebook explica cómo descargarlo.
2. **`07_preparar_dataset.ipynb`**: haz `git pull` y pulsa *Run All*. Aplica las listas del equipo (`duplicados_dataset.txt`, `renumeracion.csv` y `reparto_escenas.csv`) y al final tiene que decir **✅ TODO BIEN**. Quedan 693 fotos: 552 de `train` y 141 de `val`. También comprueba que ninguna foto de `val` es casi igual a una de `train` y, solo como aviso, enseña las parejas muy parecidas que quedan dentro de `train` o de `val`. Borra y vuelve a crear `images/`, `labels/` y `labels_original/`, así que se puede repetir siempre que haga falta.
3. **`02_deteccion_yolo.ipynb`**: la primera vez, *Run All*. Entrena el modelo (100 épocas) y lo guarda en `modelo_yolo/`. Una vez entrenado, **no vuelvas a ejecutar la celda *Entrenar*** salvo que quieras sustituir el modelo. Para ver resultados o probarlo, basta con ejecutar *Configuración* y las secciones finales.
4. **`03_lectura_braille.ipynb`**: cambia `INDICE` en *1. Cargar la imagen* (de 0 a 692: es el número del nombre de la foto) y pulsa *Run All*. Muestra paso a paso cómo se lee cada zona y, al final, cada celda en rojo con su letra.
5. **`04_evaluacion_val.ipynb`**: pulsa *Run All*. Pasa el notebook 03 por las fotos de `val` (o de `train`, con `PARTE = "train"`) y cuenta las palabras completas que lee bien, separando los fallos de YOLO de los de la lectura (ver *Resultados*).

### Cómo se hicieron las listas del dataset (notebooks 06 y 08)

El dataset de Kaggle tiene 2000 fotos (1600 de `train` y 400 de `val`), pero muchas están repetidas o son casi iguales (fotogramas seguidos del mismo vídeo, la misma foto con otro tamaño…). Las listas del equipo se hicieron una sola vez con dos notebooks que **no hace falta ejecutar**:

| Notebook | Qué hizo | Listas que creó |
|---|---|---|
| `06_duplicados.ipynb` | Quitó 1307 fotos (las repetidas y las 8 defectuosas, `0000114` a `0000121` de `train`) y puso nombres seguidos | `duplicados_dataset.txt`, `renumeracion.csv` |
| `08_reparto_escenas.ipynb` | Agrupó las fotos en escenas y mandó cada escena entera a `train` o a `val`, para que en validación no haya fotos casi iguales a las de entrenamiento | `reparto_escenas.csv` |

Solo hay que volver a abrirlos para rehacer las listas. En ese caso, sube las listas nuevas a Git y que todo el equipo vuelva a ejecutar el 07.

### Modelo YOLO actual

Entrenado el 08-12-2026 con el **reparto por escenas** (552 fotos de `train` y 141 de `val`, paso 2): 100 épocas en unos 7 minutos con una RTX 4060. Sobre las 141 fotos de `val`, en las que ninguna es casi igual a una de `train`:

| | Precisión | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Última época (100) | 0,776 | 0,552 | 0,572 | 0,307 |
| `best.pt` (época 86, el que usan el 03 y el 04) | 0,735 | 0,542 | 0,587 | 0,330 |

Desde la época 60–90 la pérdida de `val` deja de bajar mientras la de `train` sigue bajando: el modelo empieza a aprenderse las fotos de entrenamiento.

**Cifras antiguas (infladas, no comparables).** Los modelos anteriores se validaron con fotos casi iguales a otras de `train`, así que sus métricas salían mucho mejor de lo que eran:

| Modelo (antiguo) | Validación | Precisión | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| 08-12-2026, reparto 461/232 (sin repetidas, sin repartir por escenas) | 232 fotos | 0,947 | 0,888 | 0,919 | 0,629 |
| 17-11-2026, las 2000 fotos de Kaggle | 400 fotos | 0,990 | 0,983 | 0,992 | 0,809 |

### Pruebas para mejorar YOLO

El 08-12-2026 se probaron tres entrenamientos con las **mismas fotos** y sin tocar `val` ni la lectura del 03. Cada uno cambia una sola cosa respecto al modelo actual y se guarda en su propia carpeta (sección 4 del 02). Métricas de `best.pt` sobre las 141 fotos de `val`:

| Prueba | Carpeta | Tiempo | Precisión | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| Modelo actual (`yolo11n`, 640 px) | `modelo_yolo/` | 7 min | 0,735 | 0,542 | 0,587 | 0,330 |
| a) Imagen de 960 px (`batch=8`) | `modelo_yolo_960/` | 15 min | 0,819 | 0,615 | 0,648 | 0,361 |
| b) Modelo más grande (`yolo11s`) | `modelo_yolo_s/` | 13 min | 0,729 | 0,635 | 0,655 | 0,362 |
| c) Más aumentos (`scale=0.7`, `mixup=0.1`) | `modelo_yolo_aug/` | 7 min | 0,744 | 0,544 | 0,600 | 0,338 |

Con el 04 en `val` (384 palabras), cambiando solo el modelo:

| Prueba | Detección | Lectura (de las detectadas) | **Total** | CER total | Mejoran / empeoran (frente al actual) |
|---|---|---|---|---|---|
| Modelo actual | 222 (57,8 %) | 93 de 222 (41,9 %) | **93 (24,2 %)** | 60,0 % | — |
| a) 960 px | 241 (62,8 %) | 111 de 241 (46,1 %) | **111 (28,9 %)** | 53,6 % | 41 / 23 |
| b) `yolo11s` | 243 (63,3 %) | 103 de 243 (42,4 %) | **103 (26,8 %)** | 57,6 % | 32 / 22 |
| c) Más aumentos | 223 (58,1 %) | 92 de 223 (41,3 %) | **92 (24,0 %)** | 62,4 % | 19 / 20 |

- **Cuánto cambia un reentreno:** la prueba c) casi no cambia el resultado, y aun así 19 palabras mejoran y 20 empeoran. Reentrenar ya mueve unas 20 palabras en cada sentido, sobre todo aquellas en las que la caja corta justo la primera o la última letra ("family" → "mily"). Por eso la mejora de a) (+18) es clara y la de b) (+10), no tanto.
- **a) 960 px:** las cajas son más precisas (la lectura de las detectadas sube del 41,9 % al 46,1 %) y juntan menos palabras (75 palabras quedan dentro de una caja mayor, frente a 87). Gana sobre todo en las palabras de 7 letras o más (de 27 a 42 acertadas).
- **b) `yolo11s`:** junta muchas menos palabras (32 dentro de una caja mayor), pero deja más sin ninguna caja (103, frente a 60) y da más cajas sin palabra, así que su precisión es la más baja. Lee peor lo que detecta (CER de la lectura del 39,9 %, frente al 35,2 % de a).
- **c) Más aumentos:** no mejora.
- **Confianza de YOLO** (`CONFIANZA` en el 03 y el 04): con 0,15 o 0,10 en vez de 0,25, YOLO encuentra 5 palabras más (227), pero también muchas más zonas sin palabra (140 y 171, frente a 108), y el total no cambia (93). Se deja 0,25.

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

El 04 empareja cada palabra de `labels_original` con la zona de YOLO que más se solapa con ella (al menos un 50 %). Cuenta como acierto si la lectura es exactamente la palabra, en minúsculas y sin el `#` del signo de número. `PARTE` elige qué fotos evalúa (`"val"`, por defecto, o `"train"`) y `LIMITE` cuántas (`None` = todas; con un número, solo esas primeras, para probar rápido). Da tres cifras, para saber de quién es cada fallo:

- **detección:** % de palabras reales que YOLO encuentra;
- **lectura:** % de palabras bien leídas de entre las que YOLO encontró;
- **total:** % de palabras bien leídas de todas (detección × lectura).

Además da la tasa de error de caracteres (CER: letras cambiadas, de más o de menos, entre las letras de la palabra), una tabla de aciertos según la longitud de la palabra y los errores más repetidos. Marca las imágenes que tienen una foto casi igual en `train` (con la huella del notebook 08) y da el acierto con y sin ellas. Guarda cada palabra con lo leído en `notebooks/evaluacion_val.csv` (o `evaluacion_train.csv`).

Medidas el 08-12-2026 con el reparto por escenas (552 `train` / 141 `val`) y el modelo YOLO de ese día. La cifra que vale es la de `val`; la de `train` es de fotos que YOLO vio al entrenar.

| Parte | Palabras | Detección (YOLO) | Lectura (de las detectadas) | **Total** | CER total | CER de la lectura |
|---|---|---|---|---|---|---|
| `val` (139 fotos) | 384 | 222 (57,8 %) | 93 de 222 (41,9 %) | **93 (24,2 %)** | 60,0 % | 38,3 % |
| `train` (552 fotos) | 2337 | 2326 (99,5 %) | 1207 de 2326 (51,9 %) | 1207 (51,6 %) | 53,5 % | 53,3 % |

En `val` hay 141 fotos, pero en 2 (`0000591` y `0000635`) la etiqueta de Kaggle tiene el polígono sin la palabra, así que no se evalúan. Ninguna foto de `val` tiene una casi igual en `train`.

Según la longitud de la palabra, en `val`:

| Letras | Palabras | Acertadas | % acierto | % detectadas | CER |
|---|---|---|---|---|---|
| 1 | 23 | 0 | 0,0 % | 17,4 % | 100,0 % |
| 2–3 | 134 | 21 | 15,7 % | 30,6 % | 86,6 % |
| 4–6 | 143 | 45 | 31,5 % | 84,6 % | 56,5 % |
| 7 o más | 84 | 27 | 32,1 % | 66,7 % | 48,2 % |

- **De quién es la culpa en `val`:** de los 291 fallos, 162 son de detección (YOLO no encuentra la palabra) y 129 de lectura. Las palabras no detectadas se concentran en 35 fotos (en 20 de ellas YOLO no encuentra ninguna) y son sobre todo palabras cortas.
- **Lectura:** de las 129 palabras detectadas y mal leídas, 30 fallan por una sola letra.
- **Margen del recorte:** se probó ampliar cada caja de YOLO un 8 % antes de recortar (`MARGEN = 0.08` en el 03). En `val` acertó 92 palabras, frente a 93 sin margen, así que se dejó `MARGEN = 0`.
- **Margen solo a los lados:** YOLO a veces corta la primera o la última celda (en `train/0000002`, "blindside" se lee "blindsid"). Se probó alargar cada caja por la izquierda y por la derecha una parte de su altura (`MARGEN_X`), sin cambiar nada más:

  | `MARGEN_X` | `val`: acertadas | mejoran / empeoran | `train`: acertadas | mejoran / empeoran |
  |---|---|---|---|---|
  | 0 | 93 de 384 | — | 1207 de 2337 | — |
  | 0,3 | 92 | 8 / 9 | 1186 | 42 / 63 |
  | 0,6 | 79 | 10 / 24 | 1128 | 36 / 115 |

  Recupera pocas celdas cortadas: de las 18 palabras de `val` a las que solo les faltan letras de un extremo, arregla 1 (0,3) o 3 (0,6). "blindside" solo se arregla con 0,6. Y estropea más palabras de las que arregla, sobre todo porque se cuelan puntos de la palabra de al lado: con 0,6, en 17 de las 23 palabras horizontales de `val` que empeoran hay otra palabra en la misma línea a menos de ese margen. Además, como el margen depende de la altura, las palabras verticales dejan de girarse. No mejora en `val`, así que no se usa.

Al leer las cifras, ten en cuenta que:

- Los parámetros de la lectura (notebook 03) se ajustaron mirando el dataset antiguo (las 300 primeras fotos de `train` y las 400 de `val`), donde también estaban las fotos del `val` de ahora, así que no hay un conjunto de prueba "limpio".
- El 03 no usa las etiquetas ni una lista de palabras del dataset: solo la imagen.
- Hay dos decisiones a favor de este dataset:
  - una letra sola se lee como letra (en UEB, por ejemplo, una `b` sola significa *but*);
  - la lectura girada 180° solo se elige si es mucho mejor que la derecha, así que una foto que esté de verdad al revés casi siempre se leerá mal.

### Cifras antiguas (no comparables)

Medidas el 08-12-2026 con el **dataset antiguo** (1992 fotos, antes de quitar las repetidas y de repartir por escenas), con la versión de entonces del 04, que solo daba palabras acertadas y guardaba `evaluacion_train.csv`. Con el dataset de ahora cambian las fotos de cada parte y sus nombres, así que no se pueden comparar.

| Fotos (dataset antiguo) | Palabras acertadas |
|---|---|
| 300 primeras de `train` | 766 de 1053 (72,7 %) |
| 400 de `val` | 880 de 1919 (45,9 %) |

Antes de añadir el método de la rejilla y los puntos dudosos, la lectura acertaba 671 de 1053 (63,7 %) en esas fotos de `train` y 674 de 1919 (35,1 %) en `val`. En esas 300 fotos de `train` todos los fallos eran de lectura (YOLO encontraba todas las palabras), pero eran sobre todo carteles, y muchas la misma escena repetida, así que no representaban bien el resto del dataset.

## Estructura

```
Braille_Proyecto/
├── README.md
├── environment.yml                     librerías del entorno "vision"
├── imagenes/                           (se crea con los notebooks 01 y 07, no está en Git)
│   ├── dataset_letras/                 letras Braille A–Z, de Kaggle (opcional)
│   └── dataset_palabras/Braille/       fotos de palabras Braille: images/, labels/ (YOLO),
│                                       labels_original/ (de Kaggle, con el texto) y data.yaml
├── modelo_yolo/                        (se crea con el notebook 02, no está en Git)
│                                       pesos (weights/best.pt), métricas y gráficas del entrenamiento
└── notebooks/
    ├── configuracion.py                librerías comunes y rutas del proyecto
    ├── 01_descargar_datasets.ipynb
    ├── 02_deteccion_yolo.ipynb         entrena y prueba YOLO
    ├── 03_lectura_braille.ipynb        lectura completa: YOLO + visión clásica
    ├── 04_evaluacion_val.ipynb         palabras acertadas por el 03
    ├── 06_duplicados.ipynb             (herramienta) crea duplicados_dataset.txt y renumeracion.csv
    ├── 07_preparar_dataset.ipynb       aplica las listas del equipo al dataset (Run All)
    ├── 08_reparto_escenas.ipynb        (herramienta) crea reparto_escenas.csv
    ├── duplicados_dataset.txt          fotos de Kaggle que se quitan
    ├── renumeracion.csv                nombres seguidos después de quitarlas (el 07 lo usa para comprobar)
    └── reparto_escenas.csv             parte (train/val) y nombre final de cada foto
```

### `notebooks/configuracion.py`

Reúne las librerías que usan varios notebooks (`Path`, `cv`, `np`, `plt`) y todas las rutas del proyecto (`RAIZ`, `IMAGENES`, `DATASET_LETRAS`, `DATASET_PALABRAS`, `DATASET_YOLO`, `MODELO`, `PESOS`). Cada notebook lo carga en su primera celda con `from configuracion import *`; no hay que ejecutarlo a mano.

Si cambias una carpeta de sitio, solo hay que tocar este archivo. Después, **reinicia el kernel** de los notebooks abiertos (*Restart*) para que lo vuelvan a leer.

### Qué no está en Git

No se suben al repositorio, porque ocupan mucho y se regeneran con los notebooks 01, 07 y 02:
- los datasets (`imagenes/`);
- el modelo entrenado (`modelo_yolo/`);
- los pesos (`*.pt`; `notebooks/yolo11n.pt` lo descarga YOLO solo al entrenar);
- las cachés de YOLO (`*.cache`);
- las listas viejas que aparta el 06 (`notebooks/*_VIEJO.*`) y los `.zip`.

## Problemas frecuentes

- **No aparece el kernel `vision`:** comprueba que el entorno existe (`conda env list`) y recarga VS Code (*Developer: Reload Window*).
- **`ModuleNotFoundError: No module named 'configuracion'`:** el notebook no se está ejecutando desde `notebooks/`. Ábrelo desde esa carpeta; en VS Code es el comportamiento por defecto.
- **Kaggle pide iniciar sesión o da error 403:** crea una cuenta en [kaggle.com](https://www.kaggle.com), acepta las condiciones de cada dataset en su página y descarga tu token (*Settings → API → Create New Token*) en `~/.kaggle/kaggle.json`. No guardes el token en el repositorio.
- **El 07 dice `Faltan [...] en la carpeta notebooks/`:** haz `git pull` para tener las tres listas del equipo.
- **El 07 dice ❌ ALGO NO CUADRA:** no toques nada y avisa al grupo. Comprueba antes que tienes las listas al día (`git pull`).
- **No tengo GPU NVIDIA:** en `02_deteccion_yolo.ipynb`, cambia `device=0` por `device="cpu"` en las celdas *Entrenar* y *Probar el modelo*. El entrenamiento en CPU puede tardar horas. Los notebooks 03 y 04 ya eligen la CPU solos.
- **El 02 no encuentra `data.yaml`:** falta preparar el dataset. Ejecuta el notebook 07.
- **El entrenamiento se queda parado al empezar:** en la celda *Entrenar*, cambia `workers=2` por `workers=0`.
- **`CUDA out of memory` al entrenar:** baja `batch=16` a `batch=8`.
- **`FileNotFoundError` con `best.pt` o `results.csv`:** el modelo aún no está entrenado. Ejecuta la sección *1. Entrenar* del notebook 02.
- **`IndexError` al cambiar `INDICE`:** el número está fuera de rango. Con el dataset del equipo va de 0 a 692.
- **El 04 da cifras distintas a las de *Resultados*:** comprueba que YOLO está reentrenado con el reparto por escenas y que `PARTE` es la misma. Las *Cifras antiguas* son de otro reparto y no se pueden comparar.
- **El 04 dice `No encuentro estas celdas en …`:** `NOTEBOOK_LECTURA` tiene que ser `"03_lectura_braille.ipynb"`, y en el 03 tienen que seguir existiendo las celdas `recortar`, `binarizar`, `detectar-puntos`, `rejilla` y `celdas-traduccion`.
- **El ordenador se congela al ejecutar los notebooks:** se ha llenado la RAM. Cada kernel del 03 o del 04 carga PyTorch y YOLO, así que no tengas los dos abiertos a la vez (ni el del 02 después de entrenar). Medido en un portátil de 16 GB, una pasada del 04 usa unos 2 GB, tanto con `val` como con `train`. Antes del 08-12-2026 el 04 llegaba a 8 GB con `train`: en Jupyter, cada figura del 03 se quedaba guardada hasta acabar la celda, aunque se cerrara. Ahora el 04 ejecuta el 03 con `plt.ioff()` y no pasa. En Linux puedes abrir VS Code con un tope de memoria, para que, si se llena, solo se cierre el programa y no se congele todo el equipo: `systemd-run --user --scope -p MemoryMax=10G -p MemorySwapMax=2G code .`
