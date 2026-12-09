# Proyecto Braille

[![Python](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/) [![YOLO11](https://img.shields.io/badge/YOLO-11n-orange.svg)](https://docs.ultralytics.com/) [![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-orange.svg)](https://jupyter.org/)

Sistema de lectura de texto Braille a partir de fotografías. Combina **detección de palabras con YOLO11n** y **reconocimiento clásico con visión por computador** para localizar, recortar y traducir las celdas Braille a texto. Como alternativa a la visión clásica, una **red neuronal CRNN** lee cada palabra que encuentra YOLO (sistema híbrido, notebooks 05, 06 y 08).

## Tecnologías principales

- **YOLO11n / Ultralytics:** detección de las zonas Braille en las fotografías.
- **PyTorch y CUDA:** entrenamiento acelerado con GPU NVIDIA (YOLO y la red CRNN: CNN + LSTM bidireccional + CTC).
- **OpenCV:** binarización, detección de puntos y ajuste de rejillas Braille.
- **NumPy y Matplotlib:** procesamiento numérico y visualización.
- **Jupyter Notebooks:** flujo completo reproducible, desde el dataset hasta la evaluación.

## Requisitos

- **Linux** (probado en Ubuntu) con **[Miniconda](https://docs.conda.io/en/latest/miniconda.html)** o Anaconda.
- **GPU NVIDIA con CUDA** para entrenar YOLO y la CRNN (probado con una RTX 4060 de 8 GB). El resto de notebooks usa la GPU si la hay y, si no, la CPU. Sin GPU todo funciona, pero el entrenamiento es muy lento: ver *Problemas frecuentes*.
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
| 1 | `01_descargar_datasets.ipynb` | Descarga de Kaggle las 2000 fotos de palabras y las copia **tal cual** a `imagenes_kaggle/`, con las etiquetas de YOLO y `data.yaml` | Unos minutos |
| 2 | `07_preparar_dataset.ipynb` | Crea el dataset limpio del equipo, `imagenes_limpias/`: sin fotos repetidas ni defectuosas y con `train`/`val` repartidos por escenas | Unos minutos |
| 3 | `02_deteccion_yolo.ipynb` | Entrena YOLO con `imagenes_kaggle/`, muestra sus métricas y lo prueba | ~20 min (entrenamiento, con GPU) |
| 4 | `03_lectura_braille.ipynb` | Detecta las zonas con YOLO y traduce el Braille a texto (fotos de `imagenes_limpias/`) | Segundos |
| 5 | `04_evaluacion_val.ipynb` | Mide cuántas palabras lee bien el 03 en `val` o en `train` de `imagenes_limpias/` | ~1 min (`val`), ~5 min (`train`) |
| 6 | `05_red_neuronal_crnn.ipynb` | Entrena la red neuronal **CRNN**, que lee el recorte de una palabra, con el `train` limpio y las fotos de Kaggle que no se parecen a `val` | ~14 min (con GPU) |
| 7 | `06_Hibrido_YOLO_crnn.ipynb` | **Híbrido**: YOLO encuentra las palabras y la CRNN las lee. Lee una foto y evalúa el sistema completo | Segundos |
| 8 | `08_evaluacion_redes.ipynb` | Mide la CRNN igual que el 04 mide el 03 (con las cajas reales o con las de YOLO) y la compara palabra a palabra con el 04 | Segundos (`val`), ~1 min (`train`) |

Los pasos 1 a 5 son la parte de visión clásica, y el 07 se llama así porque es el que el equipo ya conoce para preparar el dataset (*Run All*). Los pasos 6 a 8 son la parte de redes neuronales; su código común está en `notebooks/lector_crnn.py`. No hace falta ejecutarlos para usar el 03 y el 04.

1. **`01_descargar_datasets.ipynb`**: pulsa *Run All*. Descarga el dataset de palabras (~350 MB, 2000 fotos) y lo copia en `imagenes_kaggle/` tal cual: 1600 fotos de `train` y 400 de `val`. La sección *Etiquetas de YOLO y `data.yaml`* convierte las etiquetas de Kaggle (un polígono y el texto de cada palabra) a cajas de YOLO. Tiene que salir `train: 1600 imágenes, 7671 palabras` y `val: 400 imágenes, 1919 palabras`. El dataset de letras es opcional (ningún notebook lo usa); el notebook explica cómo descargarlo. El 01 no escribe nada en `imagenes_limpias/dataset_palabras/`.
2. **`07_preparar_dataset.ipynb`**: haz `git pull` y pulsa *Run All*. Copia otra vez las fotos de la descarga de Kaggle (no hace falta haber ejecutado el 01), aplica las listas del equipo (`duplicados_dataset.txt`, `renumeracion.csv` y `reparto_escenas.csv`) y al final tiene que decir **✅ TODO BIEN**. Quedan 693 fotos: 552 de `train` y 141 de `val`. También comprueba que ninguna foto de `val` es casi igual a una de `train` y, solo como aviso, enseña las parejas muy parecidas que quedan dentro de `train` o de `val`. Borra y vuelve a crear `images/`, `labels/` y `labels_original/`, así que se puede repetir siempre que haga falta.
3. **`02_deteccion_yolo.ipynb`**: para entrenar, pon `ENTRENAR = True` en *1. Entrenar* y pulsa *Run All*; después vuelve a ponerlo a `False`. Guarda el modelo en `modelo_yolo/` y sustituye el anterior. Con `ENTRENAR = False`, *Run All* no entrena: solo enseña las métricas, mide `best.pt` en las 400 fotos de `val` de Kaggle y lo prueba con una foto.
4. **`03_lectura_braille.ipynb`**: cambia `INDICE` en *1. Cargar la imagen* (de 0 a 692: es el número del nombre de la foto) y pulsa *Run All*. Muestra paso a paso cómo se lee cada zona y, al final, cada celda en rojo con su letra.
5. **`04_evaluacion_val.ipynb`**: pulsa *Run All*. Pasa el notebook 03 por las fotos de `val` (o de `train`, con `PARTE = "train"`) y cuenta las palabras completas que lee bien, separando los fallos de YOLO de los de la lectura (ver *Resultados*).
6. **`05_red_neuronal_crnn.ipynb`**: pulsa *Run All*. Entrena la CRNN y la guarda en `modelo_crnn/` (sustituye la anterior). Las fotos de Kaggle que añade al `train` las coge de la descarga de Kaggle, como el 07 (si ya está descargada, no descarga nada). Si ya está entrenada y no quieres sustituirla, no ejecutes *5. Entrenar* (el notebook explica qué celdas ejecutar).
7. **`06_Hibrido_YOLO_crnn.ipynb`**: pulsa *Run All*. Lee la foto `INDICE` con YOLO + CRNN, evalúa el sistema en `PARTE` (`"val"` o `"train"`) y enseña los errores de lectura. En *4. Leer cualquier foto* puedes poner la ruta de una foto tuya.
8. **`08_evaluacion_redes.ipynb`**: elige `PARTE` y `METODO` (`"hibrido"` o `"cajas_reales"`) y pulsa *Run All*. No entrena nada. Al final compara palabra a palabra con el csv del 04 de la misma parte.

### Con qué datos se entrena y se evalúa

| Parte | Datos | Carpeta |
|---|---|---|
| **YOLO** (02) se entrena con | Las 2000 fotos de Kaggle **tal cual**: 1600 de `train` para aprender y 400 de `val` para medir y elegir `best.pt` | `imagenes_kaggle/` (notebook 01) |
| **La lectura** (03) | No se entrena: es visión clásica. Sus parámetros se ajustaron a mano mirando fotos de este mismo dataset | — |
| **La CRNN** (05) se entrena con | Las 552 fotos de `train` del dataset limpio y las 1146 fotos de Kaggle que **no se parecen a ninguna de `val`** (6427 palabras más). Elige la mejor época con `val` | `imagenes_limpias/` y la descarga de Kaggle |
| **La evaluación** (04, 06 y 08) usa | El dataset limpio del equipo: 552 fotos de `train` y 141 de `val`, sin repetidas y repartidas por escenas | `imagenes_limpias/` (notebook 07) |

⚠️ Las fotos del dataset limpio salen de esas mismas 2000, así que **YOLO ya las ha visto al entrenar** (o ha visto una casi igual). De las 141 fotos de `val` limpias, 94 están en el `train` de Kaggle y otras 44 tienen allí una foto casi igual (huella del 07, distancia ≤ 0,16): solo 3 son nuevas para YOLO. En `train` pasa lo mismo: 367 de las 552 están en el `train` de Kaggle y 166 de las otras 185 tienen allí una casi igual. Por eso, en el 04 la **detección** sale casi perfecta (100 % en `val`) y no dice cómo iría YOLO con fotos nuevas. La cifra que sí sirve es la de **lectura**: el 03 no ha aprendido nada de estas fotos (aunque sus parámetros se ajustaron mirándolas).

### Las listas del dataset

El dataset de Kaggle tiene 2000 fotos (1600 de `train` y 400 de `val`), pero muchas están repetidas o son casi iguales (fotogramas seguidos del mismo vídeo, la misma foto con otro tamaño…). Por eso el equipo hizo una sola vez tres listas, que están en `notebooks/` y aplica el 07:

| Lista | Qué dice |
|---|---|
| `duplicados_dataset.txt` | Las 1307 fotos que se quitan: las repetidas y las 8 defectuosas (`0000114` a `0000121` de `train`) |
| `renumeracion.csv` | El nombre seguido que recibe cada una de las 693 fotos que quedan (el 07 lo usa para comprobar que todo coincide) |
| `reparto_escenas.csv` | En qué parte (`train` o `val`) y con qué nombre queda cada foto. Las fotos se agruparon en escenas y cada escena entera fue a `train` o a `val`, para que en validación no haya fotos casi iguales a las de entrenamiento |

No hace falta rehacerlas. Si algún día cambian, hay que subir las listas nuevas a Git y que todo el equipo vuelva a ejecutar el 07.

### Modelo YOLO actual

Entrenado el 09-12-2026 con *1. Entrenar* del 02: `yolo11n.pt`, las 2000 fotos de Kaggle tal cual (`imagenes_kaggle/`, 1600 `train` / 400 `val`), `imgsz=640`, `epochs=100`, `batch=16`, aumentos `degrees=10`, `perspective=0.0005`, `hsv_v=0.4` y mosaico. Son los mismos parámetros que el modelo del 17-11-2026, y sale **exactamente el mismo resultado**. Tardó 19 minutos con una RTX 4060.

| | Precisión | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Última época (100, también la mejor) | 0,990 | 0,983 | 0,992 | 0,809 |
| `best.pt` en las 400 fotos de `val` de Kaggle (sección 2 del 02) | 0,991 | 0,983 | 0,992 | 0,810 |

Estas métricas salen tan altas porque en Kaggle muchas fotos de `val` son casi iguales a otras de `train`: no dicen cómo iría YOLO con fotos nuevas.

Al predecir, el 03, el 04 y *3. Probar el modelo* del 02 usan **TTA** (`augment=True`): YOLO mira cada foto también volteada y a otras escalas, y junta las cajas (ver el historial).

### Historial: pruebas anteriores con YOLO (08-12-2026)

Antes, YOLO se entrenaba con el dataset limpio (552 `train` / 141 `val`), y se probaron varias cosas midiendo con el 04 en `val` (384 palabras). Las carpetas de esos modelos se borraron el 09-12-2026; quedan las conclusiones:

| Modelo (entrenado con) | Detección | Lectura (de las detectadas) | **Total** |
|---|---|---|---|
| `yolo11n`, 640 px (552 limpias) | 222 (57,8 %) | 93 de 222 (41,9 %) | **93 (24,2 %)** |
| a) 960 px, `batch=8` | 241 (62,8 %) | 111 de 241 (46,1 %) | **111 (28,9 %)** |
| b) `yolo11s` | 243 (63,3 %) | 103 de 243 (42,4 %) | **103 (26,8 %)** |
| c) más aumentos (`scale=0.7`, `mixup=0.1`) | 223 (58,1 %) | 92 de 223 (41,3 %) | **92 (24,0 %)** |
| a) 960 px, con TTA | 256 (66,7 %) | 123 de 256 (48,0 %) | **123 (32,0 %)** |
| 960 px con 1692 fotos (Kaggle menos las parecidas a `val`), con TTA | — | — | **121 (31,5 %)** |
| 640 px con las 693 sin repetidas y el reparto de Kaggle (461 / 232), con TTA | 361 (94,0 %) | 123 de 361 (34,1 %) | **123 (32,0 %)** |

- **Ruido de un reentreno:** reentrenar casi igual (prueba c) ya mueve unas 20 palabras en cada sentido, así que solo cuentan las diferencias mayores.
- **TTA** gana 12 palabras con el mismo modelo (mejoran 21, empeoran 9). Como no reentrena y siempre da lo mismo, la mejora es real: **se usa**.
- **Más fotos repetidas no ayudan:** las 1140 fotos de más de la prueba de 1692 son las que `duplicados_dataset.txt` marca como repetidas.
- **Confianza de YOLO:** con 0,15 o 0,10 en vez de 0,25 encuentra pocas palabras más y muchas zonas sin palabra; el total no cambia. Se deja 0,25.
- **Repartir lo leído** cuando una caja junta varias palabras casi no sirve (+6), porque el 03 lee una sola línea y casi nunca deja el espacio entre palabras. No se usa.
- El último modelo de la tabla (461 / 232) detecta mucho más porque 94 de las 141 fotos de `val` estaban en su `train`.

## Cómo se lee el Braille (notebook 03)

| Sección | Qué hace |
|---|---|
| 1. Cargar la imagen y YOLO | YOLO encuentra las zonas con Braille (una por palabra), con TTA (`augment=True`) |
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

Además da la tasa de error de caracteres (CER: letras cambiadas, de más o de menos, entre las letras de la palabra), una tabla de aciertos según la longitud de la palabra y los errores más repetidos. Marca las imágenes que tienen una foto casi igual en `train` (con la huella del 07) y da el acierto con y sin ellas. Guarda cada palabra con lo leído en `notebooks/evaluacion_val.csv` (o `evaluacion_train.csv`).

Medidas el 09-12-2026 con el modelo YOLO actual (las 2000 fotos de Kaggle, 640 px, con TTA) en el dataset limpio (552 `train` / 141 `val`). **YOLO había visto casi todas estas fotos al entrenar** (ver *Con qué datos se entrena y se evalúa*), así que la detección no es una medida justa de YOLO; la de **lectura** sí lo es del 03.

| Parte | Palabras | Detección (YOLO) | Lectura (de las detectadas) | **Total** | CER total | CER de la lectura |
|---|---|---|---|---|---|---|
| `val` (139 fotos) | 384 | 384 (100,0 %) | 145 de 384 (37,8 %) | **145 (37,8 %)** | 43,5 % | 43,5 % |
| `train` (552 fotos) | 2337 | 2327 (99,6 %) | 1212 de 2327 (52,1 %) | **1212 (51,9 %)** | 53,7 % | 53,5 % |

En `val` hay 141 fotos, pero en 2 (`0000591` y `0000635`) la etiqueta de Kaggle tiene el polígono sin la palabra, así que no se evalúan. Ninguna foto de `val` tiene una casi igual en `train` (del dataset limpio).

Según la longitud de la palabra:

| Letras | `val`: palabras | acertadas | CER | `train`: palabras | acertadas | CER |
|---|---|---|---|---|---|---|
| 1 | 23 | 0 (0,0 %) | 147,8 % | 584 | 470 (80,5 %) | 30,8 % |
| 2–3 | 134 | 33 (24,6 %) | 77,1 % | 819 | 404 (49,3 %) | 54,3 % |
| 4–6 | 143 | 49 (34,3 %) | 50,4 % | 609 | 209 (34,3 %) | 60,2 % |
| 7 o más | 84 | 63 (75,0 %) | 15,3 % | 325 | 129 (39,7 %) | 51,0 % |

En `train` una cuarta parte de las palabras son letras sueltas (tarjetas del abecedario), que se leen bien; por eso `train` sale mejor. En `val` las 23 letras sueltas fallan todas: 18 son la `t` de una misma escena difícil (11 fotos, como `0000570`: puntos diminutos y borrosos sobre fondo rojo, en diagonal).

**Pruebas anteriores con el recorte** (con modelos de YOLO anteriores): ampliar la caja antes de recortar (`MARGEN = 0.08`) o solo por los lados (`MARGEN_X` 0,3 y 0,6) estropeaba más palabras de las que arreglaba, porque se cuelan puntos de la palabra de al lado y las palabras verticales dejan de girarse. Con el modelo actual, `MARGEN = 0.08` tampoco mejora (ver *Análisis de los fallos de lectura*). Se deja `MARGEN = 0`.

### Análisis de los fallos de lectura (09-12-2026)

**Objetivo: al menos un 50 % de palabras acertadas.** En `val` no se llega (37,8 %); en `train` sí (51,9 %), pero ayudan las 584 letras sueltas. Como YOLO encuentra todas las palabras de `val`, todos los fallos son de lectura (el 03).

Cada palabra detectada y mal leída se clasificó automáticamente comparando lo leído con la palabra real y contando los puntos que encuentra el 03 frente a los que tendría la palabra escrita letra a letra:

| Tipo de fallo | `val` | `train` |
|---|---|---|
| **Faltan muchos puntos** (menos del 60 %): la binarización o la detección de puntos los pierde | 91 | 274 |
| **Celdas mal montadas**: están más o menos los puntos que tocan, pero se reparten mal en filas, columnas o celdas | 56 | 483 |
| **Letras parecidas**: una sola letra cambiada (un punto de menos, de más o movido) | 27 | 116 |
| **Espacio de más** dentro de la palabra (falta una celda en medio) | 16 | 16 |
| **Faltan celdas en un extremo** aunque la caja de YOLO cubre la palabra entera | 14 | 17 |
| Signos de puntuación o números donde no hay | 9 | 58 |
| No lee nada | 8 | 81 |
| Sobran muchos puntos (ruido) | 10 | 16 |
| Otros (palabra de una celda como *you* leída como letra, caja de YOLO que corta la palabra, celdas de más, girada...) | 8 | 54 |
| **Total** | **239** | **1115** |

- **Faltan puntos:** es el fallo principal en `val` y se concentra en pocas escenas difíciles. Por ejemplo, en 11 fotos de una misma escena (como `0000570`) los puntos son diminutos y borrosos, sobre fondo rojo y en diagonal: la binarización se queda con bordes y sombras.
- **Celdas mal montadas:** es el fallo principal en `train`. En 327 de las 483, lo leído tiene más letras que la palabra: se cuelan puntos de ruido o una celda se parte en dos. También hay palabras en Braille contraído con **contracciones de dos celdas**, que el 03 no conoce ("Sentences" → "Sentes").
- **Letras parecidas:** sumando todas las palabras mal leídas, la mayoría de letras cambiadas tienen a la vez puntos de más y de menos, o los mismos puntos en otro sitio (fila o columna mal asignada). Que falte o sobre un solo punto es menos frecuente.
- **El método Khanam** casi nunca acierta cuando gana: de las palabras bien leídas, solo 1 en `val` y 1 en `train` salen de él.

**Propuestas medidas (NO aplicadas en el 03)**, cada una por separado, con las mismas cajas de YOLO (diferencia frente a la lectura actual: 145 en `val`, 1212 en `train`):

| Propuesta | Qué cambia en el 03 | `val` | `train` |
|---|---|---|---|
| 1. **Solo el método de la rejilla** | `leer_zona` deja de probar Khanam | 146 (+1: mejoran 2, empeoran 1) | 1223 (+11: mejoran 12, empeoran 1) |
| 2. **Probar siempre las 4 binarizaciones** | `leer_zona_opciones` las prueba todas y, si empatan, se queda con la que usa más puntos | 148 (+3: 6 / 3) | 1216 (+4: 26 / 22) |
| 3. **Corregir con un diccionario de inglés** | Si lo leído no está en `/usr/share/dict/american-english`, se cambia por la palabra a un solo cambio (cambiar una letra cuesta los puntos en que se diferencian; una celda de más o de menos, 3); si hay empate, no se cambia | 147 (+2: 5 / 3) | 1218 (+6: 30 / 24) |
| 1 + 3 | Las dos a la vez | 148 (+3: 7 / 4) | 1228 (+16: 41 / 25) |
| Recuperar puntos dudosos una celda más allá de cada extremo | `leer_celdas_rejilla` | 145 (0) | 1212 (0: 1 / 1) |
| `MARGEN = 0.08` | `recortar` | 144 (−1: 10 / 11) | 1190 (−22: 41 / 63) |
| `LADO = 48` (más resolución) | `recortar` | 138 (−7: 7 / 14) | 1185 (−27: 43 / 70) |

**Decisión (09-12-2026): no se aplica ninguna**; el 03 sigue con los dos métodos (Khanam y rejilla) y sin diccionario.

Ninguna se acerca al 50 % en `val` (harían falta 47 palabras más). La 1 es la más segura: casi no estropea nada y simplifica el 03. La 2 está dentro de lo que se mueve por azar en `train` y hace el 03 unas 3 veces más lento. La 3 cambia una decisión del proyecto (el 03 no usa listas de palabras) y estropea palabras británicas o nombres ("honour" → "honor", "nessie" → "tessie"). Para llegar al 50 % harían falta cambios más grandes, que no se han medido:
- una detección de puntos que aguante fotos pequeñas y borrosas, por ejemplo un modelo entrenado para encontrar puntos o celdas (no hay etiquetas de puntos: habría que hacerlas);
- las contracciones de dos celdas del Braille inglés (UEB).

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

## Red neuronal: CRNN y sistema híbrido (notebooks 05, 06 y 08)

La CRNN lee el recorte de **una palabra**. Una CNN saca las características de la imagen (en gris, 48 × 256 px), una LSTM bidireccional la recorre de izquierda a derecha y la pérdida **CTC** permite entrenar solo con el texto de la palabra, sin saber dónde está cada letra. El código está en `notebooks/lector_crnn.py`. El **híbrido** (06) usa YOLO para encontrar las palabras (con TTA, como el 03) y la CRNN para leerlas.

**Cómo se mide.** El 08 hace con la CRNN lo mismo que el 04 con la visión clásica:
- usa las mismas fotos de `imagenes_limpias/`;
- empareja cada palabra real con la caja que más se solapa con ella (IoU ≥ 0,5);
- normaliza igual: minúsculas, sin espacios en los extremos y sin `#`.

Con `METODO = "cajas_reales"` la CRNN lee las cajas de la etiqueta, que es lo mejor que podría leer con una detección perfecta. Con `"hibrido"` lee las cajas de YOLO.

El 06 da sus cifras de dos formas: exacta (el texto idéntico, la métrica original del notebook) y como el 04. Además, en el 06 cada caja de YOLO solo sirve para una palabra, mientras que en el 04 y el 08 puede servir para varias. Con el YOLO actual eso solo cambia 2 de las 2337 palabras de `train` y ninguna de `val`.

### Mejoras de la CRNN (09-12-2026)

**Diagnóstico.** Con la CRNN tal como llegó, el híbrido acertaba 33 de las 384 palabras de `val` (8,6 %), y con las cajas reales, 32 (8,3 %). YOLO encuentra todas las palabras, así que **el problema era la red, no YOLO**. En `train` acertaba el 61 %: memorizaba sus palabras, pero no sabía leer palabras nuevas, y solo el 48 % de las palabras de `val` aparece en `train`.

Cada mejora se entrenó con el 05 (60 épocas) y se midió con el 08 en `val`. Las cifras son palabras acertadas de 384, calculadas igual que en el 04:

| Prueba | Cajas reales | Híbrido | ¿Se usa? |
|---|---|---|---|
| Antes | 32 (8,3 %) | 33 (8,6 %) | — |
| El mismo 05 otra vez, para ver el ruido | 36 | 34 | — |
| a) Entrenar en minúsculas y sin `#` | 22 | 19 | Sola, no |
| b) Más fotos: las de Kaggle que no se parecen a `val` | 120 | 117 | Sí |
| **a) + b)** | **171** | **164** | **Sí** |
| c) 100 épocas en vez de 60 | — | — | No se entrenó (ver abajo) |
| d) Recortar con un 5 % de margen al leer (modelo a + b) | 160 | 149 | No |
| d) Lo mismo con un 10 % | 129 | 125 | No |

- **Ruido.** El entrenamiento en la GPU no es determinista: con la misma semilla, el resultado cambia unas 3 a 5 palabras de `val`.
- **b) Más fotos.**
  - Se añaden al `train` de la CRNN las fotos de Kaggle, tanto de su `train` como de su `val`, cuya huella (la del 07) está a más de 0,16 de **todas** las fotos de `val` del dataset limpio. Se quitan las que ya son exactamente una foto del `train` limpio.
  - Son 1146 fotos con 6427 palabras: el `train` de la red pasa de 2337 a 8764 palabras. El entrenamiento pasa de 5 a unos 14 minutos.
  - Ninguna está cerca del límite: la más parecida a `val` está a 0,215. Tampoco traen ninguna palabra nueva. Son las mismas escenas de `train` con otros colores, encuadres o tamaños, y para la red funcionan como aumento de datos.
  - No es una fuga de `val`: también mejoran las palabras que no aparecen en ninguna foto de entrenamiento, que pasan de 3–6 a 45 aciertos de 201.
- **a) Minúsculas y sin `#`.**
  - Sola, empeora. En Braille la mayúscula y el número llevan una celda propia delante, que se ve en la foto. Si se quitan del texto, la red tiene que aprender a no escribir nada para esas celdas y a leer `c` como `3` según la celda anterior, y con tan pocos datos no lo consigue.
  - Con las fotos de la b), ayuda mucho, porque cada letra deja de repartirse entre mayúscula y minúscula. Mejoran tanto las palabras con mayúscula (de 18 a 40 de 87) como el resto (de 102 a 131 de 297).
- **c) Más épocas.** Solo tenía sentido si el CER de `val` seguía bajando al final. Con a + b, el mejor CER llega hacia la época 38–40 y después se queda plano, mientras la pérdida de `train` sigue bajando porque la red empieza a memorizar. Por eso no se entrenó.
- **d) Margen al leer.** Empeora siempre. Al entrenar, la caja se mueve al azar tanto hacia fuera como hacia dentro, así que la red está acostumbrada a la caja exacta. Además, con margen entra fondo, y al reescalar a 48 px de alto los puntos quedan más pequeños.

En el 05 quedan `MINUSCULAS = True` y `MAS_FOTOS_KAGGLE = True` (sección 1). La red no cambia.

### Resultados: visión clásica frente a la CRNN y el híbrido

El modelo final se entrenó con el 05 el 09-12-2026 con a + b: 60 épocas, mejor época la 38, 13 minutos con una RTX 4060. La visión clásica se mide con el 04 y la CRNN con el 08, con la misma normalización. *Antes* es la CRNN tal como llegó.

| `val` (139 fotos, 384 palabras) | Detección | Lectura (de las detectadas) | **Total** |
|---|---|---|---|
| Visión clásica (03 + 04) | 384 (100 %) | 145 (37,8 %) | **145 (37,8 %)** |
| CRNN con las cajas reales, antes | cajas de la etiqueta | 32 (8,3 %) | **32 (8,3 %)** |
| CRNN con las cajas reales, después | cajas de la etiqueta | 177 (46,1 %) | **177 (46,1 %)** |
| Híbrido YOLO + CRNN, antes | 384 (100 %) | 33 (8,6 %) | **33 (8,6 %)** |
| Híbrido YOLO + CRNN, después | 384 (100 %) | 159 (41,4 %) | **159 (41,4 %)** |

| `train` (552 fotos, 2337 palabras) | Detección | Lectura (de las detectadas) | **Total** |
|---|---|---|---|
| Visión clásica (03 + 04) | 2327 (99,6 %) | 1212 de 2327 (52,1 %) | **1212 (51,9 %)** |
| CRNN con las cajas reales, antes | cajas de la etiqueta | 1441 (61,7 %) | **1441 (61,7 %)** |
| CRNN con las cajas reales, después | cajas de la etiqueta | 2267 (97,0 %) | **2267 (97,0 %)** |
| Híbrido YOLO + CRNN, antes | 2327 (99,6 %) | 1417 de 2327 (60,9 %) | **1417 (60,6 %)** |
| Híbrido YOLO + CRNN, después | 2327 (99,6 %) | 2234 de 2327 (96,0 %) | **2234 (95,6 %)** |

Al leer las tablas, ten en cuenta que:

- En `val` el híbrido acierta 159 palabras, 14 más que la visión clásica, pero no llega al 50 %. En la prueba a + b, con el mismo código y otro entrenamiento, acertó 164, así que la ventaja sobre la visión clásica se mantiene.
- En `train` la comparación no es justa: la CRNN se ha entrenado con esas fotos y con copias suyas de Kaggle, y la visión clásica no aprende nada de ellas.
- Como pasa con el 03, la CRNN también usa `val` para decidir algo: el 05 se queda con la época de menor CER en `val`. Las cifras de detección salen tan altas porque YOLO había visto casi todas estas fotos (ver *Con qué datos se entrena y se evalúa*).
- La CRNN es muy sensible al borde de la caja. El 05 y el 06 recortan la caja real 1 píxel más ancha y más alta que el 08, y aciertan 170 y 171 en vez de 177.
- **Los dos métodos se complementan.** De las 384 palabras de `val`, 101 las aciertan los dos, 44 solo la visión clásica, 58 solo el híbrido y 181 ninguno. Si se supiera elegir bien qué método usar en cada palabra, se llegaría a 203 (52,9 %). Pero no se ha probado ninguna regla para elegir, por ejemplo usar la confianza de la CRNN.

## Estructura

```
Braille_Proyecto/
├── README.md
├── environment.yml                     librerías del entorno "vision"
├── imagenes_kaggle/Braille/            las 2000 fotos de Kaggle tal cual, para entrenar YOLO: images/,
│                                       labels/ (YOLO) y data.yaml (se crea con el notebook 01, no está en Git)
├── imagenes_limpias/                   el dataset limpio del equipo, para el 03 y el 04 (no está en Git)
│   ├── dataset_letras/                 letras Braille A–Z, de Kaggle (opcional, notebook 01)
│   └── dataset_palabras/Braille/       fotos de palabras Braille (notebook 07): images/, labels/ (YOLO),
│                                       labels_original/ (de Kaggle, con el texto) y data.yaml
├── modelo_yolo/                        (se crea con el notebook 02, no está en Git)
│                                       pesos (weights/best.pt), métricas y gráficas del entrenamiento
├── modelo_crnn/                        (se crea con el notebook 05, no está en Git)
│                                       pesos y alfabeto de la CRNN (best.pt) e historial (best.json)
└── notebooks/
    ├── configuracion.py                librerías comunes y rutas del proyecto
    ├── 01_descargar_datasets.ipynb     descarga Kaggle y prepara imagenes_kaggle/
    ├── 02_deteccion_yolo.ipynb         entrena y prueba YOLO
    ├── 03_lectura_braille.ipynb        lectura completa: YOLO + visión clásica
    ├── 04_evaluacion_val.ipynb         palabras acertadas por el 03
    ├── 05_red_neuronal_crnn.ipynb      entrena la red CRNN que lee una palabra
    ├── 06_Hibrido_YOLO_crnn.ipynb      lectura completa: YOLO + CRNN, y su evaluación
    ├── 08_evaluacion_redes.ipynb       palabras acertadas por la CRNN, como el 04 (escribe evaluacion_redes_*.csv)
    ├── lector_crnn.py                  código de la CRNN: datos, red, entrenamiento, lectura y evaluación
    ├── 07_preparar_dataset.ipynb       crea imagenes_limpias/ con las listas del equipo (Run All)
    ├── evaluacion_val.csv              cada palabra con lo leído (lo escribe el 04; también evaluacion_train.csv)
    ├── duplicados_dataset.txt          fotos de Kaggle que se quitan
    ├── renumeracion.csv                nombres seguidos después de quitarlas (el 07 lo usa para comprobar)
    └── reparto_escenas.csv             parte (train/val) y nombre final de cada foto
```

### `notebooks/configuracion.py`

Reúne las librerías que usan varios notebooks (`Path`, `cv`, `np`, `plt`) y todas las rutas del proyecto (`RAIZ`, `IMAGENES`, `DATASET_LETRAS`, `DATASET_PALABRAS`, `DATASET_YOLO`, `DATASET_KAGGLE`, `MODELO`, `PESOS`). Cada notebook lo carga en su primera celda con `from configuracion import *`; no hay que ejecutarlo a mano.

Si cambias una carpeta de sitio, solo hay que tocar este archivo. Después, **reinicia el kernel** de los notebooks abiertos (*Restart*) para que lo vuelvan a leer.

### Qué no está en Git

No se suben al repositorio, porque ocupan mucho y se regeneran con los notebooks 01, 07, 02 y 05:
- los datasets (`imagenes_kaggle/` e `imagenes_limpias/`);
- los modelos entrenados (`modelo_yolo/`, y cualquier otra carpeta `modelo_yolo*/`, y `modelo_crnn/`);
- la foto que guarda el 06 (`notebooks/resultado_braille.png`);
- los pesos (`*.pt`; `notebooks/yolo11n.pt` lo descarga YOLO solo al entrenar);
- las cachés de YOLO (`*.cache`) y los `.zip`.

## Problemas frecuentes

- **No aparece el kernel `vision`:** comprueba que el entorno existe (`conda env list`) y recarga VS Code (*Developer: Reload Window*).
- **`ModuleNotFoundError: No module named 'configuracion'`:** el notebook no se está ejecutando desde `notebooks/`. Ábrelo desde esa carpeta; en VS Code es el comportamiento por defecto.
- **Kaggle pide iniciar sesión o da error 403:** crea una cuenta en [kaggle.com](https://www.kaggle.com), acepta las condiciones de cada dataset en su página y descarga tu token (*Settings → API → Create New Token*) en `~/.kaggle/kaggle.json`. No guardes el token en el repositorio.
- **Tengo el dataset en `imagenes/`:** hasta el 08-12-2026 la carpeta se llamaba así. Renómbrala a `imagenes_limpias/` y vuelve a ejecutar el 07, que también actualiza la ruta de `data.yaml`. También puedes borrarla y ejecutar el 07, que crea el dataset de nuevo.
- **El 07 dice `Faltan [...] en la carpeta notebooks/`:** haz `git pull` para tener las tres listas del equipo.
- **El 07 dice ❌ ALGO NO CUADRA:** no toques nada y avisa al grupo. Comprueba antes que tienes las listas al día (`git pull`).
- **No tengo GPU NVIDIA:** en `02_deteccion_yolo.ipynb`, cambia `device=0` por `device="cpu"` en las celdas *Entrenar*, *Resultados* (la que mide `best.pt`) y *Probar el modelo*. El entrenamiento en CPU puede tardar horas. Los notebooks 03 y 04 ya eligen la CPU solos.
- **El 02 no encuentra `data.yaml`:** falta preparar `imagenes_kaggle/`. Ejecuta el notebook 01 (opción B y *Etiquetas de YOLO y `data.yaml`*).
- **El entrenamiento se queda parado al empezar:** en la celda *Entrenar*, cambia `workers=2` por `workers=0`.
- **`CUDA out of memory` al entrenar:** baja `batch=16` a `batch=8`.
- **`FileNotFoundError` con `best.pt` o `results.csv`:** el modelo aún no está entrenado. En el notebook 02, pon `ENTRENAR = True` y ejecuta *1. Entrenar*.
- **`FileNotFoundError` con `modelo_crnn/best.pt` en el 06 o el 08:** la CRNN aún no está entrenada. Ejecuta el 05 (*Run All*).
- **`IndexError` al cambiar `INDICE`:** el número está fuera de rango. Con el dataset del equipo va de 0 a 692.
- **El 04 da cifras distintas a las de *Resultados*:** comprueba que YOLO está entrenado con `imagenes_kaggle/` (el 02 de ahora), que el dataset limpio da ✅ en el 07 y que `PARTE` es la misma. Las *Cifras antiguas* y el *Historial* son de otros modelos o repartos y no se pueden comparar.
- **El 04 dice `No encuentro estas celdas en …`:** `NOTEBOOK_LECTURA` tiene que ser `"03_lectura_braille.ipynb"`, y en el 03 tienen que seguir existiendo las celdas `recortar`, `binarizar`, `detectar-puntos`, `rejilla` y `celdas-traduccion`.
- **El ordenador se congela al ejecutar los notebooks:** se ha llenado la RAM. Cada kernel del 03 o del 04 carga PyTorch y YOLO, así que no tengas los dos abiertos a la vez (ni el del 02 después de entrenar). Medido en un portátil de 16 GB, una pasada del 04 usa unos 2 GB, tanto con `val` como con `train`. Antes del 08-12-2026 el 04 llegaba a 8 GB con `train`: en Jupyter, cada figura del 03 se quedaba guardada hasta acabar la celda, aunque se cerrara. Ahora el 04 ejecuta el 03 con `plt.ioff()` y no pasa. En Linux puedes abrir VS Code con un tope de memoria, para que, si se llena, solo se cierre el programa y no se congele todo el equipo: `systemd-run --user --scope -p MemoryMax=10G -p MemorySwapMax=2G code .`
