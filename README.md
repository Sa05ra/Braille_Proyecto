# Proyecto Braille

[![Python](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/) [![YOLO11](https://img.shields.io/badge/YOLO-11n-orange.svg)](https://docs.ultralytics.com/) [![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-orange.svg)](https://jupyter.org/)

## Qué hace el proyecto

Lee texto Braille en fotografías y lo convierte en texto. Funciona en dos pasos:

1. **Dónde hay Braille:** YOLO11n encuentra cada palabra de la foto y la rodea con una caja.
2. **Qué pone:** se lee el recorte de cada caja de una de estas dos formas:
   - **visión clásica** (OpenCV): binariza el recorte, detecta los puntos, monta las celdas de 2 × 3 y las traduce letra a letra;
   - **red neuronal CRNN** (PyTorch): lee el recorte entero y devuelve el texto de la palabra.

El dataset son fotos de palabras Braille de Kaggle con su texto. Se mide cuántas palabras completas se leen bien.

**Tecnologías:** Ultralytics YOLO11, PyTorch y CUDA, OpenCV, NumPy, pandas, Matplotlib y Jupyter.

## Probar el proyecto rápido

Para verlo funcionar **sin descargar el dataset ni entrenar nada**:

1. Clona el repositorio e instala el entorno (ver *Instalación*):
   ```bash
   git clone https://github.com/Sa05ra/Braille_Proyecto.git
   cd Braille_Proyecto
   conda env create -f environment.yml
   ```
2. Abre `notebooks/10_demo.ipynb` en VS Code con el kernel **vision**.
3. Pulsa *Run All*. Tarda menos de un minuto, también sin GPU.

La demo lee 10 fotos de `val` (carpeta `demo/`) con los tres métodos y los modelos ya entrenados que están en el repositorio (`modelo_yolo/weights/best.pt` y `modelo_crnn/best.pt`). Las fotos están elegidas para enseñar cada caso (todo bien, falla la caja de YOLO, solo acierta un método, ninguno acierta); el motivo de cada una está en `demo/seleccion.csv`. Son ejemplos: los resultados de verdad son los de la evaluación completa (ver *Resultados*).

## Instalación

**Requisitos:**
- Linux (probado en Ubuntu) con [Miniconda](https://docs.conda.io/en/latest/miniconda.html) o Anaconda.
- Una GPU NVIDIA con CUDA para entrenar YOLO y la CRNN (probado con una RTX 4060 de 8 GB). Sin GPU todo funciona, pero entrenar es muy lento.
- VS Code con las extensiones **Python** y **Jupyter**.
- 1 GB libre en disco e internet, para descargar los datasets y las librerías.

**Pasos:**
1. Clona el repositorio y entra en la carpeta:
   ```bash
   git clone https://github.com/Sa05ra/Braille_Proyecto.git
   cd Braille_Proyecto
   ```
2. Crea el entorno `vision` con todas las librerías (tarda unos minutos):
   ```bash
   conda env create -f environment.yml
   ```
3. Abre la carpeta en VS Code (`code .`), abre un notebook de `notebooks/` y, en **Select Kernel**, elige **Python Environments → vision**.

Kaggle puede pedir iniciar sesión: crea una cuenta en [kaggle.com](https://www.kaggle.com), acepta las condiciones del dataset y guarda tu token (*Settings → API → Create New Token*) en `~/.kaggle/kaggle.json`. No subas el token al repositorio.

## Los notebooks, en orden

Están en `notebooks/`. Cada uno explica al principio qué hace y cómo usarlo. La primera vez, ejecútalos en este orden:

| Orden | Notebook | Qué hace | Tiempo |
|---|---|---|---|
| 1 | `01_descargar_datasets.ipynb` | Descarga de Kaggle las 2000 fotos de palabras y las copia **tal cual** en `imagenes_kaggle/`, con las etiquetas de YOLO y `data.yaml` | Unos minutos |
| 2 | `07_preparar_dataset.ipynb` | Crea el **dataset limpio** del equipo en `imagenes_limpias/` (*Run All*): quita las fotos repetidas y reparte `train`/`val` por escenas. Tiene que acabar con **✅ TODO BIEN** | Unos minutos |
| 3 | `02_deteccion_yolo.ipynb` | Entrena YOLO, enseña sus métricas y lo prueba con una foto | ~20 min entrenando (con GPU) |
| 4 | `03_lectura_braille.ipynb` | Lee una foto con YOLO + **visión clásica** y enseña cada paso | Segundos |
| 5 | `04_evaluacion_val.ipynb` | Cuenta las palabras que lee bien el 03 en `val` (o `train`) | ~2 min (`val`) |
| 6 | `05_red_neuronal_crnn.ipynb` | Entrena la **red neuronal CRNN**, que lee el recorte de una palabra | ~45 min entrenando (con GPU) |
| 7 | `06_Hibrido_YOLO_crnn.ipynb` | **Híbrido**: YOLO encuentra las palabras y la CRNN las lee. Lee una foto y evalúa el sistema completo | Unos minutos |
| 8 | `08_evaluacion_redes.ipynb` | Mide la CRNN igual que el 04 mide el 03 y compara las dos palabra a palabra | ~1 min (`val`) |
| 9 | `09_ver_fallos.ipynb` | Enseña las fotos en las que se equivoca cada método (con los csv del 04 y del 08) y las guarda en `fallo/` | Segundos |
| 10 | `10_demo.ipynb` | **Demo**: lee las 10 fotos de `demo/` con los tres métodos. No necesita el dataset (ver *Probar el proyecto rápido*) | Menos de 1 min |

- **Entrenar:** el 02 y el 05 solo entrenan si se pone `ENTRENAR = True`. Con `False` (como están) *Run All* no entrena: carga el modelo guardado y enseña sus resultados. Entrenar sustituye el modelo anterior.
- El 07 tiene ese número porque es el que el equipo ya usaba para preparar el dataset; hay que ejecutarlo antes del 02.
- El código común de la red está en `notebooks/lector_crnn.py` y el de las rutas en `notebooks/configuracion.py` (cada notebook lo carga con `from configuracion import *`).
- **Si cambias el 03:** el 04 ejecuta sus celdas buscándolas por su identificador (`recortar`, `binarizar`, `detectar-puntos`, `rejilla` y `celdas-traduccion`). No las borres ni las sustituyas por otras.

### Cómo funciona cada parte

**Visión clásica (03).** Recorta cada caja de YOLO y gira las verticales. Después prueba varias binarizaciones y se queda con la que da más manchas con forma de punto. Detecta los puntos, separa los pegados y une los dobles, y monta las celdas con dos métodos (Khanam y una rejilla). Se queda con la lectura más limpia, probando también la zona girada 180°.

**Red neuronal (05 y `lector_crnn.py`).** Es una CRNN:
- una CNN residual con atención de canal (*Squeeze-and-Excitation*) convierte el recorte, en gris y de 48 × 320 px, en 80 columnas de características;
- una LSTM bidireccional las recorre en los dos sentidos;
- la pérdida CTC permite entrenar solo con el texto de la palabra, sin saber dónde está cada letra.

Al leer, se queda con el texto más probable (*beam search*) y hace la media de tres versiones del recorte con distinto contraste.

## Con qué datos se entrena y se evalúa

| Parte | Datos |
|---|---|
| **YOLO** (02) se entrena con | Las 2000 fotos de Kaggle tal cual (`imagenes_kaggle/`): 1600 de `train` para aprender y 400 de `val` para elegir `best.pt` |
| **Visión clásica** (03) | No se entrena. Sus parámetros se ajustaron a mano mirando fotos del dataset |
| **CRNN** (05) se entrena con | Las 552 fotos de `train` del dataset limpio, más 1146 fotos de Kaggle que no se parecen a ninguna de `val` (8764 palabras en total). Elige la mejor época con `val` |
| **Evaluación** (04, 06 y 08) | El dataset limpio (`imagenes_limpias/`): 552 fotos de `train` (2337 palabras) y 141 de `val` (384 palabras) |

**El dataset limpio.** Las 2000 fotos de Kaggle tienen muchas repetidas o casi iguales. El equipo hizo una vez tres listas, que están en `notebooks/` y que aplica el 07:
- `duplicados_dataset.txt`: las 1307 fotos que se quitan;
- `renumeracion.csv`: el nombre nuevo de las 693 que quedan;
- `reparto_escenas.csv`: si cada foto va a `train` o a `val`. Cada escena entera va a una sola parte, para que en `val` no haya fotos casi iguales a las de `train`.

⚠️ Las fotos del dataset limpio salen de esas 2000, así que **YOLO ya las ha visto al entrenar**. Por eso encuentra todas las palabras de `val` y la detección no dice cómo iría con fotos nuevas. Lo que sí se mide de forma justa es la **lectura**.

## Resultados en `val` (384 palabras)

Una palabra cuenta como acertada si lo leído coincide exactamente con la palabra real. Antes de comparar, las dos se pasan a minúsculas y se les quitan el `#` del signo de número y los signos de puntuación de los extremos. La visión clásica se mide con el 04 y la red con el 08.

| Método | Palabras acertadas |
|---|---|
| Visión clásica: YOLO + 03 (notebook 04) | **163 (42,4 %)** |
| Red neuronal con las cajas reales (notebook 08, `METODO = "cajas_reales"`) | **161 (41,9 %)** |
| Híbrido: YOLO + red neuronal (notebook 08, `METODO = "hibrido"`) | **144 (37,5 %)** |
| Límite si en cada palabra se eligiera el método que acierta (clásica o híbrido) | 215 (56,0 %) |

- Medido el 12-12-2026 con los modelos guardados en `modelo_yolo/` y `modelo_crnn/`. Las cifras de la red cambian unas palabras de un entrenamiento a otro.
- La última fila no es un sistema que exista: no hay ninguna regla que elija el método en cada palabra. Solo indica cuánto se podría ganar combinando los dos.
- YOLO encuentra las 384 palabras de `val`, así que todos los fallos son de lectura.
- Los dos métodos fallan en palabras distintas: la clásica y el híbrido aciertan los dos 92 palabras, solo la clásica 71 y solo el híbrido 52.
- Fallos más comunes:
  - escenas con puntos diminutos y borrosos (por ejemplo, la `t` sobre fondo rojo de `0000570`);
  - puntos de ruido que se cuelan;
  - las contracciones del Braille inglés, que ninguno de los dos métodos conoce.
- El 09 enseña estos fallos sobre las fotos.
- Los resultados de cada palabra se guardan en `notebooks/evaluacion_val.csv` (04) y `notebooks/evaluacion_redes_*_val.csv` (08).

## Pruebas que no funcionaron

| Prueba | Por qué no se usa |
|---|---|
| YOLO a 960 px, `yolo11s` o con más aumentos | Con el dataset de entonces la mejora era pequeña o estaba dentro de lo que cambia un reentreno (unas 20 palabras). Con las 2000 fotos de Kaggle, YOLO ya encuentra todas las palabras de `val` |
| Bajar la confianza de YOLO (0,15 o 0,10) | Encuentra muchas zonas sin palabra y el total no cambia |
| Entrenar YOLO con más fotos repetidas | Son las que `duplicados_dataset.txt` quita; no mejora |
| Repartir lo leído cuando una caja junta varias palabras | Casi no gana nada: el 03 casi nunca deja el espacio entre palabras |
| Visión clásica: ampliar la caja antes de recortar (`MARGEN`) o recortar con más resolución (`LADO = 48`) | Estropea más palabras de las que arregla: se cuelan puntos de la palabra de al lado |
| Visión clásica: usar solo la rejilla, probar siempre las 4 mejores binarizaciones o corregir con un diccionario | Ganan 1–3 palabras en `val` (dentro del ruido). El diccionario además estropea nombres y palabras británicas, y el proyecto lee solo con la imagen |
| CRNN (red anterior): entrenar en minúsculas sin añadir más fotos | Con pocos datos empeoraba. Con las fotos extra de Kaggle sí ayuda, y se usa |
| CRNN (red anterior): recortar con un 5 % o un 10 % de margen al leer | Empeoraba porque la red se había entrenado con la caja exacta. La red actual se entrena y lee con el mismo 8 % de margen |

## Estructura

```
Braille_Proyecto/
├── README.md
├── environment.yml                  librerías del entorno "vision"
├── imagenes_kaggle/                 las 2000 fotos de Kaggle, para YOLO (01)
├── imagenes_limpias/                el dataset limpio (07)
├── modelo_yolo/                     YOLO entrenado (02); en Git solo weights/best.pt
├── modelo_crnn/                     CRNN entrenada (05); en Git solo best.pt
├── demo/                            10 fotos de val con sus etiquetas y seleccion.csv (10)
├── fallo/                           fotos de los fallos (09)
└── notebooks/
    ├── 01_descargar_datasets.ipynb … 10_demo.ipynb
    ├── configuracion.py             librerías comunes y rutas del proyecto
    ├── lector_crnn.py               la CRNN: datos, red, entrenamiento, lectura y evaluación
    ├── duplicados_dataset.txt       ┐
    ├── renumeracion.csv             ├ listas del dataset limpio (las usa el 07)
    └── reparto_escenas.csv          ┘
```

**Qué no está en Git.** Las carpetas `imagenes_*` y `fallo/` no se suben porque ocupan mucho y se regeneran con los notebooks 01, 07 y 09. De `modelo_yolo/` y `modelo_crnn/` solo se suben los pesos finales que usa la demo (unos 23 MB); el resto se regenera al entrenar con el 02 y el 05. Tampoco se suben los demás pesos (`*.pt`), los csv de las evaluaciones, las imágenes y PDF generados (salvo las fotos de `demo/`), las figuras de `demo/resultados/`, las cachés ni los `.zip`. Mira `.gitignore`.

## Problemas frecuentes

- **No aparece el kernel `vision`:** comprueba que el entorno existe (`conda env list`) y recarga VS Code (*Developer: Reload Window*).
- **`No module named 'configuracion'`:** el notebook no se ejecuta desde `notebooks/`. Ábrelo desde esa carpeta.
- **El 07 dice que faltan las listas, o ❌ ALGO NO CUADRA:** haz `git pull` para tener las listas al día y vuelve a ejecutarlo. Si sigue fallando, avisa al grupo.
- **`FileNotFoundError` con `best.pt`:** falta entrenar el modelo. Pon `ENTRENAR = True` en el 02 (YOLO) o en el 05 (CRNN).
- **No tengo GPU NVIDIA:** en el 02, cambia `device=0` por `device="cpu"`. Los demás notebooks eligen la CPU solos.
- **`CUDA out of memory` o el entrenamiento se queda parado:** baja `batch` o pon `workers=0`.
- **`IndexError` al cambiar `INDICE`:** va de 0 a 692.
- **El ordenador se congela:** no tengas abiertos a la vez varios kernels que carguen YOLO o PyTorch (03, 04, 06, 08). Una pasada del 04 usa unos 2 GB.
