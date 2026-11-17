# Proyecto Braille

Lectura de texto Braille en imágenes: un modelo YOLO detecta las zonas con Braille y un procesamiento clásico (Sobel + Hough) localiza los puntos y los traduce a texto.

## Estructura

```
Braille_Proyecto/
├── imagenes/
│   ├── dataset_letras/          dataset de caracteres Braille (A–Z), descargado de Kaggle
│   └── dataset_palabras/        dataset de palabras Braille en escenas, descargado de Kaggle
├── modelo_yolo/
│   └── yolo_braille/            entrenamiento de YOLO: pesos (weights/best.pt), métricas y gráficas
└── notebooks/
    ├── 01_descargar_datasets.ipynb
    ├── 02_deteccion_yolo.ipynb
    └── 03_lectura_braille.ipynb
```

Los datasets y los pesos (`*.pt`) no se suben a Git: se descargan con el notebook 01 y se generan entrenando con el notebook 02.

## Entorno

```bash
conda env create -f environment.yml
conda activate vision
```

Los notebooks se ejecutan con el kernel `vision` y con `notebooks/` como directorio de trabajo (las rutas son relativas a `../`).

## Orden de uso

1. **`01_descargar_datasets.ipynb`**: descarga los datasets de Kaggle a `imagenes/`.
   Ejecuta las celdas 1 y 2 para importar dependencias y localizar el proyecto. Para el dataset de caracteres, ejecuta la celda 3 y luego la 5. Para el de palabras, la celda 4 y luego la 5. No ejecutes las celdas 3 y 4 una tras otra antes de la descarga: ambas reutilizan las mismas variables.
   Kaggle puede requerir aceptar las condiciones de cada dataset y configurar acceso en el entorno local. No guardes credenciales ni tokens en el notebook ni en el repositorio.
2. **`02_deteccion_yolo.ipynb`**: convierte las etiquetas de `dataset_palabras` al formato YOLO, entrena el modelo (guarda en `modelo_yolo/yolo_braille/`), muestra las métricas y prueba el modelo con una imagen.
3. **`03_lectura_braille.ipynb`**: detecta los puntos Braille (filtros, Sobel, Hough) y los traduce a texto.
