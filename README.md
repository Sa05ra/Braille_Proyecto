# Proyecto Braille

Repositorio para organizar datasets de imágenes Braille y desarrollar módulos de diagnóstico, corrección, segmentación y traducción.

## Estructura

- `imagenes/buenas/`, `oscuras/`, `borrosas/` y `giradas/`: espacio para imágenes clasificadas por condición.
- `imagenes/etiquetas.csv`: etiquetas propias con las columnas `nombre_imagen,texto_real`.
- `src/descargar_datasets.ipynb`: descarga datasets desde Kaggle.
- `imagenes/dataset_letras/`: destino local del dataset de caracteres Braille.
- `imagenes/dataset_palabras/`: destino local del dataset de Braille para reconocimiento de texto en escenas.
- `src/`: módulos del proyecto.
- `pruebas/`: pruebas separadas por módulo.
- `resultados/`: gráficas y tablas para la memoria.

Las carpetas `dataset_letras` y `dataset_palabras` están excluidas de Git porque contienen los archivos descargados. Los notebooks, el CSV y las carpetas de trabajo restantes sí pueden versionarse.

## Descargar los datasets

Se necesita Python y Jupyter. Instala la dependencia en el mismo entorno que usa el notebook:

```bash
python -m pip install kagglehub jupyterlab
```

Abre `src/descargar_datasets.ipynb` con el directorio de trabajo en la raíz del proyecto. Ejecuta primero las celdas 1 y 2 para importar dependencias y localizar el proyecto. Para el dataset de caracteres, ejecuta la celda 3 y luego la celda 5. Para el dataset de palabras, ejecuta la celda 4 y luego la celda 5. No ejecutes las celdas 3 y 4 una tras otra antes de la descarga: ambas reutilizan las mismas variables. El notebook conserva la estructura de archivos original y copia los datos a la carpeta correspondiente.

Kaggle puede requerir aceptar las condiciones de cada dataset y configurar acceso en el entorno local. No guardes credenciales ni tokens en el notebook ni en el repositorio.

## Desarrollo

Los módulos de `src/` están preparados como estructura inicial. El archivo `environment.yml` está vacío actualmente; cuando se definan las dependencias del proyecto, se podrá completar para crear un entorno Conda reproducible.
