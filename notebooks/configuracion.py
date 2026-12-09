"""Configuración común de los notebooks: librerías compartidas y rutas del proyecto.

Cada notebook la carga en su primera celda con:

    from configuracion import *

Las librerías que solo usa un notebook (kagglehub, ultralytics, pandas...) se importan en ese notebook.
Si se cambia este archivo con un notebook abierto, hay que reiniciar su kernel para que lo vuelva a leer.
"""

# Librerías comunes (las usan varios notebooks)
from pathlib import Path

import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

# Rutas del proyecto (calculadas desde este archivo, que está en notebooks/)
RAIZ = Path(__file__).resolve().parent.parent

IMAGENES = RAIZ / "imagenes_limpias"                  # el dataset limpio del equipo (notebook 07): lectura (03) y evaluación (04)
DATASET_LETRAS = IMAGENES / "dataset_letras"          # dataset de caracteres (A–Z), de Kaggle
DATASET_PALABRAS = IMAGENES / "dataset_palabras"      # dataset de palabras, de Kaggle
DATASET_YOLO = DATASET_PALABRAS / "Braille"           # images/, labels/, labels_original/ y data.yaml (552 / 141)
DATASET_KAGGLE = RAIZ / "imagenes_kaggle" / "Braille" # las 2000 fotos de Kaggle tal cual, para entrenar YOLO (01 y 02):
                                                      # images/, labels/ (YOLO) y data.yaml (1600 / 400)

MODELO = RAIZ / "modelo_yolo"                         # entrenamiento de YOLO (pesos, métricas y gráficas)
PESOS = MODELO / "weights/best.pt"

# Lo que se carga con "from configuracion import *"
__all__ = ["Path", "cv", "np", "plt",
           "RAIZ", "IMAGENES", "DATASET_LETRAS", "DATASET_PALABRAS", "DATASET_YOLO", "DATASET_KAGGLE",
           "MODELO", "PESOS"]
