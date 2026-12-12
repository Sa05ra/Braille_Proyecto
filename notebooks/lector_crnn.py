# -*- coding: utf-8 -*-
"""
lector_crnn.py - Red neuronal que lee palabras Braille (notebooks 05, 06 y 08)
==============================================================================

La red es una CRNN, que lee el recorte de UNA palabra y devuelve su texto:
  - CNN residual con atención de canal (bloques "Squeeze-and-Excitation"): saca las
    características de la imagen y la convierte en 80 columnas ("instantes") de izquierda a derecha;
  - LSTM bidireccional: recorre esas columnas en los dos sentidos;
  - pérdida CTC: permite entrenar solo con el texto de la palabra, sin saber dónde está cada letra.
Entrada: el recorte en gris, llevado a 48 x 320 píxeles sin deformarlo.

Secciones:
  1. Leer las etiquetas y las palabras (dataset limpio y fotos de Kaggle que no se parecen a val).
  2. Preparar un recorte para la red (CLAHE, tamaño, brillo) y el dataset con aumento de datos.
  3. La red.
  4. Decodificar la salida (voraz o "beam search"), métricas y entrenamiento.
  5. Cargar la red y leer recortes (con TTA: tres versiones del contraste).
  6. Función híbrida: YOLO encuentra las palabras y la CRNN las lee.
  7. Evaluar el sistema completo (con las cajas reales y con las de YOLO).
"""
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ALTO, ANCHO = 48, 320        # tamaño de entrada de la red (las palabras largas caben sin comprimirse tanto)
MARGEN = 0.25                # margen que se guarda alrededor de cada palabra al recortarla para entrenar
MARGEN_YOLO = 0.08           # al leer, la caja se amplía un 8 % por cada lado para no cortar los puntos del borde
PASOS = ANCHO // 4           # nº de instantes que la CNN entrega a la LSTM (80)


# =============================================================================
# 1. LEER LAS ETIQUETAS Y LAS PALABRAS (el mismo lector de etiquetas que los notebooks 01 y 07)
# =============================================================================
def leer_etiqueta(ruta_txt):
    """(polígono, texto) de cada palabra. La primera línea (nº de palabras) se salta sola."""
    palabras = []
    for linea in Path(ruta_txt).read_text(encoding="utf-8", errors="ignore").splitlines():
        if not linea.strip():
            continue
        campos = next(csv.reader([linea]))
        try:
            numeros = [int(float(c)) for c in campos[:-1]]
        except ValueError:
            continue
        if len(numeros) >= 6 and len(numeros) % 2 == 0:
            palabras.append((np.array(numeros).reshape(-1, 2), campos[-1]))
    return palabras


def cargar_palabras(base, parte, etiquetas="labels_original"):
    """
    Lista de palabras etiquetadas de `base/images/<parte>` (parte = "train" o "val").
    Las etiquetas (polígono + texto) están en `base/<etiquetas>/<parte>` ("labels" en la descarga de Kaggle).
    Cada palabra: dict(imagen, caja=(x0, y0, x1, y1), texto). Se descartan las vacías y las ilegibles ("###").
    """
    base = Path(base)
    originales = base / etiquetas / parte
    palabras = []
    for ruta_img in sorted((base / "images" / parte).iterdir()):
        if ruta_img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        ruta_txt = originales / (ruta_img.stem + ".txt")
        if not ruta_txt.exists():
            continue
        for poligono, texto in leer_etiqueta(ruta_txt):
            texto = texto.strip()
            if not texto or texto == "###":
                continue
            x, y, w, h = cv.boundingRect(poligono.astype(np.int32))
            if w < 4 or h < 4:
                continue
            palabras.append(dict(imagen=ruta_img, caja=(x, y, x + w, y + h), texto=texto))
    return palabras


def huella(ruta):
    """Huella de una foto, la misma que en los notebooks 04 y 07: gris ecualizado y reducido
    a 17x16, cada píxel comparado con el de su izquierda (256 bits)."""
    gris = cv.equalizeHist(cv.imread(str(ruta), cv.IMREAD_GRAYSCALE))
    peq = cv.resize(gris, (17, 16), interpolation=cv.INTER_AREA).astype(int)
    return (peq[:, 1:] > peq[:, :-1]).flatten()


def palabras_kaggle_sin_val(origen, base, gemela=0.16):
    """
    Más palabras para entrenar: las de las fotos de Kaggle (`origen`, la carpeta Braille/ de la
    descarga) que NO se parecen a ninguna foto de val del dataset limpio `base` (distancia de
    huella > gemela, como en el 07). Se saltan las que son exactamente una foto del train limpio,
    que ya está. Val no cambia.
    """
    origen, base = Path(origen), Path(base)

    def md5(ruta):
        return hashlib.md5(Path(ruta).read_bytes()).hexdigest()

    def fotos(carpeta):
        return sorted(r for r in carpeta.iterdir() if r.suffix.lower() in (".jpg", ".jpeg", ".png"))

    huellas_val = np.array([huella(r) for r in fotos(base / "images" / "val")])
    ya_en_train = {md5(r) for r in fotos(base / "images" / "train")}
    palabras = []
    for parte in ("train", "val"):
        por_foto = {}
        for p in cargar_palabras(origen, parte, etiquetas="labels"):
            por_foto.setdefault(p["imagen"], []).append(p)
        for ruta, suyas in por_foto.items():
            if md5(ruta) in ya_en_train:
                continue                                    # es exactamente una foto del train limpio
            if (huellas_val != huella(ruta)).mean(axis=1).min() <= gemela:
                continue                                    # se parece a una foto de val
            palabras += suyas
    return palabras


def construir_alfabeto(*listas_de_palabras):
    """Todos los caracteres que aparecen en las etiquetas (la clase 0 de la red es el "blanco" de CTC)."""
    return "".join(sorted({c for lista in listas_de_palabras for p in lista for c in p["texto"]}))


def extraer_recortes(palabras, margen=MARGEN):
    """
    Recorta cada palabra UNA vez (con margen) y la deja en memoria, en gris.
    Devuelve (recortes, cajas): la caja de la palabra dentro de cada recorte. Si una foto no se
    puede leer, sus palabras quedan como None.
    """
    por_imagen = {}
    for i, p in enumerate(palabras):
        por_imagen.setdefault(p["imagen"], []).append(i)
    recortes, cajas = [None] * len(palabras), [None] * len(palabras)
    for ruta, indices in por_imagen.items():
        img = cv.imread(str(ruta), cv.IMREAD_GRAYSCALE)
        if img is None:
            continue
        H, W = img.shape
        for i in indices:
            x0, y0, x1, y1 = palabras[i]["caja"]
            mx, my = int(round((x1 - x0) * margen)), int(round((y1 - y0) * margen))
            a, b, c, d = max(x0 - mx, 0), max(y0 - my, 0), min(x1 + mx, W), min(y1 + my, H)
            if c <= a or d <= b:
                continue
            recortes[i] = img[b:d, a:c].copy()
            cajas[i] = (max(x0, 0) - a, max(y0, 0) - b, min(x1, W) - a, min(y1, H) - b)
    return recortes, cajas


# =============================================================================
# 2. PREPARAR UN RECORTE PARA LA RED Y DATASET CON AUMENTO DE DATOS
# =============================================================================
def realzar_braille(gris):
    """
    CLAHE (ecualización de histograma por zonas): resalta las sombras y los brillos de los
    puntos en relieve aunque la luz no sea igual en toda la palabra.
    """
    clahe = cv.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
    return clahe.apply(gris)


def ajustar(gris, aplicar_clahe=True):
    """
    Recorte gris (uint8) -> matriz float32 de ALTO x ANCHO.
    Aplica CLAHE (si aplicar_clahe), mantiene la proporción (los puntos siguen siendo redondos),
    normaliza el brillo y rellena a la derecha con 0.
    """
    if aplicar_clahe:
        gris = realzar_braille(gris)
    h, w = gris.shape
    nuevo_ancho = max(8, min(ANCHO, int(round(w * ALTO / h))))
    interp = cv.INTER_AREA if h > ALTO else cv.INTER_LINEAR
    r = cv.resize(gris, (nuevo_ancho, ALTO), interpolation=interp).astype(np.float32) / 255.0
    r = (r - r.mean()) / (r.std() + 1e-5)
    lienzo = np.zeros((ALTO, ANCHO), np.float32)
    lienzo[:, :nuevo_ancho] = r
    return lienzo


def _aumentar(g):
    """
    Aumentos de datos para entrenar: cambios suaves de forma, luz y nitidez.
    NUNCA se voltea la imagen: un espejo cambia el significado del Braille.
    """
    h, w = g.shape

    # 1. Giro y escala suaves
    ang = np.random.uniform(-5.0, 5.0)
    esc = np.random.uniform(0.92, 1.08)
    M = cv.getRotationMatrix2D((w / 2, h / 2), ang, esc)
    g = cv.warpAffine(g, M, (w, h), borderMode=cv.BORDER_REPLICATE)

    # 2. Perspectiva leve (como si la cámara estuviera algo inclinada)
    if np.random.rand() < 0.5 and w >= 16 and h >= 12:
        dx, dy = w * 0.04, h * 0.06
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = src + np.random.uniform(-1, 1, (4, 2)).astype(np.float32) * np.float32([dx, dy])
        Mp = cv.getPerspectiveTransform(src, dst)
        g = cv.warpPerspective(g, Mp, (w, h), borderMode=cv.BORDER_REPLICATE)

    # 3. Gamma: sombras del relieve más duras o más suaves
    if np.random.rand() < 0.6:
        gamma = np.random.uniform(0.7, 1.4)
        g = np.power(np.clip(g.astype(np.float32) / 255.0, 0, 1), gamma) * 255.0
    else:
        g = g.astype(np.float32)

    # 4. Contraste y brillo
    g = g * np.random.uniform(0.75, 1.25) + np.random.uniform(-20, 20)

    # 5. A veces, desenfoque
    if np.random.rand() < 0.35:
        g = cv.GaussianBlur(g, (0, 0), np.random.uniform(0.4, 1.2))

    # 6. Ruido gaussiano
    g = g + np.random.normal(0, np.random.uniform(0, 5), g.shape)
    g = np.clip(g, 0, 255).astype(np.uint8)

    # 7. A veces se tapa un trozo pequeño (así la LSTM aprende a apoyarse en las letras de al lado)
    if np.random.rand() < 0.3 and w > 24 and h > 16:
        cw = int(w * np.random.uniform(0.05, 0.12))
        ch = int(h * np.random.uniform(0.15, 0.30))
        cx = np.random.randint(0, max(1, w - cw))
        cy = np.random.randint(0, max(1, h - ch))
        g[cy:cy + ch, cx:cx + cw] = int(np.median(g))

    return g


class PalabrasDataset(Dataset):
    """
    Entrenamiento: cada borde de la caja se mueve al azar (entre un 14 % hacia dentro y un 8 % hacia
    fuera, o al revés), porque YOLO nunca da la caja exacta, y se aplican aumentos.
    Validación: la caja con el mismo margen que al leer (MARGEN_YOLO), sin aumentos.
    """

    def __init__(self, palabras, recortes, cajas, alfabeto, entrenar):
        validos = [i for i, r in enumerate(recortes) if r is not None]
        self.textos = [palabras[i]["texto"] for i in validos]
        self.recortes = [recortes[i] for i in validos]
        self.cajas = [cajas[i] for i in validos]
        self.indice = {c: k + 1 for k, c in enumerate(alfabeto)}      # 0 = blanco CTC
        self.entrenar = entrenar

    def __len__(self):
        return len(self.textos)

    def __getitem__(self, i):
        r, (x0, y0, x1, y1) = self.recortes[i], self.cajas[i]
        H, W = r.shape
        w, h = x1 - x0, y1 - y0

        if self.entrenar:
            # cajas algo más justas o algo más holgadas, como las de YOLO
            nx0 = int(max(0, round(x0 + np.random.uniform(-0.14, 0.08) * w)))
            nx1 = int(min(W, round(x1 + np.random.uniform(-0.08, 0.14) * w)))
            ny0 = int(max(0, round(y0 + np.random.uniform(-0.14, 0.08) * h)))
            ny1 = int(min(H, round(y1 + np.random.uniform(-0.08, 0.14) * h)))
            if nx1 - nx0 >= 8 and ny1 - ny0 >= 8:
                x0, y0, x1, y1 = nx0, ny0, nx1, ny1
        else:
            # en validación, el mismo margen que al leer con YOLO
            mx, my = int(round(w * MARGEN_YOLO)), int(round(h * MARGEN_YOLO))
            x0, y0 = max(0, x0 - mx), max(0, y0 - my)
            x1, y1 = min(W, x1 + mx), min(H, y1 + my)

        sub = r[y0:y1, x0:x1]
        if self.entrenar:
            sub = _aumentar(sub)
        x = torch.from_numpy(ajustar(sub))[None]
        objetivo = torch.tensor([self.indice[c] for c in self.textos[i]], dtype=torch.long)
        return x, objetivo, self.textos[i]


def _semilla_worker(id_worker):
    """Con varios workers, cada uno necesita su propia semilla de numpy (si no, repiten los mismos aumentos)."""
    np.random.seed((torch.initial_seed() + id_worker) % 2 ** 32)


def agrupar(lote):
    """Junta un lote: CTC necesita los textos concatenados y la longitud de cada uno."""
    x = torch.stack([b[0] for b in lote])
    objetivos = torch.cat([b[1] for b in lote])
    longitudes = torch.tensor([len(b[1]) for b in lote], dtype=torch.long)
    return x, objetivos, longitudes, [b[2] for b in lote]


# =============================================================================
# 3. LA RED: CNN RESIDUAL CON ATENCIÓN DE CANAL + LSTM BIDIRECCIONAL
# =============================================================================
class BloqueSE(nn.Module):
    """Atención de canal ("Squeeze-and-Excitation"): da más peso a los canales que más ayudan en cada recorte."""

    def __init__(self, canales, reduccion=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(canales, max(canales // reduccion, 8)),
            nn.ReLU(inplace=True),
            nn.Linear(max(canales // reduccion, 8), canales),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


class BloqueResidual(nn.Module):
    """Bloque residual (dos convoluciones más un atajo que suma la entrada) con atención de canal."""

    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.se = BloqueSE(out_c)
        self.atajo = (
            nn.Sequential(nn.Conv2d(in_c, out_c, 1, bias=False), nn.BatchNorm2d(out_c))
            if in_c != out_c else nn.Identity()
        )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.se(self.bn2(self.conv2(out)))
        return F.relu(out + self.atajo(x), inplace=True)


class CRNN(nn.Module):
    """
    Entrada  (B, 1, 48, 320): imagen en gris de una palabra (con CLAHE).
    CNN      reduce el alto de 48 a 3 y el ancho de 320 a 80 (cada columna es un "instante").
    LSTM     bidireccional de 2 capas (192 por sentido): lee los 80 instantes en los dos sentidos.
    Salida   (B, 80, n_clases): una puntuación por símbolo (y el blanco de CTC) en cada instante.
    """

    def __init__(self, n_clases):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            BloqueResidual(32, 32),
            nn.MaxPool2d(2, 2),                               # 24 x 160

            BloqueResidual(32, 64),
            nn.MaxPool2d(2, 2),                               # 12 x 80

            BloqueResidual(64, 128),
            BloqueResidual(128, 128),
            nn.MaxPool2d((2, 1), (2, 1)),                     # 6 x 80

            BloqueResidual(128, 256),
            BloqueResidual(256, 256),
            nn.MaxPool2d((2, 1), (2, 1)),                     # 3 x 80
        )
        self.proyeccion = nn.Sequential(
            nn.Linear(256 * (ALTO // 16), 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
        )
        self.lstm = nn.LSTM(
            256, 192, num_layers=2, bidirectional=True, batch_first=True, dropout=0.25
        )
        self.drop = nn.Dropout(0.25)
        self.salida = nn.Linear(384, n_clases)

    def forward(self, x):
        f = self.cnn(x)                                       # B, 256, 3, T
        B, C, H, T = f.shape
        f = f.permute(0, 3, 1, 2).reshape(B, T, C * H)        # B, T, 768
        f = self.proyeccion(f)
        f, _ = self.lstm(f)
        return self.salida(self.drop(f))                      # B, T, n_clases


# =============================================================================
# 4. DECODIFICAR LA SALIDA, MÉTRICAS Y ENTRENAMIENTO
# =============================================================================
def _log_sum_exp(a, b):
    """log(exp(a) + exp(b)) sin desbordarse (para sumar probabilidades en logaritmos)."""
    if a == -float("inf"):
        return b
    if b == -float("inf"):
        return a
    m = max(a, b)
    return m + math.log1p(math.exp(-abs(a - b)))


def decodificar_beam(logits, alfabeto, beam_width=10):
    """
    Decodificación CTC con "beam search": en cada instante guarda los `beam_width` textos más
    probables, en vez de quedarse solo con el símbolo más probable. Reduce los errores de una letra.
    """
    log_probs = logits.log_softmax(2).cpu().numpy()
    textos, confianzas = [], []
    n_clases = log_probs.shape[2]

    for b in range(log_probs.shape[0]):
        # haz: texto parcial (tupla de índices) -> (log-prob. acabando en blanco, log-prob. acabando en símbolo)
        haz = {(): (0.0, -float("inf"))}
        for t in range(log_probs.shape[1]):
            nuevo_haz = {}
            lp = log_probs[b, t]
            # solo los símbolos más probables en este instante, para ir más rápido
            top_k = np.argsort(lp)[::-1][:min(beam_width + 2, n_clases)]

            for prefijo, (p_b, p_nb) in haz.items():
                p_total = _log_sum_exp(p_b, p_nb)
                for c in top_k:
                    prob_c = float(lp[c])
                    if c == 0:
                        nb_p_b, nb_p_nb = nuevo_haz.get(prefijo, (-float("inf"), -float("inf")))
                        nb_p_b = _log_sum_exp(nb_p_b, p_total + prob_c)
                        nuevo_haz[prefijo] = (nb_p_b, nb_p_nb)
                    else:
                        ultimo = prefijo[-1] if prefijo else None
                        if c == ultimo:
                            # la misma letra seguida sin blanco en medio: el texto no cambia
                            nb_p_b, nb_p_nb = nuevo_haz.get(prefijo, (-float("inf"), -float("inf")))
                            nb_p_nb = _log_sum_exp(nb_p_nb, p_nb + prob_c)
                            nuevo_haz[prefijo] = (nb_p_b, nb_p_nb)

                            # la misma letra después de un blanco: es una letra repetida
                            nuevo_pref = prefijo + (int(c),)
                            nb_p_b2, nb_p_nb2 = nuevo_haz.get(nuevo_pref, (-float("inf"), -float("inf")))
                            nb_p_nb2 = _log_sum_exp(nb_p_nb2, p_b + prob_c)
                            nuevo_haz[nuevo_pref] = (nb_p_b2, nb_p_nb2)
                        else:
                            nuevo_pref = prefijo + (int(c),)
                            nb_p_b, nb_p_nb = nuevo_haz.get(nuevo_pref, (-float("inf"), -float("inf")))
                            nb_p_nb = _log_sum_exp(nb_p_nb, p_total + prob_c)
                            nuevo_haz[nuevo_pref] = (nb_p_b, nb_p_nb)

            # se quedan solo los `beam_width` mejores
            ordenados = sorted(
                nuevo_haz.items(),
                key=lambda kv: _log_sum_exp(kv[1][0], kv[1][1]),
                reverse=True,
            )
            haz = dict(ordenados[:beam_width])

        mejor_pref, (p_b, p_nb) = max(
            haz.items(), key=lambda kv: _log_sum_exp(kv[1][0], kv[1][1])
        )
        log_prob_total = _log_sum_exp(p_b, p_nb)
        # confianza: probabilidad media por letra
        conf = float(math.exp(log_prob_total / max(len(mejor_pref), 1)))
        textos.append("".join(alfabeto[k - 1] for k in mejor_pref))
        confianzas.append(min(max(conf, 0.0), 1.0))

    return textos, confianzas


def decodificar(logits, alfabeto, beam_width=10):
    """Salida de la red -> (textos, confianzas). Con beam_width > 1 usa beam search; si no, la
    decodificación voraz (el símbolo más probable en cada instante, quitando repetidos y blancos)."""
    if beam_width and beam_width > 1:
        return decodificar_beam(logits, alfabeto, beam_width=beam_width)

    prob, idx = logits.softmax(2).max(2)
    textos, confianzas = [], []
    for b in range(idx.shape[0]):
        anterior, letras, ps = 0, [], []
        for t in range(idx.shape[1]):
            k = int(idx[b, t])
            if k != 0 and k != anterior:
                letras.append(alfabeto[k - 1])
                ps.append(float(prob[b, t]))
            anterior = k
        textos.append("".join(letras))
        confianzas.append(float(np.mean(ps)) if ps else 0.0)
    return textos, confianzas


def distancia_edicion(a, b):
    """Letras que hay que cambiar, añadir o quitar para pasar de a a b (distancia de Levenshtein)."""
    previa = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        actual = [i]
        for j, cb in enumerate(b, 1):
            actual.append(min(previa[j] + 1, actual[j - 1] + 1, previa[j - 1] + (ca != cb)))
        previa = actual
    return previa[-1]


def normalizar(texto):
    """Para comparar: minúsculas, sin espacios en los extremos y sin el "#" del signo de número."""
    return texto.strip().lower().replace("#", "")


def acierto_normalizado(predichos, reales):
    """Fracción de palabras bien leídas comparando con normalizar()."""
    return float(np.mean([normalizar(p) == normalizar(r) for p, r in zip(predichos, reales)])) if reales else 0.0


def metricas(predichos, reales):
    """(CER, palabras exactas). CER = errores de letra / letras reales (menor es mejor)."""
    errores = sum(distancia_edicion(p, r) for p, r in zip(predichos, reales))
    caracteres = max(sum(len(r) for r in reales), 1)
    acierto = float(np.mean([p == r for p, r in zip(predichos, reales)])) if reales else 0.0
    return errores / caracteres, acierto


def elegir_dispositivo(dispositivo=None):
    """La GPU si la hay; si no, la CPU."""
    return torch.device(dispositivo) if dispositivo else torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def evaluar(modelo, cargador, alfabeto, dispositivo, beam_width=1):
    """Lee todo un cargador y devuelve (CER, palabras exactas, leídos, reales)."""
    modelo.eval()
    predichos, reales = [], []
    for x, _, _, textos in cargador:
        p, _ = decodificar(modelo(x.to(dispositivo)).cpu(), alfabeto, beam_width=beam_width)
        predichos += p
        reales += textos
    cer, acierto = metricas(predichos, reales)
    return cer, acierto, predichos, reales


def entrenar(ds_train, ds_val, alfabeto, ruta_pesos, epocas=80, batch=64, lr=1.2e-3, dispositivo=None, workers=0):
    """
    Entrena la CRNN con pérdida CTC, AdamW y OneCycle. Guarda en `ruta_pesos` el modelo con MENOR
    CER de validación (con el alfabeto) y el historial en `<ruta_pesos>.json`. Devuelve el historial.
    """
    dev = elegir_dispositivo(dispositivo)
    ruta_pesos = Path(ruta_pesos)
    ruta_pesos.parent.mkdir(parents=True, exist_ok=True)
    modelo = CRNN(len(alfabeto) + 1).to(dev)
    cargador = DataLoader(ds_train, batch_size=batch, shuffle=True, collate_fn=agrupar,
                          num_workers=workers, worker_init_fn=_semilla_worker,
                          drop_last=len(ds_train) > batch)
    cargador_val = DataLoader(ds_val, batch_size=128, shuffle=False, collate_fn=agrupar, num_workers=workers)
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epocas * len(cargador), pct_start=0.15
    )
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    historial = dict(epoca=[], perdida=[], cer_val=[], acierto_val=[])
    mejor = float("inf")
    print(f"Dispositivo: {dev} | train: {len(ds_train)} palabras | val: {len(ds_val)} | "
          f"parámetros: {sum(p.numel() for p in modelo.parameters()):,}")

    for ep in range(1, epocas + 1):
        t0 = time.time()
        modelo.train()
        total, n = 0.0, 0
        for x, objetivos, longitudes, _ in cargador:
            x = x.to(dev)
            log_probs = modelo(x).log_softmax(2).permute(1, 0, 2)               # T, B, C
            entradas = torch.full((x.size(0),), log_probs.size(0), dtype=torch.long)
            perdida = ctc(log_probs, objetivos, entradas, longitudes)
            opt.zero_grad()
            perdida.backward()
            nn.utils.clip_grad_norm_(modelo.parameters(), 5.0)
            opt.step()
            sched.step()
            total += perdida.item() * x.size(0)
            n += x.size(0)

        # en cada época se decodifica de forma voraz (rápida); en la última, con beam search
        bw = 5 if ep == epocas else 1
        cer, acierto, _, _ = evaluar(modelo, cargador_val, alfabeto, dev, beam_width=bw)
        historial["epoca"].append(ep)
        historial["perdida"].append(total / max(n, 1))
        historial["cer_val"].append(cer)
        historial["acierto_val"].append(acierto)
        marca = ""
        if cer < mejor:
            mejor = cer
            torch.save(dict(estado=modelo.state_dict(), alfabeto=alfabeto, alto=ALTO, ancho=ANCHO), ruta_pesos)
            marca = "  <- mejor"
        print(f"Época {ep:3d}/{epocas}  pérdida {total / max(n, 1):.4f}  CER val {cer:.4f}  "
              f"palabras exactas {acierto:.3f}  ({time.time() - t0:.0f}s){marca}")

    ruta_pesos.with_suffix(".json").write_text(json.dumps(historial))
    return historial


# =============================================================================
# 5. CARGAR LA RED Y LEER RECORTES
# =============================================================================
def cargar_crnn(ruta_pesos, dispositivo=None):
    """Carga los pesos guardados por entrenar(). Devuelve (modelo listo para leer, alfabeto)."""
    dev = elegir_dispositivo(dispositivo)
    ck = torch.load(ruta_pesos, map_location=dev)
    assert (ck["alto"], ck["ancho"]) == (ALTO, ANCHO), (
        f"Los pesos se entrenaron con tamaño {(ck['alto'], ck['ancho'])}, "
        f"pero el código espera {(ALTO, ANCHO)}. Reentrena el modelo."
    )
    modelo = CRNN(len(ck["alfabeto"]) + 1).to(dev)
    modelo.load_state_dict(ck["estado"])
    modelo.eval()
    return modelo, ck["alfabeto"]


def _variantes_tta(recorte_gris):
    """TTA: tres versiones del recorte (CLAHE normal, CLAHE más fuerte y sin CLAHE)."""
    v1 = ajustar(recorte_gris, aplicar_clahe=True)
    # versión 2: CLAHE más fuerte (para puntos muy flojos)
    clahe_fuerte = cv.createCLAHE(clipLimit=3.5, tileGridSize=(4, 4)).apply(recorte_gris)
    v2 = ajustar(clahe_fuerte, aplicar_clahe=False)
    # versión 3: sin CLAHE (para fotos que ya tienen mucho contraste)
    v3 = ajustar(recorte_gris, aplicar_clahe=False)
    return [v1, v2, v3]


@torch.no_grad()
def leer_recortes(modelo, alfabeto, recortes_gris, dispositivo=None, lote=64, tta=True, beam_width=10):
    """
    Recortes en gris (uint8) -> (textos, confianzas).
    Con tta=True hace la media de las probabilidades de las tres versiones antes de decodificar.
    """
    dev = elegir_dispositivo(dispositivo)
    modelo.eval()
    textos, confianzas = [], []
    for i in range(0, len(recortes_gris), lote):
        sub_lote = recortes_gris[i:i + lote]
        if tta:
            variantes = [_variantes_tta(r) for r in sub_lote]
            logits_acum = None
            for v_idx in range(3):
                x = torch.stack([torch.from_numpy(v[v_idx])[None] for v in variantes]).to(dev)
                out = modelo(x).softmax(2).cpu()
                logits_acum = out if logits_acum is None else (logits_acum + out)
            # logaritmo de la media, que es lo que espera decodificar()
            logits_final = torch.log(logits_acum / 3.0 + 1e-8)
        else:
            x = torch.stack([torch.from_numpy(ajustar(r))[None] for r in sub_lote]).to(dev)
            logits_final = modelo(x).cpu()

        t, c = decodificar(logits_final, alfabeto, beam_width=beam_width)
        textos += t
        confianzas += c
    return textos, confianzas


# =============================================================================
# 6. FUNCIÓN HÍBRIDA: YOLO (dónde) + CRNN (qué pone)
# =============================================================================
def ordenar_lectura(palabras):
    """Agrupa las palabras en líneas (por altura) y las ordena de izquierda a derecha."""
    if not palabras:
        return []
    centro_y = lambda p: 0.5 * (p["caja"][1] + p["caja"][3])
    alto_medio = float(np.median([p["caja"][3] - p["caja"][1] for p in palabras]))
    ordenadas = sorted(palabras, key=centro_y)
    lineas = [[ordenadas[0]]]
    for p in ordenadas[1:]:
        if centro_y(p) - np.mean([centro_y(q) for q in lineas[-1]]) > 0.6 * alto_medio:
            lineas.append([p])
        else:
            lineas[-1].append(p)
    resultado = []
    for n, linea in enumerate(lineas):
        for p in sorted(linea, key=lambda q: q["caja"][0]):
            p["linea"] = n
            resultado.append(p)
    return resultado


def leer_braille(imagen_bgr, yolo, crnn, alfabeto, dispositivo=None, confianza=0.25,
                 umbral_texto=0.6, device_yolo=None, tta=True, margen_yolo=MARGEN_YOLO):
    """
    FUNCIÓN HÍBRIDA: foto -> YOLO detecta las palabras -> la CRNN lee cada recorte -> texto.
    Cada caja se amplía `margen_yolo` por cada lado antes de recortar, para no cortar los puntos del borde.
    Devuelve (palabras, texto). Cada palabra: dict(caja, det, texto, conf_texto, dudosa, linea):
    det es la confianza de YOLO, conf_texto la de la CRNN, y dudosa = conf_texto < umbral_texto.
    tta=True: YOLO con TTA (augment=True) y la CRNN con sus tres versiones del recorte.
    """
    gris = cv.cvtColor(imagen_bgr, cv.COLOR_BGR2GRAY)
    H, W = gris.shape
    kw = dict(conf=confianza, verbose=False, augment=tta)
    if device_yolo is not None:
        kw["device"] = device_yolo
    res = yolo.predict(imagen_bgr, **kw)[0]
    cajas = res.boxes.xyxy.cpu().numpy()
    dets = res.boxes.conf.cpu().numpy()

    palabras, recortes = [], []
    for caja, det in zip(cajas, dets):
        bx0, by0, bx1, by1 = float(caja[0]), float(caja[1]), float(caja[2]), float(caja[3])
        bw, bh = bx1 - bx0, by1 - by0
        if bw < 4 or bh < 4:
            continue
        # la caja de YOLO, para dibujarla y para el IoU
        cx0, cy0 = max(int(round(bx0)), 0), max(int(round(by0)), 0)
        cx1, cy1 = min(int(round(bx1)), W), min(int(round(by1)), H)

        # el recorte para la CRNN, con el margen
        mx, my = int(round(bw * margen_yolo)), int(round(bh * margen_yolo))
        rx0, ry0 = max(cx0 - mx, 0), max(cy0 - my, 0)
        rx1, ry1 = min(cx1 + mx, W), min(cy1 + my, H)

        recortes.append(gris[ry0:ry1, rx0:rx1])
        palabras.append(dict(caja=(cx0, cy0, cx1, cy1), det=float(det)))

    if not palabras:
        return [], ""
    textos, confs = leer_recortes(crnn, alfabeto, recortes, dispositivo, tta=tta)
    for p, t, c in zip(palabras, textos, confs):
        p.update(texto=t, conf_texto=c, dudosa=c < umbral_texto)
    palabras = ordenar_lectura(palabras)
    lineas = {}
    for p in palabras:
        lineas.setdefault(p["linea"], []).append(p["texto"])
    return palabras, "\n".join(" ".join(v) for _, v in sorted(lineas.items()))


def mostrar_lectura(imagen_bgr, palabras, ax=None, titulo=None):
    """Dibuja las cajas y el texto leído (verde = seguro, naranja = dudoso)."""
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    ax.imshow(cv.cvtColor(imagen_bgr, cv.COLOR_BGR2RGB))
    for p in palabras:
        x0, y0, x1, y1 = p["caja"]
        color = "orange" if p.get("dudosa") else "lime"
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=color, linewidth=2))
        ax.text(x0, max(y0 - 4, 0), p["texto"], color="black", fontsize=11, va="bottom",
                bbox=dict(facecolor=color, alpha=0.85, pad=1.5, edgecolor="none"))
    ax.set_title(titulo or "")
    ax.axis("off")


# =============================================================================
# 7. EVALUAR EL SISTEMA COMPLETO
# =============================================================================
def iou(a, b):
    """Intersección / unión de dos cajas (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(x1 - x0, 0) * max(y1 - y0, 0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def evaluar_pipeline(base, yolo, crnn, alfabeto, parte="val", confianza=0.25, iou_min=0.5,
                     dispositivo=None, device_yolo=None, max_imagenes=None, tta=True):
    """
    Compara, en las fotos de `parte`:
      A) la CRNN con las cajas REALES (más MARGEN_YOLO): el techo, si la detección fuera perfecta;
      B) el híbrido: YOLO detecta y la CRNN lee.
    Una palabra del híbrido es correcta si su caja solapa >= iou_min con una real y el texto coincide.
    Cada acierto se da exacto y normalizado como el notebook 04.
    """
    base = Path(base)
    reales = cargar_palabras(base, parte)
    por_imagen = {}
    for p in reales:
        por_imagen.setdefault(p["imagen"], []).append(p)
    rutas = sorted(r for r in (base / "images" / parte).iterdir()
                   if r.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if max_imagenes:
        rutas = rutas[:max_imagenes]

    n_real = n_pred = tp = tp_exactas = 0
    dist_tp = car_tp = 0
    dist_gt = car_gt = gt_exactas = 0
    tp_normalizadas = gt_normalizadas = 0
    fallos = []
    for ruta in rutas:
        img = cv.imread(str(ruta))
        if img is None:
            continue
        gris = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        gts = por_imagen.get(ruta, [])
        # A) CRNN con las cajas reales (con el mismo MARGEN_YOLO que al leer)
        H, W = gris.shape
        recs, gts_ok = [], []
        for g in gts:
            gx0, gy0, gx1, gy1 = g["caja"]
            gw, gh = gx1 - gx0, gy1 - gy0
            if gw >= 4 and gh >= 4:
                mx, my = int(round(gw * MARGEN_YOLO)), int(round(gh * MARGEN_YOLO))
                x0, y0 = max(gx0 - mx, 0), max(gy0 - my, 0)
                x1, y1 = min(gx1 + mx, W), min(gy1 + my, H)
                recs.append(gris[y0:y1, x0:x1])
                gts_ok.append(g)
        if recs:
            textos, _ = leer_recortes(crnn, alfabeto, recs, dispositivo, tta=tta)
            for g, t in zip(gts_ok, textos):
                dist_gt += distancia_edicion(t, g["texto"])
                car_gt += len(g["texto"])
                gt_exactas += t == g["texto"]
                gt_normalizadas += normalizar(t) == normalizar(g["texto"])
        # B) híbrido
        preds, _ = leer_braille(img, yolo, crnn, alfabeto, dispositivo, confianza, device_yolo=device_yolo, tta=tta)
        n_real += len(gts)
        n_pred += len(preds)
        usadas = set()
        for g in gts:
            mejor, mejor_iou = None, iou_min
            for k, p in enumerate(preds):
                if k not in usadas and iou(g["caja"], p["caja"]) >= mejor_iou:
                    mejor, mejor_iou = k, iou(g["caja"], p["caja"])
            if mejor is None:
                continue
            usadas.add(mejor)
            p = preds[mejor]
            tp += 1
            dist_tp += distancia_edicion(p["texto"], g["texto"])
            car_tp += len(g["texto"])
            tp_normalizadas += normalizar(p["texto"]) == normalizar(g["texto"])
            if p["texto"] == g["texto"]:
                tp_exactas += 1
            elif len(fallos) < 200:
                fallos.append(dict(imagen=ruta.name, real=g["texto"], leido=p["texto"], conf=p["conf_texto"]))
    return dict(
        imagenes=len(rutas), palabras_reales=n_real, palabras_detectadas=n_pred, emparejadas=tp,
        deteccion_precision=tp / max(n_pred, 1), deteccion_recall=tp / max(n_real, 1),
        lectura_exacta_emparejadas=tp_exactas / max(tp, 1), cer_emparejadas=dist_tp / max(car_tp, 1),
        extremo_a_extremo=tp_exactas / max(n_real, 1),
        techo_exacta_cajas_reales=gt_exactas / max(n_real, 1), techo_cer_cajas_reales=dist_gt / max(car_gt, 1),
        lectura_normalizada_emparejadas=tp_normalizadas / max(tp, 1),
        extremo_a_extremo_normalizado=tp_normalizadas / max(n_real, 1),
        techo_normalizada_cajas_reales=gt_normalizadas / max(n_real, 1),
        fallos=fallos,
    )