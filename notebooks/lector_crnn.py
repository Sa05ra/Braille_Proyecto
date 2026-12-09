# -*- coding: utf-8 -*-
"""
lector_crnn.py  -  Parte de REDES NEURONALES del proyecto Braille
==================================================================

Lee PALABRAS braille con una red CRNN (CNN + LSTM bidireccional + pérdida CTC).

Cómo encaja en el proyecto
--------------------------
  02_deteccion_yolo.ipynb      YOLO dibuja una caja alrededor de cada palabra braille.
  05_red_neuronal_crnn.ipynb   (este módulo)  entrena una CRNN que lee el recorte de una palabra.
  06_Hibrido_YOLO_crnn.ipynb   HÍBRIDO:  YOLO (dónde) + CRNN (qué dice)  ->  texto de la foto.

Datos: el dataset limpio del equipo (imagenes_limpias/, 552 train / 141 val), que crea el notebook 07.
Las etiquetas originales (polígono + texto de cada palabra) están en `labels_original/`, que
también crea el 07. Este módulo usa EXACTAMENTE el mismo lector de etiquetas que el 07.
Para entrenar se añaden además las fotos de Kaggle que no se parecen a ninguna de val
(`palabras_kaggle_sin_val`); val no cambia.

Está en notebooks/, junto a `configuracion.py`.
"""
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ALTO, ANCHO = 48, 256        # tamaño de entrada de la red (alto fijo; el ancho se rellena)
MARGEN = 0.25                # margen (fracción de la caja) que se guarda alrededor de cada palabra
PASOS = ANCHO // 4           # nº de "instantes" que la CNN entrega a la LSTM (64)


# =============================================================================
# 1. LECTURA DE ETIQUETAS (idéntica a la de los notebooks 01 y 07)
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
    Cada palabra: dict(imagen=Path, caja=(x0, y0, x1, y1), texto=str).
    Se descartan las vacías y las marcadas como ilegibles ("###").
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
    """La misma que en los notebooks 04 y 07: gris ecualizado y reducido a 17x16,
    cada píxel comparado con el de su izquierda (256 bits)."""
    gris = cv.equalizeHist(cv.imread(str(ruta), cv.IMREAD_GRAYSCALE))
    peq = cv.resize(gris, (17, 16), interpolation=cv.INTER_AREA).astype(int)
    return (peq[:, 1:] > peq[:, :-1]).flatten()


def palabras_kaggle_sin_val(origen, base, gemela=0.16):
    """
    MÁS PALABRAS PARA ENTRENAR: las de las fotos de Kaggle (train y val de la descarga; `origen` es su
    carpeta Braille/, con images/ y las etiquetas originales en labels/) que NO se parecen a ninguna
    foto de val del dataset limpio `base` (distancia de huella > gemela, como en el notebook 07).
    Se saltan las que son exactamente una foto del train limpio, que ya está. Val no cambia.
    Muchas son la misma escena con otros colores o encuadres: para la red son como aumento de datos.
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
    """Todos los caracteres que aparecen en las etiquetas (la clase 0 de la red es el 'blanco' de CTC)."""
    return "".join(sorted({c for lista in listas_de_palabras for p in lista for c in p["texto"]}))


def extraer_recortes(palabras, margen=MARGEN):
    """
    Recorta cada palabra UNA vez (con margen) y la deja en RAM en escala de grises.
    Devuelve (recortes, cajas_en_recorte): la caja nominal de la palabra dentro de cada recorte.
    Las palabras cuya imagen no se pueda leer quedan como None.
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
# 2. PREPARAR UN RECORTE PARA LA RED + DATASET CON AUMENTO DE DATOS
# =============================================================================
def ajustar(gris):
    """
    Recorte gris (uint8) -> matriz float32 ALTO x ANCHO.
    Mantiene la proporción (los puntos siguen siendo redondos), normaliza el brillo
    y rellena a la derecha con el valor medio (0 tras normalizar).
    """
    h, w = gris.shape
    nuevo_ancho = max(8, min(ANCHO, int(round(w * ALTO / h))))
    interp = cv.INTER_AREA if h > ALTO else cv.INTER_LINEAR
    r = cv.resize(gris, (nuevo_ancho, ALTO), interpolation=interp).astype(np.float32) / 255
    r = (r - r.mean()) / (r.std() + 1e-5)
    lienzo = np.zeros((ALTO, ANCHO), np.float32)
    lienzo[:, :nuevo_ancho] = r
    return lienzo


def _aumentar(g):
    """Aumentos fotométricos y geométricos suaves. NUNCA se voltea horizontalmente: un espejo cambia el braille."""
    h, w = g.shape
    M = cv.getRotationMatrix2D((w / 2, h / 2), np.random.uniform(-4, 4), np.random.uniform(0.95, 1.05))
    g = cv.warpAffine(g, M, (w, h), borderMode=cv.BORDER_REPLICATE)
    g = g.astype(np.float32) * np.random.uniform(0.7, 1.3) + np.random.uniform(-25, 25)
    if np.random.rand() < 0.4:
        g = cv.GaussianBlur(g, (0, 0), np.random.uniform(0.5, 1.5))
    g = g + np.random.normal(0, np.random.uniform(0, 6), g.shape)
    return np.clip(g, 0, 255).astype(np.uint8)


class PalabrasDataset(Dataset):
    """
    Entrenamiento: la caja se desplaza/escala hasta ±12 % (YOLO nunca da la caja exacta)
    y se aplican aumentos. Validación: caja exacta, sin aumentos.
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
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if self.entrenar:
            w, h = x1 - x0, y1 - y0
            nx0 = int(max(0, round(x0 + np.random.uniform(-0.12, 0.12) * w)))
            nx1 = int(min(W, round(x1 + np.random.uniform(-0.12, 0.12) * w)))
            ny0 = int(max(0, round(y0 + np.random.uniform(-0.12, 0.12) * h)))
            ny1 = int(min(H, round(y1 + np.random.uniform(-0.12, 0.12) * h)))
            if nx1 - nx0 >= 8 and ny1 - ny0 >= 8:
                x0, y0, x1, y1 = nx0, ny0, nx1, ny1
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
    """collate: CTC necesita los objetivos concatenados y sus longitudes."""
    x = torch.stack([b[0] for b in lote])
    objetivos = torch.cat([b[1] for b in lote])
    longitudes = torch.tensor([len(b[1]) for b in lote], dtype=torch.long)
    return x, objetivos, longitudes, [b[2] for b in lote]


# =============================================================================
# 3. LA RED: CRNN
# =============================================================================
class CRNN(nn.Module):
    """
    Entrada  (B, 1, 48, 256)  imagen en gris de una palabra.
    CNN      reduce el alto 48 -> 3 y el ancho 256 -> 64  (cada columna = un "instante").
    LSTM bi  lee los 64 instantes de izquierda a derecha y de derecha a izquierda.
    Salida   (B, 64, n_clases)  logits por instante; CTC los alinea con las letras de la palabra.
    """

    def __init__(self, n_clases):
        super().__init__()

        def bloque(i, o):
            return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

        self.cnn = nn.Sequential(
            *bloque(1, 32), nn.MaxPool2d(2, 2),                              # 24 x 128
            *bloque(32, 64), nn.MaxPool2d(2, 2),                             # 12 x 64
            *bloque(64, 128), *bloque(128, 128), nn.MaxPool2d((2, 1), (2, 1)),   # 6 x 64
            *bloque(128, 256), *bloque(256, 256), nn.MaxPool2d((2, 1), (2, 1)),  # 3 x 64
        )
        self.proyeccion = nn.Linear(256 * (ALTO // 16), 256)
        self.lstm = nn.LSTM(256, 128, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        self.drop = nn.Dropout(0.2)
        self.salida = nn.Linear(256, n_clases)

    def forward(self, x):
        f = self.cnn(x)                                   # B, 256, 3, T
        B, C, H, T = f.shape
        f = f.permute(0, 3, 1, 2).reshape(B, T, C * H)    # B, T, 768
        f = torch.relu(self.proyeccion(f))
        f, _ = self.lstm(f)
        return self.salida(self.drop(f))                  # B, T, n_clases


def decodificar(logits, alfabeto):
    """
    Decodificación CTC voraz: mejor clase por instante, se juntan repetidas y se quitan los blancos.
    Devuelve (textos, confianzas); la confianza es la probabilidad media de las letras elegidas.
    """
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


# =============================================================================
# 4. MÉTRICAS Y ENTRENAMIENTO
# =============================================================================
def distancia_edicion(a, b):
    previa = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        actual = [i]
        for j, cb in enumerate(b, 1):
            actual.append(min(previa[j] + 1, actual[j - 1] + 1, previa[j - 1] + (ca != cb)))
        previa = actual
    return previa[-1]


def normalizar(texto):
    """Como el notebook 04: minúsculas, sin espacios en los extremos y sin el "#" del signo de número."""
    return texto.strip().lower().replace("#", "")


def acierto_normalizado(predichos, reales):
    """Fracción de palabras bien leídas comparando como el notebook 04 (con normalizar)."""
    return float(np.mean([normalizar(p) == normalizar(r) for p, r in zip(predichos, reales)])) if reales else 0.0


def metricas(predichos, reales):
    """(CER, exactitud de palabra). CER = errores de carácter / caracteres reales (menor es mejor)."""
    errores = sum(distancia_edicion(p, r) for p, r in zip(predichos, reales))
    caracteres = max(sum(len(r) for r in reales), 1)
    acierto = float(np.mean([p == r for p, r in zip(predichos, reales)])) if reales else 0.0
    return errores / caracteres, acierto


def elegir_dispositivo(dispositivo=None):
    return torch.device(dispositivo) if dispositivo else torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def evaluar(modelo, cargador, alfabeto, dispositivo):
    modelo.eval()
    predichos, reales = [], []
    for x, _, _, textos in cargador:
        p, _ = decodificar(modelo(x.to(dispositivo)).cpu(), alfabeto)
        predichos += p
        reales += textos
    cer, acierto = metricas(predichos, reales)
    return cer, acierto, predichos, reales


def entrenar(ds_train, ds_val, alfabeto, ruta_pesos, epocas=60, batch=64, lr=1e-3, dispositivo=None, workers=0):
    """
    Entrena la CRNN con pérdida CTC. Guarda en `ruta_pesos` el modelo con MENOR CER de validación
    (junto al alfabeto) y el historial en `<ruta_pesos>.json`. Devuelve el historial.
    """
    dev = elegir_dispositivo(dispositivo)
    ruta_pesos = Path(ruta_pesos)
    ruta_pesos.parent.mkdir(parents=True, exist_ok=True)
    modelo = CRNN(len(alfabeto) + 1).to(dev)
    cargador = DataLoader(ds_train, batch_size=batch, shuffle=True, collate_fn=agrupar,
                          num_workers=workers, worker_init_fn=_semilla_worker,
                          drop_last=len(ds_train) > batch)
    cargador_val = DataLoader(ds_val, batch_size=128, shuffle=False, collate_fn=agrupar, num_workers=workers)
    opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epocas * len(cargador))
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
        cer, acierto, _, _ = evaluar(modelo, cargador_val, alfabeto, dev)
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


def cargar_crnn(ruta_pesos, dispositivo=None):
    """Devuelve (modelo en eval, alfabeto)."""
    dev = elegir_dispositivo(dispositivo)
    ck = torch.load(ruta_pesos, map_location=dev)
    assert (ck["alto"], ck["ancho"]) == (ALTO, ANCHO), "Los pesos se entrenaron con otro tamaño de entrada"
    modelo = CRNN(len(ck["alfabeto"]) + 1).to(dev)
    modelo.load_state_dict(ck["estado"])
    modelo.eval()
    return modelo, ck["alfabeto"]


@torch.no_grad()
def leer_recortes(modelo, alfabeto, recortes_gris, dispositivo=None, lote=64):
    """Recortes grises (uint8) -> (textos, confianzas)."""
    dev = elegir_dispositivo(dispositivo)
    modelo.eval()
    textos, confianzas = [], []
    for i in range(0, len(recortes_gris), lote):
        x = torch.stack([torch.from_numpy(ajustar(r))[None] for r in recortes_gris[i:i + lote]]).to(dev)
        t, c = decodificar(modelo(x).cpu(), alfabeto)
        textos += t
        confianzas += c
    return textos, confianzas


# =============================================================================
# 5. FUNCIÓN HÍBRIDA: YOLO (dónde) + CRNN (qué)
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
                 umbral_texto=0.6, device_yolo=None, tta=False):
    """
    FUNCIÓN HÍBRIDA:  foto -> YOLO detecta las palabras -> CRNN lee cada recorte -> texto.

    Devuelve (palabras, texto). Cada palabra: dict(caja, det, texto, conf_texto, dudosa, linea).
      det         confianza de YOLO en la caja
      conf_texto  confianza de la CRNN en la lectura (media de las letras)
      dudosa      True si conf_texto < umbral_texto (conviene revisar esa palabra)
    tta=True: YOLO predice con TTA (augment=True), como los notebooks 03 y 04.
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
        x0, y0 = max(int(round(caja[0])), 0), max(int(round(caja[1])), 0)
        x1, y1 = min(int(round(caja[2])), W), min(int(round(caja[3])), H)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        recortes.append(gris[y0:y1, x0:x1])
        palabras.append(dict(caja=(x0, y0, x1, y1), det=float(det)))
    if not palabras:
        return [], ""
    textos, confs = leer_recortes(crnn, alfabeto, recortes, dispositivo)
    for p, t, c in zip(palabras, textos, confs):
        p.update(texto=t, conf_texto=c, dudosa=c < umbral_texto)
    palabras = ordenar_lectura(palabras)
    lineas = {}
    for p in palabras:
        lineas.setdefault(p["linea"], []).append(p["texto"])
    return palabras, "\n".join(" ".join(v) for _, v in sorted(lineas.items()))


def mostrar_lectura(imagen_bgr, palabras, ax=None, titulo=None):
    """Dibuja las cajas y el texto leído (matplotlib, admite caracteres Unicode)."""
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
# 6. EVALUAR EL PIPELINE COMPLETO
# =============================================================================
def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(x1 - x0, 0) * max(y1 - y0, 0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def evaluar_pipeline(base, yolo, crnn, alfabeto, parte="val", confianza=0.25, iou_min=0.5,
                     dispositivo=None, device_yolo=None, max_imagenes=None, tta=False):
    """
    Compara, sobre las imágenes de `parte`:
      A) CRNN con las cajas REALES (techo: lo mejor que podría hacer la lectura)
      B) Híbrido: YOLO detecta + CRNN lee (lo que verá el usuario)
    Una palabra del híbrido es correcta si su caja solapa >= iou_min con una real Y el texto coincide.
    Cada cifra de acierto se da de dos formas: exacta (el texto idéntico) y como el notebook 04
    (comparando con normalizar: minúsculas, sin espacios en los extremos y sin "#").
    tta=True: YOLO con TTA, como el 04.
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
    tp_normalizadas = gt_normalizadas = 0          # aciertos comparando como el 04
    fallos = []
    for ruta in rutas:
        img = cv.imread(str(ruta))
        if img is None:
            continue
        gris = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        gts = por_imagen.get(ruta, [])
        # A) CRNN con cajas reales
        H, W = gris.shape
        recs, gts_ok = [], []
        for g in gts:
            x0, y0, x1, y1 = max(g["caja"][0], 0), max(g["caja"][1], 0), min(g["caja"][2], W), min(g["caja"][3], H)
            if x1 - x0 >= 4 and y1 - y0 >= 4:
                recs.append(gris[y0:y1, x0:x1])
                gts_ok.append(g)
        if recs:
            textos, _ = leer_recortes(crnn, alfabeto, recs, dispositivo)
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
