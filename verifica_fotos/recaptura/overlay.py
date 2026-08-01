"""Lectura del overlay GPS/fecha que la app de captura quema en la foto.

El overlay es el canal forense decisivo de la auditoría: contenido de imagen
idéntico + GPS o fecha incompatibles = reutilización. Sin él, el matching solo
puede decir "estas fotos son la misma", no "esto no puede ser cierto".

Arquitectura en dos partes:

- **Localización propia** (`localizar_banda`): encuentra la banda de texto por
  componentes conexas. Acierta en 369/369 del corpus y es barata.
- **Reconocimiento con easyocr**, alimentado únicamente con la banda recortada y
  ampliada. Se intentó primero un OCR propio por plantillas para no depender de
  un motor pesado, pero a la resolución de trabajo (~0.3 MP, glifos de 8–10 px)
  la segmentación de caracteres no converge: 23% de acierto en la línea de
  coordenadas y 0% en la de fecha. Los caracteres se sueldan por antialiasing y
  la puntuación mide 2–3 px, indistinguible del ruido de escena.

El OCR se corrige después con el formato conocido (`parsear_overlay`), que es lo
que sube la fiabilidad: el motor confunde el signo menos con `1` o `F` y los dos
puntos de la hora con punto, pero la estructura del texto es rígida y los
rangos geográficos de operación son conocidos.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# Rango de operación (Chile central). Sirve para forzar el signo que el OCR
# pierde y para descartar lecturas imposibles.
LAT_MIN, LAT_MAX = -56.0, -17.0
LON_MIN, LON_MAX = -76.0, -66.0
ESCALA_OCR = 4          # el motor necesita el texto ampliado

FRANJA_INFERIOR = 0.16    # porción baja de la imagen donde vive el overlay
UMBRAL_BRILLO = 205       # el texto es blanco
ALTURA_GLIFO_MIN = 5
ALTURA_GLIFO_MAX = 40


@dataclass
class Glifo:
    """Un carácter recortado del overlay."""

    imagen: np.ndarray   # binaria, recortada al bounding box
    x: int
    y: int
    ancho: int
    alto: int


@dataclass
class Banda:
    """Región del overlay localizada dentro de la foto."""

    y0: int
    y1: int
    x0: int
    x1: int
    mascara: np.ndarray          # binaria, solo la franja inferior
    renglones: list[list[Glifo]]  # glifos por renglón, en orden de lectura


def _mascara_texto(gris: np.ndarray) -> np.ndarray:
    """Binariza el texto blanco, tolerando fondos claros (cielo)."""
    # El texto siempre trae borde/sombra oscura alrededor: un top-hat lo realza
    # y de paso mata los cielos uniformemente brillantes.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    tophat = cv2.morphologyEx(gris, cv2.MORPH_TOPHAT, kernel)
    fuerte = (gris >= UMBRAL_BRILLO).astype(np.uint8)
    realce = (tophat >= 12).astype(np.uint8)
    return (fuerte & realce).astype(np.uint8)


def localizar_banda(gris: np.ndarray) -> Banda | None:
    """
    Encuentra los renglones del overlay en la franja inferior.

    Se trabaja con componentes conexas y no con perfiles de densidad: la escena
    aporta motas y trozos de cable dentro de la franja, y un perfil de filas los
    confunde con renglones de texto. Un glifo, en cambio, tiene alto y área
    característicos y comparte línea base con sus vecinos.
    """
    alto, _ancho = gris.shape[:2]
    y_ini = int(alto * (1.0 - FRANJA_INFERIOR))
    mascara = _mascara_texto(gris[y_ini:, :])
    if not mascara.any():
        return None

    n, etiquetas, stats, _cent = cv2.connectedComponentsWithStats(mascara, connectivity=8)
    altos: list[Glifo] = []      # dígitos y letras: definen los renglones
    menudos: list[Glifo] = []    # `.` `,` `-` `:` — pequeños pero imprescindibles
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if h > ALTURA_GLIFO_MAX or w < 1 or w > h * 4:
            continue
        if area / float(w * h) < 0.12:      # motas y filamentos de escena
            continue
        recorte = (etiquetas[y : y + h, x : x + w] == i).astype(np.uint8)
        g = Glifo(imagen=recorte, x=x, y=y, ancho=w, alto=h)
        if h >= ALTURA_GLIFO_MIN and area >= 4:
            altos.append(g)
        elif area >= 2:
            menudos.append(g)

    if len(altos) < 8:
        return None

    # Los renglones los definen los glifos altos; la puntuación se adhiere
    # después por posición vertical. Hacerlo al revés rompe el agrupamiento:
    # un guion vive a media altura y no comparte línea base con los dígitos.
    renglones = _agrupar_en_renglones(altos)
    if not renglones:
        return None
    renglones = _adherir_menudos(renglones, menudos)

    xs = [g.x for r in renglones for g in r]
    xf = [g.x + g.ancho for r in renglones for g in r]
    return Banda(
        y0=y_ini, y1=alto, x0=min(xs), x1=max(xf),
        mascara=mascara, renglones=renglones,
    )


def _adherir_menudos(
    renglones: list[list[Glifo]], menudos: list[Glifo]
) -> list[list[Glifo]]:
    """Asigna la puntuación al renglón cuya banda vertical la contiene."""
    if not menudos:
        return renglones
    bandas = []
    for r in renglones:
        arriba = min(g.y for g in r)
        abajo = max(g.y + g.alto for g in r)
        margen = max(2, (abajo - arriba) // 4)
        bandas.append((arriba - margen, abajo + margen))

    for m in menudos:
        centro = m.y + m.alto / 2.0
        for idx, (arriba, abajo) in enumerate(bandas):
            if not (arriba <= centro <= abajo):
                continue
            # Debe estar pegado a un glifo alto del mismo renglón: si no, es
            # una mota de la escena que cayó dentro de la banda por azar.
            paso = float(np.median([g.ancho for g in renglones[idx]]))
            vecino = min(
                abs(m.x - (g.x + g.ancho)) if m.x >= g.x else abs(g.x - (m.x + m.ancho))
                for g in renglones[idx]
            )
            if vecino <= paso:
                renglones[idx].append(m)
            break
    return [sorted(r, key=lambda g: g.x) for r in renglones]


def _partir_pegados(renglon: list[Glifo]) -> list[Glifo]:
    """
    Separa caracteres que quedaron unidos en una sola componente.

    A este tamaño (~0.3 MP) el antialiasing suelda dígitos vecinos. Se detectan
    por ancho anómalo respecto a la mediana del renglón y se cortan en el mínimo
    de la proyección vertical, que es donde los trazos apenas se tocan.
    """
    if len(renglon) < 4:
        return renglon
    ancho_tipico = float(np.median([g.ancho for g in renglon]))
    if ancho_tipico <= 0:
        return renglon

    salida: list[Glifo] = []
    for g in renglon:
        n_partes = int(round(g.ancho / ancho_tipico))
        if n_partes < 2 or g.ancho < 2 * n_partes:
            salida.append(g)
            continue
        proy = g.imagen.sum(axis=0).astype(np.float32)
        cortes: list[int] = []
        for k in range(1, n_partes):
            objetivo = int(round(g.ancho * k / n_partes))
            lo = max(1, objetivo - max(2, g.ancho // (2 * n_partes)))
            hi = min(g.ancho - 1, objetivo + max(2, g.ancho // (2 * n_partes)))
            if hi <= lo:
                continue
            cortes.append(lo + int(np.argmin(proy[lo:hi])))
        limites = [0, *sorted(set(cortes)), g.ancho]
        for a, b in zip(limites, limites[1:]):
            if b - a < 1:
                continue
            trozo = g.imagen[:, a:b]
            if not trozo.any():
                continue
            filas = np.where(trozo.any(axis=1))[0]
            salida.append(
                Glifo(
                    imagen=trozo[filas.min() : filas.max() + 1, :],
                    x=g.x + a,
                    y=g.y + int(filas.min()),
                    ancho=b - a,
                    alto=int(filas.max() - filas.min() + 1),
                )
            )
    return salida


def _agrupar_en_renglones(glifos: list[Glifo]) -> list[list[Glifo]]:
    """Agrupa glifos por línea base y los ordena de izquierda a derecha."""
    if not glifos:
        return []
    alto_tipico = float(np.median([g.alto for g in glifos]))
    tolerancia = max(3.0, alto_tipico * 0.6)

    por_base = sorted(glifos, key=lambda g: g.y + g.alto)
    grupos: list[list[Glifo]] = [[por_base[0]]]
    for g in por_base[1:]:
        ref = grupos[-1][-1]
        if abs((g.y + g.alto) - (ref.y + ref.alto)) <= tolerancia:
            grupos[-1].append(g)
        else:
            grupos.append([g])

    # Un renglón de este overlay nunca baja de 8 caracteres
    renglones = [
        _partir_pegados(sorted(gr, key=lambda g: g.x)) for gr in grupos if len(gr) >= 8
    ]
    return sorted(renglones, key=lambda r: r[0].y)


def segmentar_glifos(banda: Banda) -> list[list[np.ndarray]]:
    """Imágenes de los glifos por renglón, en orden de lectura."""
    return [[g.imagen for g in renglon] for renglon in banda.renglones]


def normalizar_glifo(glifo: np.ndarray, lado: int = 16) -> np.ndarray:
    """Lleva un glifo a `lado`×`lado` para poder compararlo con plantillas."""
    if glifo.size == 0:
        return np.zeros((lado, lado), dtype=np.float32)
    filas = np.where(glifo.any(axis=1))[0]
    cols = np.where(glifo.any(axis=0))[0]
    recorte = glifo[filas.min() : filas.max() + 1, cols.min() : cols.max() + 1]
    return cv2.resize(
        recorte.astype(np.float32), (lado, lado), interpolation=cv2.INTER_AREA
    )


def abrir_gris(ruta: Path | str) -> np.ndarray:
    with Image.open(ruta) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def glifos_de_foto(ruta: Path | str) -> list[list[np.ndarray]]:
    """Atajo: de la ruta a los glifos por renglón."""
    banda = localizar_banda(abrir_gris(ruta))
    return segmentar_glifos(banda) if banda else []


# --- Reconocimiento ---


@dataclass
class Overlay:
    """Lo que el overlay declara sobre dónde y cuándo se tomó la foto."""

    lat: float | None
    lon: float | None
    fecha: datetime | None
    texto: str                # crudo del OCR, para auditar lecturas dudosas
    completo: bool = False    # coordenadas y fecha, ambas válidas

    def __str__(self) -> str:
        if self.lat is not None and self.lon is not None:
            coord = f"{self.lat:.5f}, {self.lon:.5f}"
        else:
            coord = "sin GPS"
        cuando = self.fecha.strftime("%Y-%m-%d %H:%M") if self.fecha else "sin fecha"
        return f"{coord} @ {cuando}"


_lector = None
_lock_lector = threading.Lock()


def obtener_lector():
    """Singleton perezoso de easyocr: cargarlo cuesta segundos y memoria."""
    global _lector
    with _lock_lector:
        if _lector is None:
            import easyocr

            _lector = easyocr.Reader(["en"], gpu=False, verbose=False)
        return _lector


def recortar_banda(gris: np.ndarray, banda: Banda, margen: int = 5) -> np.ndarray:
    """Recorta el texto y lo amplía para que el OCR tenga con qué trabajar."""
    ys = [g.y for r in banda.renglones for g in r]
    ye = [g.y + g.alto for r in banda.renglones for g in r]
    xs = [g.x for r in banda.renglones for g in r]
    xe = [g.x + g.ancho for r in banda.renglones for g in r]
    alto_zona = gris.shape[0] - banda.y0
    y0 = banda.y0 + max(0, min(ys) - margen)
    y1 = banda.y0 + min(alto_zona, max(ye) + margen)
    x0 = max(0, min(xs) - margen)
    x1 = min(gris.shape[1], max(xe) + margen)
    recorte = gris[y0:y1, x0:x1]
    if recorte.size == 0:
        return recorte
    return cv2.resize(
        recorte,
        (recorte.shape[1] * ESCALA_OCR, recorte.shape[0] * ESCALA_OCR),
        interpolation=cv2.INTER_CUBIC,
    )


def _coordenada(valor: float, minimo: float, maximo: float) -> float | None:
    """
    Fuerza el signo perdido por el OCR y valida el rango.

    El motor lee `-33.0365` como `133.0365` o `F 33.0365`: el menos, de 2 px de
    alto, se le pega al primer dígito. Como toda la operación ocurre en un
    cuadrante conocido, el signo es recuperable sin ambigüedad.
    """
    for candidato in (valor, -valor, -abs(valor % 100)):
        if minimo <= candidato <= maximo:
            return round(candidato, 6)
    return None


def parsear_overlay(texto: str) -> Overlay:
    """Extrae coordenadas y fecha del texto crudo del OCR."""
    limpio = texto.replace("|", " ")
    # El OCR duplica separadores: "71.,48925" por "-71.48925". Se colapsan antes
    # de buscar números, o el decimal se pierde entero.
    limpio = re.sub(r"[.,]\s*[.,]", ".", limpio)

    # Los rangos de latitud y longitud de operación son disjuntos (−56..−17 vs
    # −76..−66), así que cada número se clasifica solo: no hace falta confiar en
    # el orden ni en la coma, que el OCR pierde con frecuencia.
    lat = lon = None
    # La coma también aparece como separador decimal ("33,02574"): el motor la
    # confunde con el punto según el fondo sobre el que caiga el glifo.
    for texto_num in re.findall(r"\d{1,3}[.,]\d{2,7}", limpio):
        try:
            v = float(texto_num.replace(",", "."))
        except ValueError:
            continue
        if lat is None and (c := _coordenada(v, LAT_MIN, LAT_MAX)) is not None:
            lat = c
        elif lon is None and (c := _coordenada(v, LON_MIN, LON_MAX)) is not None:
            lon = c

    # Rescate: a veces el punto decimal se pierde entero ("7140597" por
    # "-71.40597"). Con dos dígitos de grados y el resto decimales, reinsertarlo
    # es determinista; el rango se encarga de descartar lo que no cuadre.
    if lat is None or lon is None:
        for entero in re.findall(r"(?<![\d.])\d{6,8}(?![\d.])", limpio):
            v = float(f"{entero[:2]}.{entero[2:]}")
            if lat is None and (c := _coordenada(v, LAT_MIN, LAT_MAX)) is not None:
                lat = c
            elif lon is None and (c := _coordenada(v, LON_MIN, LON_MAX)) is not None:
                lon = c

    fecha = None
    # Los separadores entre fecha y hora, y dentro de la hora, salen de todas
    # las formas: "10.02", "10:02", "03*46", "05/07/260432" sin nada en medio.
    m = re.search(
        r"(\d{1,2})\s*/\s*(\d{1,2})\s*/\s*(\d{2,4}?)"      # MM/DD/YY
        r"[\s.,;:'\"]*"                                     # basura opcional
        r"(\d{1,2})\s*[.:;,*'\"]?\s*(\d{2})"                # HH:MM
        r"\s*(AM|PM)",
        limpio,
        re.IGNORECASE,
    )
    if m:
        mes, dia, anio, hora, minuto, meridiano = m.groups()
        try:
            anio_i = int(anio)
            anio_i += 2000 if anio_i < 100 else 0
            hora_i = int(hora) % 12 + (12 if meridiano.upper() == "PM" else 0)
            fecha = datetime(anio_i, int(mes), int(dia), hora_i, int(minuto))
        except ValueError:
            fecha = None

    return Overlay(
        lat=lat, lon=lon, fecha=fecha, texto=texto.strip(),
        completo=lat is not None and lon is not None and fecha is not None,
    )


def leer_overlay(ruta: Path | str) -> Overlay:
    """Localiza, reconoce y parsea el overlay de una foto."""
    gris = abrir_gris(ruta)
    banda = localizar_banda(gris)
    if banda is None:
        return Overlay(lat=None, lon=None, fecha=None, texto="")
    recorte = recortar_banda(gris, banda)
    if recorte.size == 0:
        return Overlay(lat=None, lon=None, fecha=None, texto="")
    trozos = obtener_lector().readtext(recorte, detail=0, paragraph=False)
    return parsear_overlay(" ".join(trozos))


def distancia_metros(a: Overlay, b: Overlay) -> float | None:
    """Distancia aproximada entre dos overlays (haversine)."""
    if a.lat is None or b.lat is None or a.lon is None or b.lon is None:
        return None
    r = 6371000.0
    p1, p2 = np.radians(a.lat), np.radians(b.lat)
    dp = p2 - p1
    dl = np.radians(b.lon - a.lon)
    h = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * r * np.arcsin(min(1.0, np.sqrt(h))))
