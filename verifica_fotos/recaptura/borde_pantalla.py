"""Detección del marco de pantalla pegado al borde de la imagen.

Señal: al fotografiar una pantalla suele colarse en el encuadre una franja del
bisel o del letterbox negro que rodea la foto mostrada. Queda como una banda
**oscura y uniforme a lo largo de un borde**.

Detalle que importa: si la foto pasó por un downscale agresivo (el sistema de
reportes reduce a ~0.3 MP), el bisel deja de ser un escalón duro y se convierte
en una **rampa** de oscurecimiento de unos pocos píxeles. Por eso aquí se mide
la caída de nivel hacia el borde, no la derivada máxima: buscar el escalón no
encuentra nada en las copias reducidas.

No necesita entrenamiento ni datos etiquetados. Complementa al detector
espectral de `caracteristicas.py`, que sí exige resolución nativa.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # pragma: no cover
    pass

FRACCION_BORDE = 0.06   # ancho de la ventana de análisis, como fracción del lado
PX_EXTREMO = 3          # cuántos píxeles del filo promediar
_EPS = 1e-9

BORDES = ("izq", "der", "sup", "inf")


UMBRAL_OSCURO = 60.0    # nivel por debajo del cual el filo se considera negro
CAIDA_MINIMA = 25.0     # cuánto debe bajar el filo respecto al interior


@dataclass
class Hallazgo:
    """Franja oscura detectada en un borde."""

    borde: str
    cobertura: float    # 0..1; fracción del borde que está oscura y hundida
    caida: float        # cuánto baja el nivel hacia el filo (mediana)
    nivel_filo: float
    score: float        # = cobertura

    def __str__(self) -> str:
        return (
            f"{self.borde} cobertura={self.cobertura:.2f} caida={self.caida:.1f} "
            f"filo={self.nivel_filo:.0f}"
        )


def _orientar(gris: np.ndarray, borde: str) -> np.ndarray:
    """Devuelve la imagen con el borde pedido a la izquierda."""
    if borde == "izq":
        return gris
    if borde == "der":
        return gris[:, ::-1]
    if borde == "sup":
        return gris.T
    if borde == "inf":
        return gris.T[:, ::-1]
    raise ValueError(borde)


def _analizar_borde(gris: np.ndarray, borde: str) -> Hallazgo | None:
    """
    Mide qué fracción del borde está a la vez oscura y hundida respecto al
    interior, evaluando **fila por fila**.

    Trabajar por fila es lo que hace robusta la medida: un promedio global lo
    arruinan las filas donde la propia escena es oscura (un poste, una sombra),
    mientras que un bisel afecta a casi todas las filas por igual.
    """
    a = _orientar(gris, borde)
    _alto, ancho = a.shape
    ventana = max(PX_EXTREMO + 3, int(ancho * FRACCION_BORDE))
    if ancho < 2 * ventana:
        return None

    filo = a[:, :PX_EXTREMO].mean(axis=1)                    # nivel del filo por fila
    referencia = np.median(a[:, ventana : 2 * ventana], axis=1)  # interior por fila

    oscura = (filo < UMBRAL_OSCURO) & ((referencia - filo) > CAIDA_MINIMA)
    cobertura = float(oscura.mean())
    if cobertura <= 0.0:
        return None

    return Hallazgo(
        borde=borde,
        cobertura=cobertura,
        caida=float(np.median(referencia - filo)),
        nivel_filo=float(np.median(filo)),
        score=cobertura,
    )


def analizar(ruta: Path | str) -> list[Hallazgo]:
    """Hallazgos por borde, del más al menos sospechoso."""
    with Image.open(ruta) as im:
        gris = np.asarray(im.convert("L"), dtype=np.float32)
    hallazgos = [h for b in BORDES if (h := _analizar_borde(gris, b)) is not None]
    return sorted(hallazgos, key=lambda h: -h.score)


def score_marco(
    ruta: Path | str, *, ignorar_inferior: bool = True
) -> tuple[float, Hallazgo | None]:
    """
    Score de "tiene marco de pantalla" y el borde responsable.

    `ignorar_inferior`: en el borde inferior vive el overlay GPS quemado por la
    app de captura, que produce caídas fuertes en fotos legítimas.
    """
    hallazgos = [h for h in analizar(ruta) if not (ignorar_inferior and h.borde == "inf")]
    if not hallazgos:
        return 0.0, None
    return hallazgos[0].score, hallazgos[0]


def es_simetrico(hallazgos: list[Hallazgo], *, tolerancia: float = 0.45) -> bool:
    """
    True si el oscurecimiento afecta a bordes opuestos de forma parecida.

    El viñeteo de lente oscurece los cuatro bordes por igual; un bisel de
    pantalla entra por uno o dos. Sirve para no acusar al viñeteo.
    """
    por_borde = {h.borde: h.caida for h in hallazgos}
    for a, b in (("izq", "der"), ("sup", "inf")):
        ca, cb = por_borde.get(a, 0.0), por_borde.get(b, 0.0)
        mayor = max(ca, cb)
        if mayor > _EPS and min(ca, cb) / mayor >= tolerancia:
            return True
    return False
