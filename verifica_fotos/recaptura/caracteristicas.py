"""Features espectrales por parche para detectar recapturas de pantalla.

Principio de diseño: el moiré (interferencia entre la grilla del LCD y la del
sensor) es una señal de ALTA FRECUENCIA. Redimensionar la foto a 224×224 para
meterla a una CNN la destruye. Por eso se muestrean parches a resolución
nativa y se describen en el dominio de la frecuencia.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # pragma: no cover - depende del entorno
    pass

LADO_PARCHE = 256
N_PARCHES = 16
_BINS_RADIALES = 8
_EPS = 1e-9

NOMBRES_FEATURES: list[str] = (
    [f"fft_radial_{i}" for i in range(_BINS_RADIALES)]
    + [
        "fft_pico_anillo",       # moiré: pico localizado en frecuencias medias
        "fft_pendiente_hf",      # caída de energía en alta frecuencia
        "fft_energia_hf",        # energía relativa por encima de 0.5·Nyquist
        "residuo_std",           # ruido de alto paso
        "residuo_curtosis",
        "laplaciano_var",        # nitidez
        "blockiness_8",          # rejilla JPEG (doble compresión)
        "contraste_local",
        "saturacion_media",
        "saturacion_std",
    ]
)


def abrir_gris_nativo(ruta: Path | str) -> np.ndarray:
    """Gris uint8 a resolución NATIVA (sin resize: se perdería el moiré)."""
    with Image.open(ruta) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def abrir_rgb_nativo(ruta: Path | str) -> np.ndarray:
    with Image.open(ruta) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def muestrear_parches(
    gris: np.ndarray,
    *,
    n: int = N_PARCHES,
    lado: int = LADO_PARCHE,
) -> list[tuple[int, int]]:
    """
    Coordenadas (y, x) de los `n` parches con más textura.

    Zonas planas (cielo, pared lisa) no tienen información espectral útil:
    el moiré necesita detalle para manifestarse. Se recorre una grilla y se
    ordena por varianza local.
    """
    h, w = gris.shape[:2]
    if h < lado or w < lado:
        return [(0, 0)]

    paso = max(lado // 2, 1)
    candidatos: list[tuple[float, int, int]] = []
    for y in range(0, h - lado + 1, paso):
        for x in range(0, w - lado + 1, paso):
            bloque = gris[y : y + lado, x : x + lado]
            # Submuestreo para medir varianza barato
            candidatos.append((float(bloque[::8, ::8].var()), y, x))

    candidatos.sort(reverse=True)
    elegidos: list[tuple[int, int]] = []
    ocupados: list[tuple[int, int]] = []
    for _var, y, x in candidatos:
        # Evitar parches muy solapados: cubrir zonas distintas de la imagen
        if any(abs(y - oy) < paso and abs(x - ox) < paso for oy, ox in ocupados):
            continue
        elegidos.append((y, x))
        ocupados.append((y, x))
        if len(elegidos) >= n:
            break
    return elegidos or [(0, 0)]


def _perfil_radial_fft(parche: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Perfil radial log-espectral, peakiness del anillo y energía HF."""
    x = parche.astype(np.float32)
    x = x - x.mean()
    # Ventana de Hann 2D: evita que los bordes del parche inventen frecuencias
    ventana = np.outer(np.hanning(x.shape[0]), np.hanning(x.shape[1])).astype(np.float32)
    espectro = np.fft.fftshift(np.abs(np.fft.fft2(x * ventana)))
    log_esp = np.log1p(espectro)

    h, w = log_esp.shape
    cy, cx = h / 2.0, w / 2.0
    yy, xx = np.ogrid[:h, :w]
    radio = np.sqrt(((yy - cy) / cy) ** 2 + ((xx - cx) / cx) ** 2)
    radio = np.clip(radio, 0.0, 1.0)

    bordes = np.linspace(0.0, 1.0, _BINS_RADIALES + 1)
    perfil = np.zeros(_BINS_RADIALES, dtype=np.float32)
    for i in range(_BINS_RADIALES):
        mascara = (radio >= bordes[i]) & (radio < bordes[i + 1])
        perfil[i] = float(log_esp[mascara].mean()) if mascara.any() else 0.0

    total = float(perfil.sum()) + _EPS
    perfil_norm = perfil / total

    # Moiré = pico DISCRETO en frecuencias medias. Se mide contra el piso LOCAL
    # del espectro (mediana móvil), no contra la media del anillo: normalizar
    # por la dispersión del propio anillo se dispara en espectros casi vacíos
    # (un degradado suave daba más "pico" que una rejilla real).
    anillo = (radio >= 0.15) & (radio <= 0.60)
    if anillo.any():
        piso = cv2.medianBlur(log_esp.astype(np.float32), 5)
        pico = float((log_esp - piso)[anillo].max())
    else:
        pico = 0.0

    # Pendiente log-energía vs radio en la mitad alta del espectro
    mitad = _BINS_RADIALES // 2
    ys = perfil[mitad:]
    xs = np.arange(ys.size, dtype=np.float32)
    pendiente = float(np.polyfit(xs, ys, 1)[0]) if ys.size >= 2 else 0.0

    energia_hf = float(perfil[mitad:].sum() / total)
    return perfil_norm, float(pico), pendiente, energia_hf


def _blockiness(parche: np.ndarray) -> float:
    """Rejilla JPEG 8×8: discontinuidad en bordes de bloque vs interior."""
    x = parche.astype(np.float32)
    dif_h = np.abs(np.diff(x, axis=1))
    if dif_h.shape[1] < 16:
        return 0.0
    cols = np.arange(dif_h.shape[1])
    borde = dif_h[:, (cols % 8) == 7]
    interior = dif_h[:, (cols % 8) != 7]
    return float(borde.mean() / (interior.mean() + _EPS))


def _curtosis(v: np.ndarray) -> float:
    v = v.astype(np.float64).ravel()
    m = v.mean()
    s = v.std()
    if s < _EPS:
        return 0.0
    return float(((v - m) ** 4).mean() / (s**4))


def features_parche(parche_gris: np.ndarray, parche_rgb: np.ndarray | None = None) -> np.ndarray:
    """Vector de features de un parche a resolución nativa."""
    perfil, pico, pendiente, energia_hf = _perfil_radial_fft(parche_gris)

    suave = cv2.GaussianBlur(parche_gris, (3, 3), 0).astype(np.float32)
    residuo = parche_gris.astype(np.float32) - suave
    lap_var = float(cv2.Laplacian(parche_gris, cv2.CV_32F).var())

    contraste = float(parche_gris.std())

    if parche_rgb is not None:
        hsv = cv2.cvtColor(parche_rgb, cv2.COLOR_RGB2HSV)
        sat_media = float(hsv[:, :, 1].mean())
        sat_std = float(hsv[:, :, 1].std())
    else:
        sat_media = sat_std = 0.0

    extras = np.array(
        [
            pico,
            pendiente,
            energia_hf,
            float(residuo.std()),
            _curtosis(residuo),
            lap_var,
            _blockiness(parche_gris),
            contraste,
            sat_media,
            sat_std,
        ],
        dtype=np.float32,
    )
    return np.concatenate([perfil, extras]).astype(np.float32)


def features_foto(
    ruta: Path | str,
    *,
    n_parches: int = N_PARCHES,
    lado: int = LADO_PARCHE,
) -> np.ndarray:
    """Matriz (n_parches, n_features) de una foto. Sin resize en ningún punto."""
    rgb = abrir_rgb_nativo(ruta)
    gris = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    coords = muestrear_parches(gris, n=n_parches, lado=lado)

    filas: list[np.ndarray] = []
    for y, x in coords:
        pg = gris[y : y + lado, x : x + lado]
        pr = rgb[y : y + lado, x : x + lado]
        if pg.shape[0] != lado or pg.shape[1] != lado:
            continue
        filas.append(features_parche(pg, pr))
    if not filas:
        return np.zeros((0, len(NOMBRES_FEATURES)), dtype=np.float32)
    return np.stack(filas, axis=0)
