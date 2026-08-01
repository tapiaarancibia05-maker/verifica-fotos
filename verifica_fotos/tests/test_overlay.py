"""Tests de la lectura del overlay GPS/fecha.

Los casos de `parsear_overlay` son **cadenas crudas reales** que easyocr produjo
sobre el corpus de mayo y junio. Cada uno documenta un modo de fallo concreto
del motor, así que sirven de regresión: si alguien ajusta las expresiones
regulares y rompe uno, sabrá exactamente qué caso de campo dejó de leerse.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from recaptura.overlay import (
    Overlay,
    distancia_metros,
    localizar_banda,
    parsear_overlay,
)


def _fecha(*args: int) -> datetime:
    return datetime(*args)


@pytest.mark.parametrize(
    "crudo, lat, lon, fecha",
    [
        pytest.param(
            "-33.58144,-71.61404 05/16/26 12.15 PM (UTC-04.00)",
            -33.58144, -71.61404, _fecha(2026, 5, 16, 12, 15),
            id="lectura-limpia",
        ),
        pytest.param(
            "132.98086 71.,48925 05/12/26 10.02 AM (UTC 04.00)",
            -32.98086, -71.48925, _fecha(2026, 5, 12, 10, 2),
            id="menos-leido-como-1-y-separador-duplicado",
        ),
        pytest.param(
            "~33,02574 -71.5483 06/27/26 05.44 PM (UTC-04.00)",
            -33.02574, -71.5483, _fecha(2026, 6, 27, 17, 44),
            id="coma-como-separador-decimal",
        ),
        pytest.param(
            "-33.11199,-71.57289 06/30/26 03*46 PM (UTC-04.00)",
            -33.11199, -71.57289, _fecha(2026, 6, 30, 15, 46),
            id="asterisco-en-vez-de-dos-puntos",
        ),
        pytest.param(
            "-32.98731 '71.50078 05/07/260432 PM (UTC-04 00)",
            -32.98731, -71.50078, _fecha(2026, 5, 7, 16, 32),
            id="fecha-y-hora-pegadas",
        ),
        pytest.param(
            "33,03494, 71.59787 05/17/261141 AM (UTC-04 00)",
            -33.03494, -71.59787, _fecha(2026, 5, 17, 11, 41),
            id="sin-separador-y-coma-decimal",
        ),
        pytest.param(
            "-32.70603; 7140597 05/27/26 04.30 PM (UTC-04.00)",
            -32.70603, -71.40597, _fecha(2026, 5, 27, 16, 30),
            id="punto-decimal-perdido-en-longitud",
        ),
    ],
)
def test_parsear_casos_reales(crudo, lat, lon, fecha) -> None:
    o = parsear_overlay(crudo)
    assert o.lat == pytest.approx(lat, abs=1e-5)
    assert o.lon == pytest.approx(lon, abs=1e-5)
    assert o.fecha == fecha
    assert o.completo is True


def test_basura_no_inventa_coordenadas() -> None:
    """Preferimos no leer a leer mal: un GPS falso contamina la auditoría."""
    o = parsear_overlay("E Orl ea U nicor C 7 Dt Evu Blu Tid Jon Hou 6o 0 ae = 0L Dr 08")
    assert o.lat is None and o.lon is None and o.fecha is None
    assert o.completo is False


def test_coordenadas_fuera_de_rango_se_descartan() -> None:
    """Fuera del cuadrante de operación es lectura mala, no un viaje."""
    o = parsear_overlay("12.34567, 5.67890 05/16/26 12.15 PM")
    assert o.lat is None and o.lon is None


def test_hora_pm_y_medianoche() -> None:
    assert parsear_overlay("-33.0,-71.0 05/16/26 12.15 AM").fecha == _fecha(2026, 5, 16, 0, 15)
    assert parsear_overlay("-33.0,-71.0 05/16/26 12.15 PM").fecha == _fecha(2026, 5, 16, 12, 15)
    assert parsear_overlay("-33.0,-71.0 05/16/26 01.05 PM").fecha == _fecha(2026, 5, 16, 13, 5)


def test_distancia_metros() -> None:
    a = Overlay(lat=-33.0, lon=-71.0, fecha=None, texto="")
    b = Overlay(lat=-33.0, lon=-71.0, fecha=None, texto="")
    assert distancia_metros(a, b) == pytest.approx(0.0, abs=1e-6)

    c = Overlay(lat=-33.09, lon=-71.0, fecha=None, texto="")
    assert distancia_metros(a, c) == pytest.approx(10000, rel=0.05)   # ~0.09° ≈ 10 km

    sin_gps = Overlay(lat=None, lon=None, fecha=None, texto="")
    assert distancia_metros(a, sin_gps) is None


def test_localizar_banda_sin_texto_devuelve_none() -> None:
    """Una imagen sin overlay no debe producir una banda inventada."""
    rng = np.random.default_rng(0)
    liso = np.clip(rng.normal(120, 3, (400, 600)), 0, 255).astype(np.uint8)
    assert localizar_banda(liso) is None


def test_localizar_banda_encuentra_texto_sintetico() -> None:
    import cv2

    img = np.full((400, 600), 90, dtype=np.uint8)
    cv2.putText(img, "-33.58144, -71.61404", (150, 360),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, 255, 1, cv2.LINE_AA)
    cv2.putText(img, "05/16/26 12:15 PM", (150, 380),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, 255, 1, cv2.LINE_AA)
    banda = localizar_banda(img)
    assert banda is not None
    assert 1 <= len(banda.renglones) <= 2
    assert sum(len(r) for r in banda.renglones) >= 10
