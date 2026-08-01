"""Tests del detector de marco de pantalla en el borde."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from recaptura.borde_pantalla import analizar, es_simetrico, score_marco


def _escena(alto: int = 700, ancho: int = 540, semilla: int = 0) -> np.ndarray:
    """Escena clara con textura, sin bordes oscuros."""
    rng = np.random.default_rng(semilla)
    base = np.linspace(150, 190, ancho, dtype=np.float32)[None, :].repeat(alto, axis=0)
    return np.clip(base + rng.normal(0, 8, (alto, ancho)), 0, 255).astype(np.uint8)


def _con_bisel(escena: np.ndarray, borde: str, ancho_bisel: int = 10) -> np.ndarray:
    """Pega una franja casi negra en un borde, como el bisel de una pantalla."""
    a = escena.copy()
    if borde == "der":
        a[:, -ancho_bisel:] = 12
    elif borde == "izq":
        a[:, :ancho_bisel] = 12
    elif borde == "sup":
        a[:ancho_bisel, :] = 12
    elif borde == "inf":
        a[-ancho_bisel:, :] = 12
    return a


def _guardar(arr: np.ndarray, ruta: Path) -> Path:
    Image.fromarray(arr, mode="L").convert("RGB").save(ruta)
    return ruta


def test_escena_limpia_no_dispara(tmp_path: Path) -> None:
    ruta = _guardar(_escena(), tmp_path / "limpia.png")
    score, hallazgo = score_marco(ruta)
    assert score < 0.05, f"falso positivo: {hallazgo}"


def test_bisel_lateral_detectado(tmp_path: Path) -> None:
    ruta = _guardar(_con_bisel(_escena(), "der"), tmp_path / "bisel.png")
    score, hallazgo = score_marco(ruta)
    assert score > 0.9
    assert hallazgo is not None and hallazgo.borde == "der"
    assert hallazgo.nivel_filo < 60


def test_bisel_superior_detectado(tmp_path: Path) -> None:
    ruta = _guardar(_con_bisel(_escena(), "sup"), tmp_path / "bisel_sup.png")
    score, hallazgo = score_marco(ruta)
    assert score > 0.9
    assert hallazgo is not None and hallazgo.borde == "sup"


def test_borde_inferior_se_ignora_por_defecto(tmp_path: Path) -> None:
    """En el borde inferior vive el overlay GPS: no debe contar como marco."""
    ruta = _guardar(_con_bisel(_escena(), "inf"), tmp_path / "bisel_inf.png")
    assert score_marco(ruta)[0] < 0.05
    assert score_marco(ruta, ignorar_inferior=False)[0] > 0.9


def test_vignetting_se_marca_como_simetrico(tmp_path: Path) -> None:
    """Oscurecer bordes opuestos por igual es viñeteo de lente, no un bisel."""
    a = _con_bisel(_con_bisel(_escena(), "izq"), "der")
    ruta = _guardar(a, tmp_path / "vineteo.png")
    assert es_simetrico(analizar(ruta)) is True

    solo_uno = _guardar(_con_bisel(_escena(), "der"), tmp_path / "un_lado.png")
    assert es_simetrico(analizar(solo_uno)) is False


def test_franja_oscura_parcial_puntua_bajo(tmp_path: Path) -> None:
    """
    Sombra de escena que cubre parte del borde: debe puntuar mucho menos que un
    bisel completo. Es el modo de falso positivo conocido (fotos nocturnas).
    """
    a = _escena()
    a[: len(a) // 4, -10:] = 12          # solo el cuarto superior del borde
    ruta = _guardar(a, tmp_path / "sombra.png")
    score, _ = score_marco(ruta)
    assert 0.05 < score < 0.40


def test_imagen_minuscula_no_revienta(tmp_path: Path) -> None:
    ruta = _guardar(_escena(alto=12, ancho=12), tmp_path / "mini.png")
    score, _ = score_marco(ruta)
    assert score == pytest.approx(0.0)
