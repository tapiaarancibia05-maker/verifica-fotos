"""Tests unitarios para core.hasher."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import piexif
import pytest
from PIL import Image

from core.hasher import (
    crear_thumbnail,
    deserializar_embedding,
    distancia_hamming,
    es_imagen_soportada,
    extraer_exif,
    hash_perceptual,
    hash_sha256,
    procesar_archivo,
    serializar_embedding,
)


@pytest.fixture()
def imagen_roja(tmp_path: Path) -> Path:
    """Escena con estructura: banda diagonal (pHash ve forma, no solo color)."""
    ruta = tmp_path / "roja.jpg"
    img = Image.new("RGB", (128, 96), color=(200, 20, 20))
    pixels = img.load()
    for y in range(96):
        for x in range(128):
            if abs(x - y) < 8:
                pixels[x, y] = (255, 255, 0)
            elif x > 80:
                pixels[x, y] = (50, 50, 50)
    img.save(ruta, format="JPEG", quality=90)
    return ruta


@pytest.fixture()
def imagen_azul(tmp_path: Path) -> Path:
    """Escena distinta: damero, para que pHash diverja claramente."""
    ruta = tmp_path / "azul.jpg"
    img = Image.new("RGB", (128, 96), color=(20, 20, 200))
    pixels = img.load()
    for y in range(96):
        for x in range(128):
            if (x // 16 + y // 16) % 2 == 0:
                pixels[x, y] = (20, 200, 20)
            else:
                pixels[x, y] = (20, 20, 200)
    img.save(ruta, format="JPEG", quality=90)
    return ruta


@pytest.fixture()
def imagen_con_exif(tmp_path: Path) -> Path:
    ruta = tmp_path / "con_exif.jpg"
    img = Image.new("RGB", (120, 80), color=(100, 150, 50))
    exif_dict = {
        "0th": {
            piexif.ImageIFD.Make: b"TestCam",
            piexif.ImageIFD.Model: b"CampoPro X1",
            piexif.ImageIFD.DateTime: b"2026:05:14 10:30:00",
        },
        "Exif": {
            piexif.ExifIFD.DateTimeOriginal: b"2026:05:14 10:30:00",
        },
        "GPS": {
            piexif.GPSIFD.GPSLatitudeRef: b"S",
            piexif.GPSIFD.GPSLatitude: ((33, 1), (27, 1), (0, 1)),
            piexif.GPSIFD.GPSLongitudeRef: b"W",
            piexif.GPSIFD.GPSLongitude: ((70, 1), (40, 1), (0, 1)),
        },
        "1st": {},
        "thumbnail": None,
    }
    exif_bytes = piexif.dump(exif_dict)
    img.save(ruta, format="JPEG", quality=90, exif=exif_bytes)
    return ruta


def test_hash_y_distancia(imagen_roja: Path, imagen_azul: Path) -> None:
    h1 = hash_perceptual(imagen_roja)
    h2 = hash_perceptual(imagen_roja)
    h3 = hash_perceptual(imagen_azul)

    assert len(h1) == 16
    assert h1 == h2
    assert distancia_hamming(h1, h1) == 0
    assert distancia_hamming(h1, h3) > 5

    sha = hash_sha256(imagen_roja)
    assert len(sha) == 64
    assert sha == hash_sha256(imagen_roja)


def test_thumbnail_exif_y_embedding(imagen_con_exif: Path) -> None:
    thumb = crear_thumbnail(imagen_con_exif, lado=200)
    assert isinstance(thumb, bytes)
    assert thumb[:2] == b"\xff\xd8"  # JPEG SOI
    # Abrir y verificar que cabe en 200x200
    from io import BytesIO

    con_thumb = Image.open(BytesIO(thumb))
    assert max(con_thumb.size) <= 200

    meta = extraer_exif(imagen_con_exif)
    assert meta["ancho"] == 120
    assert meta["alto"] == 80
    assert meta["camara"] == "CampoPro X1"
    assert meta["fecha_captura"] is not None
    assert "2026-05-14" in meta["fecha_captura"]
    assert meta["gps_lat"] is not None and meta["gps_lat"] < 0
    assert meta["gps_lon"] is not None and meta["gps_lon"] < 0

    vec = np.random.randn(512).astype(np.float32)
    blob = serializar_embedding(vec)
    recuperado = deserializar_embedding(blob, dims=512)
    assert recuperado.shape == (512,)
    np.testing.assert_array_almost_equal(vec, recuperado)

    with pytest.raises(ValueError):
        deserializar_embedding(blob[:100], dims=512)

    assert es_imagen_soportada(imagen_con_exif) is True
    datos = procesar_archivo(imagen_con_exif)
    assert datos["nombre_archivo"] == "con_exif.jpg"
    assert datos["hash_perceptual"]
    assert datos["thumbnail_blob"]
