"""pHash, SHA-256, EXIF, thumbnails y serialización de embeddings."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any, Optional, Union

import imagehash
import numpy as np
import piexif
from PIL import Image

Ruta = Union[str, Path]

EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif", ".heic", ".heif"}

# Registrar soporte HEIC si pillow-heif está disponible
try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
    _HEIF_OK = True
except ImportError:
    _HEIF_OK = False


def es_imagen_soportada(ruta: Ruta) -> bool:
    """True si la extensión es una imagen que podemos procesar."""
    return Path(ruta).suffix.lower() in EXTENSIONES


def abrir_imagen(ruta: Ruta) -> Image.Image:
    """Abre una imagen en RGB (copia independiente del archivo)."""
    with Image.open(ruta) as img:
        return img.convert("RGB")


def hash_perceptual(ruta: Ruta) -> str:
    """pHash perceptual en hex (típicamente 16 chars)."""
    with Image.open(ruta) as img:
        return str(imagehash.phash(img.convert("RGB")))


def hash_perceptual_desde_imagen(imagen: Image.Image) -> str:
    """pHash a partir de un PIL Image ya abierto."""
    return str(imagehash.phash(imagen.convert("RGB")))


def hash_sha256(ruta: Ruta) -> str:
    """SHA-256 del archivo (detección de duplicado exacto)."""
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def distancia_hamming(hash_hex_a: str, hash_hex_b: str) -> int:
    """Distancia Hamming entre dos pHash en hex (0–64)."""
    a = imagehash.hex_to_hash(hash_hex_a)
    b = imagehash.hex_to_hash(hash_hex_b)
    return int(a - b)


def crear_thumbnail(ruta: Ruta, lado: int = 200, calidad: int = 85) -> bytes:
    """Thumbnail JPEG cuadrado (lado×lado) como bytes."""
    with Image.open(ruta) as img:
        return _thumbnail_desde_imagen(img, lado=lado, calidad=calidad)


def crear_thumbnail_desde_imagen(
    imagen: Image.Image, lado: int = 200, calidad: int = 85
) -> bytes:
    """Thumbnail JPEG desde un PIL Image."""
    return _thumbnail_desde_imagen(imagen, lado=lado, calidad=calidad)


def _thumbnail_desde_imagen(
    imagen: Image.Image, lado: int = 200, calidad: int = 85
) -> bytes:
    copia = imagen.convert("RGB")
    copia.thumbnail((lado, lado), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    copia.save(buffer, format="JPEG", quality=calidad, optimize=True)
    return buffer.getvalue()


def extraer_exif(ruta: Ruta) -> dict[str, Any]:
    """
    Extrae metadatos EXIF relevantes.

    Retorna claves: fecha_captura, gps_lat, gps_lon, camara, ancho, alto.
    """
    resultado: dict[str, Any] = {
        "fecha_captura": None,
        "gps_lat": None,
        "gps_lon": None,
        "camara": None,
        "ancho": None,
        "alto": None,
    }
    with Image.open(ruta) as img:
        resultado["ancho"], resultado["alto"] = img.size
        exif_bytes = img.info.get("exif")

    if not exif_bytes:
        return resultado

    try:
        exif = piexif.load(exif_bytes)
    except Exception:
        return resultado

    if0 = exif.get("0th", {})
    exif_ifd = exif.get("Exif", {})
    gps_ifd = exif.get("GPS", {})

    modelo = if0.get(piexif.ImageIFD.Model)
    if modelo:
        resultado["camara"] = (
            modelo.decode("utf-8", errors="replace")
            if isinstance(modelo, bytes)
            else str(modelo)
        )

    fecha = exif_ifd.get(piexif.ExifIFD.DateTimeOriginal) or if0.get(
        piexif.ImageIFD.DateTime
    )
    if fecha:
        texto = (
            fecha.decode("utf-8", errors="replace")
            if isinstance(fecha, bytes)
            else str(fecha)
        )
        # EXIF: "YYYY:MM:DD HH:MM:SS" → ISO-ish
        resultado["fecha_captura"] = texto.replace(":", "-", 2)

    lat, lon = _parsear_gps(gps_ifd)
    resultado["gps_lat"] = lat
    resultado["gps_lon"] = lon
    return resultado


def _parsear_gps(gps_ifd: dict) -> tuple[Optional[float], Optional[float]]:
    if not gps_ifd:
        return None, None
    try:
        lat_ref = gps_ifd.get(piexif.GPSIFD.GPSLatitudeRef, b"N")
        lon_ref = gps_ifd.get(piexif.GPSIFD.GPSLongitudeRef, b"E")
        lat_vals = gps_ifd.get(piexif.GPSIFD.GPSLatitude)
        lon_vals = gps_ifd.get(piexif.GPSIFD.GPSLongitude)
        if not lat_vals or not lon_vals:
            return None, None
        lat = _dms_a_decimal(lat_vals)
        lon = _dms_a_decimal(lon_vals)
        if isinstance(lat_ref, bytes):
            lat_ref = lat_ref.decode("ascii", errors="replace")
        if isinstance(lon_ref, bytes):
            lon_ref = lon_ref.decode("ascii", errors="replace")
        if lat_ref.upper() == "S":
            lat = -lat
        if lon_ref.upper() == "W":
            lon = -lon
        return lat, lon
    except Exception:
        return None, None


def _dms_a_decimal(valores: tuple) -> float:
    """Convierte (grados, minutos, segundos) de racionales piexif a float."""

    def _r(v: Any) -> float:
        if isinstance(v, tuple) and len(v) == 2:
            num, den = v
            return float(num) / float(den) if den else 0.0
        return float(v)

    grados, minutos, segundos = valores
    return _r(grados) + _r(minutos) / 60.0 + _r(segundos) / 3600.0


def serializar_embedding(arr: np.ndarray) -> bytes:
    """Serializa un vector float32 a BLOB (tobytes)."""
    vec = np.asarray(arr, dtype=np.float32).reshape(-1)
    return vec.tobytes()


def deserializar_embedding(blob: bytes, dims: int = 512) -> np.ndarray:
    """Deserializa BLOB a array float32 de `dims` dimensiones."""
    arr = np.frombuffer(blob, dtype=np.float32)
    if arr.size != dims:
        raise ValueError(
            f"Embedding esperaba {dims} dims, llegó {arr.size}"
        )
    return np.array(arr, dtype=np.float32, copy=True)


def procesar_archivo(ruta: Ruta) -> dict[str, Any]:
    """
    Extrae todos los metadatos/hashes de una foto (sin embedding CLIP).

    Útil al indexar: pHash, SHA-256, EXIF, thumbnail, tamaño.
    """
    ruta_p = Path(ruta)
    meta = extraer_exif(ruta_p)
    return {
        "ruta_original": str(ruta_p.resolve()),
        "nombre_archivo": ruta_p.name,
        "hash_perceptual": hash_perceptual(ruta_p),
        "hash_sha256": hash_sha256(ruta_p),
        "thumbnail_blob": crear_thumbnail(ruta_p),
        "tamano_bytes": ruta_p.stat().st_size,
        "ancho": meta["ancho"],
        "alto": meta["alto"],
        "fecha_captura": meta["fecha_captura"],
        "gps_lat": meta["gps_lat"],
        "gps_lon": meta["gps_lon"],
        "camara": meta["camara"],
    }
