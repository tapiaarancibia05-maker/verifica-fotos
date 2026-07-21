"""Utilidades compartidas de experimentos bloque 4."""

from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np
from PIL import Image

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

RAIZ = Path(__file__).resolve().parents[1]
BENCH = RAIZ / "bench_real"
PARES_CSV = BENCH / "pares.csv"


def abrir_rgb(ruta: Path) -> Image.Image:
    with Image.open(ruta) as img:
        return img.convert("RGB")


def pil_a_np(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def np_a_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")


def cargar_pares(ruta: Path = PARES_CSV) -> list[dict]:
    if not ruta.exists():
        raise FileNotFoundError(
            f"No existe {ruta}. Crea bench_real/pares.csv con columnas "
            "recaptura,original (y opcionalmente confianza,nota)."
        )
    with open(ruta, encoding="utf-8-sig", newline="") as f:
        filas = list(csv.DictReader(f))
    if not filas:
        raise ValueError(f"{ruta} está vacío")
    for fila in filas:
        if "recaptura" not in fila or "original" not in fila:
            raise ValueError("pares.csv debe tener columnas recaptura,original")
    return filas


def l2_norm(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return v
    return v / n


def coseno(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(l2_norm(a), l2_norm(b)))


def es_casi_duplicado(
    *,
    dist_phash: int | None = None,
    cos: float | None = None,
    umbral_phash: int = 10,
    umbral_cos: float = 0.97,
) -> bool:
    """Casi-duplicado operacional: pHash ≤ 10 o coseno ≥ 0.97."""
    if dist_phash is not None and dist_phash <= umbral_phash:
        return True
    if cos is not None and cos >= umbral_cos:
        return True
    return False


def es_acierto_hermano(
    match_nombre: str | None,
    original_esperado: str,
    *,
    phash_por_nombre: dict[str, object] | None = None,
    emb_por_nombre: dict[str, np.ndarray] | None = None,
    distancia_hamming_fn=None,
) -> bool:
    """
    Acierto si el match es el original exacto O un casi-duplicado suyo
    (pHash ≤ 10 o coseno ≥ 0.97 entre match y original esperado).
    """
    if not match_nombre:
        return False
    if match_nombre == original_esperado:
        return True
    dist = None
    cos = None
    if (
        phash_por_nombre is not None
        and distancia_hamming_fn is not None
        and match_nombre in phash_por_nombre
        and original_esperado in phash_por_nombre
    ):
        dist = int(
            distancia_hamming_fn(
                phash_por_nombre[match_nombre],
                phash_por_nombre[original_esperado],
            )
        )
    if (
        emb_por_nombre is not None
        and match_nombre in emb_por_nombre
        and original_esperado in emb_por_nombre
    ):
        cos = coseno(emb_por_nombre[match_nombre], emb_por_nombre[original_esperado])
    return es_casi_duplicado(dist_phash=dist, cos=cos)
