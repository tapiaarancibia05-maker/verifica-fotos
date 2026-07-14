"""Indexación de carpetas: pHash + SHA + CLIP → BD + FAISS."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np
from PIL import Image

from core.db import BaseDatos, fecha_iso_ahora
from core.embedder import Embedder
from core.hasher import EXTENSIONES, procesar_archivo, serializar_embedding
from core.indice_vectorial import IndiceVectorial
from core.modelos import Foto

Ruta = Union[str, Path]
ProgresoFn = Callable[[int, int, str], None]


def listar_imagenes(carpeta: Ruta, recursivo: bool = True) -> list[Path]:
    raiz = Path(carpeta)
    if recursivo:
        rutas = [p for p in raiz.rglob("*") if p.suffix.lower() in EXTENSIONES]
    else:
        rutas = [p for p in raiz.iterdir() if p.suffix.lower() in EXTENSIONES]
    return sorted(rutas)


def indexar_carpeta(
    carpeta: Ruta,
    bd: BaseDatos,
    indice: IndiceVectorial,
    embedder: Embedder,
    *,
    batch_size: int = 16,
    etiqueta: Optional[str] = None,
    ruta_indice: Optional[Ruta] = None,
    callback_progreso: Optional[ProgresoFn] = None,
) -> dict:
    """
    Procesa recursivamente una carpeta y agrega fotos nuevas a BD + FAISS.

    Omite SHA-256 ya existentes. Retorna estadísticas.
    """
    rutas = listar_imagenes(carpeta)
    total = len(rutas)
    agregadas = 0
    omitidas = 0
    errores = 0

    # Acumular batch para embeddings CLIP
    pendientes: list[tuple[Path, dict]] = []

    def flush_batch() -> None:
        nonlocal agregadas, errores
        if not pendientes:
            return
        imagenes: list[Image.Image] = []
        for ruta, _meta in pendientes:
            imagenes.append(Image.open(ruta).convert("RGB"))
        try:
            matriz = embedder.encode_batch(imagenes, batch_size=batch_size)
        finally:
            for im in imagenes:
                im.close()

        ids_nuevos: list[int] = []
        emb_nuevos: list[np.ndarray] = []
        for i, (ruta, meta) in enumerate(pendientes):
            try:
                foto = Foto(
                    ruta_original=meta["ruta_original"],
                    nombre_archivo=meta["nombre_archivo"],
                    hash_perceptual=meta["hash_perceptual"],
                    hash_sha256=meta["hash_sha256"],
                    embedding_blob=serializar_embedding(matriz[i]),
                    embedding_modelo=embedder.identificador,
                    fecha_agregado=fecha_iso_ahora(),
                    tamano_bytes=meta["tamano_bytes"],
                    ancho=meta["ancho"],
                    alto=meta["alto"],
                    fecha_captura=meta["fecha_captura"],
                    gps_lat=meta["gps_lat"],
                    gps_lon=meta["gps_lon"],
                    camara=meta["camara"],
                    thumbnail_blob=meta["thumbnail_blob"],
                    etiqueta=etiqueta,
                )
                foto_id = bd.insertar_foto(foto)
                ids_nuevos.append(foto_id)
                emb_nuevos.append(matriz[i])
                agregadas += 1
            except Exception:
                errores += 1
        if ids_nuevos:
            indice.agregar(ids_nuevos, np.stack(emb_nuevos, axis=0))
        pendientes.clear()

    for i, ruta in enumerate(rutas, start=1):
        if callback_progreso:
            callback_progreso(i, total, ruta.name)
        try:
            meta = procesar_archivo(ruta)
            if bd.obtener_foto_por_sha256(meta["hash_sha256"]) is not None:
                omitidas += 1
                continue
            pendientes.append((ruta, meta))
            if len(pendientes) >= batch_size:
                flush_batch()
        except Exception:
            errores += 1

    flush_batch()

    if ruta_indice is not None and agregadas > 0:
        indice.guardar(ruta_indice)

    return {
        "total": total,
        "agregadas": agregadas,
        "omitidas": omitidas,
        "errores": errores,
    }
