"""Tests unitarios para core.db y core.modelos."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from core.db import BaseDatos, fecha_iso_ahora
from core.modelos import (
    CLAVE_UMBRAL_PHASH,
    CONFIG_DEFAULTS,
    Foto,
    ResultadoVerificacion,
    RESULTADO_ORIGINAL,
)


@pytest.fixture()
def bd(tmp_path: Path) -> BaseDatos:
    ruta = tmp_path / "test.db"
    base = BaseDatos(ruta)
    yield base
    base.cerrar()


def _foto_demo(sha: str = "a" * 64, phash: str = "0123456789abcdef") -> Foto:
    return Foto(
        ruta_original=r"C:\fotos\demo.jpg",
        nombre_archivo="demo.jpg",
        hash_perceptual=phash,
        hash_sha256=sha,
        embedding_blob=b"\x00" * 16,
        embedding_modelo="open_clip:ViT-B-32:openai",
        fecha_agregado=fecha_iso_ahora(),
        tamano_bytes=1024,
        ancho=100,
        alto=100,
        etiqueta="OT-1001",
    )


def test_schema_y_config_defaults(bd: BaseDatos) -> None:
    assert bd.contar_fotos() == 0
    for clave, valor in CONFIG_DEFAULTS.items():
        assert bd.obtener_config(clave) == valor


def test_crud_foto(bd: BaseDatos) -> None:
    foto = _foto_demo()
    foto_id = bd.insertar_foto(foto)
    assert foto_id >= 1
    assert bd.contar_fotos() == 1

    recuperada = bd.obtener_foto(foto_id)
    assert recuperada is not None
    assert recuperada.nombre_archivo == "demo.jpg"
    assert recuperada.hash_sha256 == foto.hash_sha256
    assert recuperada.tiene_embedding is True

    bd.actualizar_foto(foto_id, etiqueta="OT-9999")
    assert bd.obtener_foto(foto_id).etiqueta == "OT-9999"

    bd.eliminar_foto(foto_id)
    assert bd.contar_fotos() == 0
    assert bd.obtener_foto(foto_id) is None


def test_unicidad_sha256(bd: BaseDatos) -> None:
    bd.insertar_foto(_foto_demo(sha="b" * 64))
    with pytest.raises(Exception):
        bd.insertar_foto(_foto_demo(sha="b" * 64))


def test_candidatos_por_phash(bd: BaseDatos) -> None:
    # Distancia 0
    bd.insertar_foto(_foto_demo(sha="c" * 64, phash="ffffffffffffffff"))
    # Distancia 1 (un bit distinto)
    bd.insertar_foto(_foto_demo(sha="d" * 64, phash="fffffffffffffffe"))
    # Distancia alta
    bd.insertar_foto(_foto_demo(sha="e" * 64, phash="0000000000000000"))

    cands = bd.candidatos_por_phash("ffffffffffffffff", umbral_hamming=2)
    assert len(cands) == 2
    assert cands[0][1] == 0
    assert cands[1][1] == 1


def test_insertar_verificacion_y_config(bd: BaseDatos) -> None:
    foto_id = bd.insertar_foto(_foto_demo(sha="f" * 64))
    res = ResultadoVerificacion(
        ruta_verificada=r"C:\sospecha.jpg",
        hash_perceptual="ffffffffffffffff",
        resultado=RESULTADO_ORIGINAL,
        razon="Sin match confiable",
        umbral_phash=12,
        umbral_coseno=0.85,
        fecha=fecha_iso_ahora(),
        foto_match_id=foto_id,
        distancia_phash=20,
        similitud_coseno=0.4,
    )
    vid = bd.insertar_verificacion(res)
    assert vid >= 1
    lista = bd.listar_verificaciones()
    assert len(lista) == 1
    assert lista[0].resultado == RESULTADO_ORIGINAL

    bd.establecer_config(CLAVE_UMBRAL_PHASH, "15")
    assert bd.obtener_config(CLAVE_UMBRAL_PHASH) == "15"


def test_verificar_integridad(bd: BaseDatos) -> None:
    bd.insertar_foto(_foto_demo(sha="1" * 64))
    info = bd.verificar_integridad()
    assert info["total_fotos"] == 1
    assert info["sin_embedding"] == 0
    assert info["ok"] is True
