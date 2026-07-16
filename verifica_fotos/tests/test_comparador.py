"""Tests unitarios de core.comparador — sin CLIP real (embeddings mock)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from core.comparador import Comparador, es_match_positivo
from core.db import BaseDatos, fecha_iso_ahora
from core.hasher import serializar_embedding
from core.indice_vectorial import IndiceVectorial
from core.modelos import (
    CLAVE_TOP_K_CANDIDATOS,
    CLAVE_UMBRAL_COSENO,
    CLAVE_UMBRAL_PHASH,
    CLAVE_UMBRAL_PHASH_AMPLIO,
    CONFIG_DEFAULTS,
    RESULTADO_FALSO_POSITIVO,
    RESULTADO_ORIGINAL,
    RESULTADO_SOSPECHOSA,
    Foto,
    MODO_HIBRIDO,
)


def _phash_con_distancia(base_hex: str, dist: int) -> str:
    """Genera un pHash hex a exactamente `dist` bits Hamming de `base_hex`."""
    x = int(base_hex, 16)
    for i in range(dist):
        x ^= 1 << i
    return f"{x:016x}"


def _par_embeddings(sim_coseno: float) -> tuple[np.ndarray, np.ndarray]:
    """Dos vectores float32 L2-normalizados con similitud coseno exacta."""
    a = np.zeros(512, dtype=np.float32)
    a[0] = 1.0
    b = np.zeros(512, dtype=np.float32)
    b[0] = np.float32(sim_coseno)
    b[1] = np.float32(np.sqrt(max(0.0, 1.0 - float(sim_coseno) ** 2)))
    return a, b


def _umbrales_desde_config() -> dict:
    return {
        "umbral_phash": int(CONFIG_DEFAULTS[CLAVE_UMBRAL_PHASH]),
        "umbral_phash_amplio": int(CONFIG_DEFAULTS[CLAVE_UMBRAL_PHASH_AMPLIO]),
        "umbral_coseno": float(CONFIG_DEFAULTS[CLAVE_UMBRAL_COSENO]),
        "top_k": int(CONFIG_DEFAULTS[CLAVE_TOP_K_CANDIDATOS]),
    }


def _insertar_foto(
    bd: BaseDatos,
    *,
    nombre: str,
    phash: str,
    embedding: np.ndarray,
    sha_suffix: str,
) -> int:
    foto = Foto(
        ruta_original=f"C:\\base\\{nombre}",
        nombre_archivo=nombre,
        hash_perceptual=phash,
        hash_sha256=(sha_suffix * 64)[:64],
        embedding_blob=serializar_embedding(embedding),
        embedding_modelo="mock:test",
        fecha_agregado=fecha_iso_ahora(),
        tamano_bytes=100,
        ancho=64,
        alto=64,
    )
    return bd.insertar_foto(foto)


@pytest.fixture()
def umbrales() -> dict:
    return _umbrales_desde_config()


def test_recaptura_clara_sospechosa(tmp_path: Path, umbrales: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """pHash dist=6 + cos=0.92 → sospechosa con match a la original."""
    base_phash = "ffffffffffffffff"
    cand_phash = _phash_con_distancia(base_phash, 6)
    emb_base, emb_cand = _par_embeddings(0.92)

    bd = BaseDatos(tmp_path / "recap.db")
    idx = IndiceVectorial(dim=512)
    foto_id = _insertar_foto(
        bd, nombre="original.jpg", phash=base_phash, embedding=emb_base, sha_suffix="a"
    )
    idx.agregar([foto_id], emb_base.reshape(1, -1))

    monkeypatch.setattr("core.comparador.hash_perceptual", lambda _ruta: cand_phash)

    emb = MagicMock()
    emb.encode_desde_ruta.return_value = emb_cand

    comparador = Comparador(
        bd,
        idx,
        emb,
        umbral_phash=umbrales["umbral_phash"],
        umbral_phash_amplio=umbrales["umbral_phash_amplio"],
        umbral_coseno=umbrales["umbral_coseno"],
        top_k=umbrales["top_k"],
        modo=MODO_HIBRIDO,
        guardar_en_bd=False,
    )
    res = comparador.verificar(tmp_path / "candidata.jpg")

    assert res.resultado == RESULTADO_SOSPECHOSA
    assert res.foto_match_id == foto_id
    assert res.distancia_phash == 6
    assert res.similitud_coseno == pytest.approx(0.92, abs=1e-3)
    assert es_match_positivo(res.resultado) is True
    bd.cerrar()


def test_falso_positivo_phash_rechazado_por_clip(
    tmp_path: Path, umbrales: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """pHash dist=10 (candidato) pero cos=0.72 → falso_positivo, no match positivo."""
    base_phash = "aaaaaaaaaaaaaaaa"
    cand_phash = _phash_con_distancia(base_phash, 10)
    emb_base, emb_cand = _par_embeddings(0.72)

    bd = BaseDatos(tmp_path / "fp.db")
    idx = IndiceVectorial(dim=512)
    foto_id = _insertar_foto(
        bd, nombre="parecida.jpg", phash=base_phash, embedding=emb_base, sha_suffix="b"
    )
    idx.agregar([foto_id], emb_base.reshape(1, -1))

    monkeypatch.setattr("core.comparador.hash_perceptual", lambda _ruta: cand_phash)
    emb = MagicMock()
    emb.encode_desde_ruta.return_value = emb_cand

    comparador = Comparador(
        bd,
        idx,
        emb,
        umbral_phash=umbrales["umbral_phash"],
        umbral_phash_amplio=umbrales["umbral_phash_amplio"],
        umbral_coseno=umbrales["umbral_coseno"],
        top_k=umbrales["top_k"],
        modo=MODO_HIBRIDO,
        guardar_en_bd=False,
    )
    res = comparador.verificar(tmp_path / "candidata.jpg")

    assert res.resultado == RESULTADO_FALSO_POSITIVO
    assert es_match_positivo(res.resultado) is False
    assert res.foto_match_id is None
    assert res.distancia_phash == 10
    assert res.similitud_coseno == pytest.approx(0.72, abs=1e-3)
    # El candidato en BD sigue siendo el de referencia
    assert foto_id == 1
    bd.cerrar()


def test_foto_genuinamente_original(
    tmp_path: Path, umbrales: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """pHash dist=25 + cos=0.68 → original, sin foto_match_id."""
    phash_a = "1111111111111111"
    phash_b = "2222222222222222"
    cand_phash = _phash_con_distancia(phash_a, 25)

    emb_a, _ = _par_embeddings(0.10)
    emb_b = np.zeros(512, dtype=np.float32)
    emb_b[2] = 1.0
    # Candidata lejos de ambas (cos ~0.68 con la mejor = emb_a vía eje 0)
    emb_cand = np.zeros(512, dtype=np.float32)
    emb_cand[0] = np.float32(0.68)
    emb_cand[3] = np.float32(np.sqrt(1.0 - 0.68**2))

    bd = BaseDatos(tmp_path / "orig.db")
    idx = IndiceVectorial(dim=512)
    id_a = _insertar_foto(
        bd, nombre="base_a.jpg", phash=phash_a, embedding=emb_a, sha_suffix="c"
    )
    id_b = _insertar_foto(
        bd, nombre="base_b.jpg", phash=phash_b, embedding=emb_b, sha_suffix="d"
    )
    idx.agregar([id_a, id_b], np.stack([emb_a, emb_b], axis=0))

    monkeypatch.setattr("core.comparador.hash_perceptual", lambda _ruta: cand_phash)
    emb = MagicMock()
    emb.encode_desde_ruta.return_value = emb_cand

    comparador = Comparador(
        bd,
        idx,
        emb,
        umbral_phash=umbrales["umbral_phash"],
        umbral_phash_amplio=umbrales["umbral_phash_amplio"],
        umbral_coseno=umbrales["umbral_coseno"],
        top_k=umbrales["top_k"],
        modo=MODO_HIBRIDO,
        guardar_en_bd=False,
    )
    res = comparador.verificar(tmp_path / "nueva.jpg")

    assert res.resultado == RESULTADO_ORIGINAL
    assert res.foto_match_id is None
    assert es_match_positivo(res.resultado) is False
    assert res.similitud_coseno == pytest.approx(0.68, abs=1e-2)
    bd.cerrar()
