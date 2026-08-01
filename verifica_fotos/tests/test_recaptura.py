"""Tests del detector intrínseco de recaptura (features espectrales + logística)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from recaptura.caracteristicas import (
    NOMBRES_FEATURES,
    features_foto,
    features_parche,
    muestrear_parches,
)
from recaptura.datos import construir_grupos
from recaptura.modelo import (
    DetectorRecaptura,
    agregar_scores,
    auc_roc,
    metricas_en_umbral,
)


def _parche_moire(lado: int = 256, periodo: float = 3.2) -> np.ndarray:
    """Patrón sinusoidal de alta frecuencia: proxy del moiré de una pantalla."""
    yy, xx = np.mgrid[0:lado, 0:lado]
    onda = np.sin(2 * np.pi * xx / periodo) * np.sin(2 * np.pi * yy / (periodo * 1.13))
    return np.clip(128 + 60 * onda, 0, 255).astype(np.uint8)


def _parche_liso(lado: int = 256) -> np.ndarray:
    """Degradado suave: escena real sin interferencia de grilla."""
    yy, xx = np.mgrid[0:lado, 0:lado]
    grad = (xx + yy) / (2.0 * lado)
    return np.clip(40 + 170 * grad, 0, 255).astype(np.uint8)


def test_features_parche_dimension_y_finitud() -> None:
    f = features_parche(_parche_moire())
    assert f.shape == (len(NOMBRES_FEATURES),)
    assert np.all(np.isfinite(f))


def _parche_ruido(lado: int = 256, semilla: int = 0) -> np.ndarray:
    """Textura de banda ancha: lo que parece una escena real en frecuencia."""
    rng = np.random.default_rng(semilla)
    return np.clip(rng.normal(128, 40, (lado, lado)), 0, 255).astype(np.uint8)


def test_pico_anillo_detecta_rejilla_periodica() -> None:
    """
    Debe reaccionar a estructura PERIÓDICA discreta, no a brillo ni a textura.

    El control importante es el ruido de banda ancha: un degradado liso tiene
    el espectro casi vacío y cualquier medida normalizada por la dispersión del
    propio anillo se dispara ahí (fue el bug que este test encontró).
    """
    idx = NOMBRES_FEATURES.index("fft_pico_anillo")
    pico_moire = features_parche(_parche_moire())[idx]
    pico_liso = features_parche(_parche_liso())[idx]
    pico_ruido = features_parche(_parche_ruido())[idx]

    assert pico_moire > pico_ruido
    assert pico_moire > pico_liso
    # Sin periodicidad, liso y ruido deben quedar en el mismo rango bajo
    assert abs(pico_liso - pico_ruido) < 0.5 * (pico_moire - pico_ruido)


def test_muestrear_parches_prefiere_textura() -> None:
    """Los parches elegidos deben caer en la mitad con detalle, no en la plana."""
    img = np.zeros((512, 1024), dtype=np.uint8)
    img[:, 512:] = _parche_moire(512, periodo=3.0)[:512, :512]
    coords = muestrear_parches(img, n=4, lado=256)
    assert coords, "debe devolver al menos un parche"
    assert all(x >= 384 for _y, x in coords)


def test_features_foto_sin_resize(tmp_path: Path) -> None:
    """features_foto trabaja a resolución nativa y devuelve una fila por parche."""
    ruta = tmp_path / "sintetica.png"
    Image.fromarray(_parche_moire(768), mode="L").convert("RGB").save(ruta)
    m = features_foto(ruta, n_parches=4)
    assert m.ndim == 2 and m.shape[1] == len(NOMBRES_FEATURES)
    assert 1 <= m.shape[0] <= 4
    assert np.all(np.isfinite(m))


def test_detector_aprende_problema_separable() -> None:
    rng = np.random.default_rng(42)
    X = np.vstack([rng.normal(0, 1, (60, 5)), rng.normal(3, 1, (60, 5))])
    y = np.concatenate([np.zeros(60), np.ones(60)])
    det = DetectorRecaptura().entrenar(X, y)
    assert auc_roc(y, det.predecir_proba(X)) > 0.95


def test_detector_guardar_cargar(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    X = np.vstack([rng.normal(0, 1, (30, 4)), rng.normal(2.5, 1, (30, 4))])
    y = np.concatenate([np.zeros(30), np.ones(30)])
    det = DetectorRecaptura().entrenar(X, y, nombres_features=["a", "b", "c", "d"])
    esperado = det.predecir_proba(X)

    ruta = tmp_path / "det.json"
    det.guardar(ruta)
    recargado = DetectorRecaptura.cargar(ruta)
    assert np.allclose(recargado.predecir_proba(X), esperado)
    assert recargado.nombres_features == ["a", "b", "c", "d"]


def test_agregar_scores_usa_top_k() -> None:
    """Una recaptura muestra moiré solo en algunas regiones: el top-k lo captura."""
    scores = np.array([0.9, 0.85, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert agregar_scores(scores, top_k=3) == pytest.approx(0.85)
    assert agregar_scores(scores, top_k=8) < 0.45
    assert agregar_scores(np.array([]), top_k=3) == 0.0


def test_auc_y_metricas_en_umbral() -> None:
    y = np.array([0, 0, 1, 1])
    assert auc_roc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert auc_roc(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)

    met = metricas_en_umbral(y, np.array([0.1, 0.6, 0.8, 0.4]), 0.5)
    assert (met["tp"], met["fp"], met["fn"], met["tn"]) == (1, 1, 1, 1)
    assert met["recall"] == pytest.approx(0.5)
    assert met["precision"] == pytest.approx(0.5)


def test_grupos_unen_recaptura_con_su_original(tmp_path: Path) -> None:
    """Recaptura y original son la misma escena: deben compartir grupo."""
    pares = tmp_path / "pares.csv"
    pares.write_text(
        "recaptura,original\nIMG_1.HEIC,base_a.jpg\n",
        encoding="utf-8",
    )
    nombres = ["IMG_1.HEIC", "base_a.jpg", "base_b.jpg", "base_c.jpg"]
    grupos = construir_grupos(nombres, pares_csv=pares, hermanos=[("base_b.jpg", "base_c.jpg")])

    assert grupos["IMG_1.HEIC"] == grupos["base_a.jpg"]
    assert grupos["base_b.jpg"] == grupos["base_c.jpg"]
    assert grupos["base_a.jpg"] != grupos["base_b.jpg"]
