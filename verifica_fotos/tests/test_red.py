"""Tests de la red de detección de recaptura."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from recaptura.red import (
    LADO,
    Config,
    aumentar,
    cargar,
    crear_modelo,
    guardar,
    normalizar,
    preparar_imagen,
)


def _imagen(alto: int, ancho: int, semilla: int = 0) -> np.ndarray:
    rng = np.random.default_rng(semilla)
    return rng.integers(0, 255, (alto, ancho, 3), dtype=np.uint8)


@pytest.mark.parametrize("alto, ancho", [(700, 410), (410, 700), (1000, 586), (320, 320)])
def test_preparar_imagen_siempre_cuadrada(alto, ancho) -> None:
    salida = preparar_imagen(_imagen(alto, ancho))
    assert salida.shape == (LADO, LADO, 3)
    assert salida.dtype == np.uint8


def test_preparar_imagen_conserva_la_proporcion() -> None:
    """
    Deformar para encajar convertiría la orientación en un atajo: si las
    recapturas fueran verticales y los originales apaisados, la red aprendería
    la forma del rectángulo en vez del contenido.
    """
    vertical = np.zeros((800, 400, 3), dtype=np.uint8)
    vertical[:, :] = 200                       # contenido claro sobre relleno gris
    salida = preparar_imagen(vertical)

    filas_con_contenido = np.where((salida == 200).all(axis=2).any(axis=1))[0]
    cols_con_contenido = np.where((salida == 200).all(axis=2).any(axis=0))[0]
    alto_real = filas_con_contenido.max() - filas_con_contenido.min() + 1
    ancho_real = cols_con_contenido.max() - cols_con_contenido.min() + 1
    assert alto_real / ancho_real == pytest.approx(2.0, rel=0.05)


def test_preparar_imagen_centra_el_relleno() -> None:
    salida = preparar_imagen(np.full((400, 200, 3), 250, dtype=np.uint8))
    izq = int((salida[:, 0] == 114).all())
    der = int((salida[:, -1] == 114).all())
    assert izq == der == 1                     # relleno a ambos lados


def test_normalizar_produce_tensor_chw() -> None:
    t = normalizar(preparar_imagen(_imagen(700, 410)))
    assert tuple(t.shape) == (3, LADO, LADO)
    assert t.dtype.is_floating_point


def test_aumentar_conserva_forma_y_tipo() -> None:
    rng = np.random.default_rng(1)
    base = preparar_imagen(_imagen(700, 410))
    for _ in range(5):
        salida = aumentar(base, rng, jitter=0.10)
        assert salida.shape == base.shape and salida.dtype == np.uint8


def test_aumentar_sin_jitter_no_cambia_el_tono_medio() -> None:
    """
    La recaptura es más oscura y plana que el original: si el jitter fuera
    fuerte borraría justamente la señal que la red debe aprender.
    """
    rng = np.random.default_rng(2)
    base = np.full((LADO, LADO, 3), 120, dtype=np.uint8)
    salida = aumentar(base, rng, jitter=0.0)
    assert abs(float(salida.mean()) - 120) < 1.0


def test_aumentar_con_jitter_mueve_el_tono_pero_poco() -> None:
    rng = np.random.default_rng(3)
    base = np.full((LADO, LADO, 3), 120, dtype=np.uint8)
    medias = [float(aumentar(base, rng, jitter=0.10).mean()) for _ in range(20)]
    assert max(abs(m - 120) for m in medias) <= 120 * 0.12 + 1


def test_modelo_devuelve_un_logit_por_imagen() -> None:
    import torch

    modelo = crear_modelo(Config(lado=LADO))
    x = torch.stack([normalizar(preparar_imagen(_imagen(700, 410, s))) for s in range(3)])
    with torch.no_grad():
        y = modelo(x)
    assert tuple(y.shape) == (3,)


def test_congelado_solo_entrena_la_cabeza() -> None:
    congelado = crear_modelo(Config(congelado=True))
    n_congelado = sum(p.numel() for p in congelado.parameters() if p.requires_grad)
    n_cabeza = sum(p.numel() for p in congelado.cabeza.parameters())
    assert n_congelado == n_cabeza

    libre = crear_modelo(Config(congelado=False))
    n_libre = sum(p.numel() for p in libre.parameters() if p.requires_grad)
    assert n_libre > n_congelado


def test_guardar_y_cargar_preserva_las_predicciones(tmp_path: Path) -> None:
    import torch

    config = Config()
    modelo = crear_modelo(config)
    modelo.eval()
    x = torch.stack([normalizar(preparar_imagen(_imagen(700, 410, s))) for s in range(2)])
    with torch.no_grad():
        esperado = modelo(x)

    ruta = tmp_path / "modelo.pt"
    guardar(modelo, config, ruta)
    recargado, config2 = cargar(ruta)
    with torch.no_grad():
        obtenido = recargado(x)

    assert torch.allclose(esperado, obtenido, atol=1e-5)
    assert config2.backbone == config.backbone
    assert config2.lado == config.lado


def test_backbone_desconocido_falla_claro() -> None:
    with pytest.raises(ValueError, match="backbone desconocido"):
        crear_modelo(Config(backbone="inexistente"))
