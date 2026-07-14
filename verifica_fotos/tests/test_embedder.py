"""Tests del Embedder con mock completo (no requieren pesos CLIP reales)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from core.embedder import Embedder, obtener_embedder, resetear_embedder


@pytest.fixture(autouse=True)
def _limpiar_singleton() -> None:
    resetear_embedder()
    yield
    resetear_embedder()


@pytest.fixture()
def torch_y_open_clip_mock(monkeypatch: pytest.MonkeyPatch):
    """Inyecta módulos torch y open_clip falsos en sys.modules."""
    torch_mod = ModuleType("torch")

    class FakeTensor:
        def __init__(self, data: np.ndarray):
            self._data = np.asarray(data, dtype=np.float32)

        @property
        def shape(self):
            return self._data.shape

        def to(self, device):
            return self

        def norm(self, dim=-1, keepdim=True):
            n = np.linalg.norm(self._data, axis=dim, keepdims=keepdim)
            return FakeTensor(n)

        def clamp_min(self, v):
            return FakeTensor(np.maximum(self._data, v))

        def __truediv__(self, other: "FakeTensor"):
            return FakeTensor(self._data / other._data)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self._data.copy()

        def __getitem__(self, idx):
            return FakeTensor(self._data[idx])

    class NoGrad:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def zeros(*shape):
        return FakeTensor(np.zeros(shape, dtype=np.float32))

    def stack(tensors):
        arrs = [t._data for t in tensors]
        return FakeTensor(np.stack(arrs, axis=0))

    def randn(*shape):
        rng = np.random.default_rng(42)
        return FakeTensor(rng.standard_normal(shape).astype(np.float32))

    torch_mod.Tensor = FakeTensor
    torch_mod.zeros = zeros
    torch_mod.stack = stack
    torch_mod.randn = randn
    torch_mod.no_grad = NoGrad
    torch_mod.cuda = MagicMock()
    torch_mod.cuda.is_available = lambda: False

    open_clip_mod = ModuleType("open_clip")

    def create_model_and_transforms(nombre, pretrained, device="cpu"):
        def preprocess(img: Image.Image):
            return zeros(3, 224, 224)

        modelo = MagicMock()

        def encode_image(batch: FakeTensor):
            n = batch.shape[0]
            # Vectores distintos por fila, no normalizados aún
            base = np.arange(n * 512, dtype=np.float32).reshape(n, 512) + 1.0
            return FakeTensor(base)

        modelo.encode_image.side_effect = encode_image
        modelo.eval = MagicMock(return_value=None)
        return modelo, None, preprocess

    open_clip_mod.create_model_and_transforms = create_model_and_transforms

    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "open_clip", open_clip_mod)
    yield torch_mod, open_clip_mod


def test_identificador_y_estado_sin_cargar() -> None:
    emb = Embedder(modelo_nombre="ViT-B-32", pretrained="openai", dispositivo="cpu")
    assert emb.identificador == "open_clip:ViT-B-32:openai"
    assert emb.esta_cargado is False
    assert "no cargado" in emb.estado_texto()
    assert Embedder.dim_embedding() == 512


def test_encode_imagen_y_batch(torch_y_open_clip_mock) -> None:
    emb = Embedder(dispositivo="cpu")
    img_a = Image.new("RGB", (64, 64), color=(10, 20, 30))
    img_b = Image.new("RGB", (80, 40), color=(200, 100, 50))

    vec = emb.encode_imagen(img_a)
    assert emb.esta_cargado is True
    assert "cargado (CPU)" in emb.estado_texto()
    assert vec.shape == (512,)
    assert vec.dtype == np.float32
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4

    matriz = emb.encode_batch([img_a, img_b], batch_size=1)
    assert matriz.shape == (2, 512)
    for fila in matriz:
        assert abs(float(np.linalg.norm(fila)) - 1.0) < 1e-4


def test_encode_desde_ruta_y_singleton(torch_y_open_clip_mock, tmp_path: Path) -> None:
    ruta = tmp_path / "foto.jpg"
    Image.new("RGB", (32, 32), color=(1, 2, 3)).save(ruta)

    a = obtener_embedder(dispositivo="cpu")
    b = obtener_embedder(dispositivo="cpu")
    assert a is b

    vec = a.encode_desde_ruta(ruta)
    assert vec.shape == (512,)
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4
