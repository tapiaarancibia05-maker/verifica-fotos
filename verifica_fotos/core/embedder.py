"""Wrapper CLIP (open_clip): carga lazy, encode batch, L2-normalizado."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image

Ruta = Union[str, Path]

_DIM_EMBEDDING = 512
_instancia: Optional["Embedder"] = None
_lock_singleton = threading.Lock()


def obtener_embedder(
    modelo_nombre: str = "ViT-B-32",
    pretrained: str = "openai",
    dispositivo: str = "auto",
    forzar_nuevo: bool = False,
) -> "Embedder":
    """Singleton lazy del Embedder (arranque rápido de la app)."""
    global _instancia
    with _lock_singleton:
        if _instancia is None or forzar_nuevo:
            _instancia = Embedder(
                modelo_nombre=modelo_nombre,
                pretrained=pretrained,
                dispositivo=dispositivo,
            )
        return _instancia


def resetear_embedder() -> None:
    """Libera el singleton (útil en tests)."""
    global _instancia
    with _lock_singleton:
        if _instancia is not None:
            _instancia.descargar()
        _instancia = None


class Embedder:
    """
    Envuelve open_clip ViT-B/32.

    El modelo NO se carga en __init__; se carga en el primer encode
    (`_asegurar_modelo`). Así el arranque de la app queda < 2 s.
    """

    def __init__(
        self,
        modelo_nombre: str = "ViT-B-32",
        pretrained: str = "openai",
        dispositivo: str = "auto",
    ) -> None:
        if dispositivo not in ("cpu", "cuda", "auto"):
            raise ValueError("dispositivo debe ser 'cpu', 'cuda' o 'auto'")
        self.modelo_nombre = modelo_nombre
        self.pretrained = pretrained
        self.dispositivo_preferido = dispositivo
        self._dispositivo: Optional[str] = None
        self._modelo = None
        self._preprocess = None
        self._cargado = False
        self._lock = threading.Lock()
        self._error_carga: Optional[str] = None

    @property
    def identificador(self) -> str:
        """Identificador persistido en BD, ej. open_clip:ViT-B-32:openai."""
        return f"open_clip:{self.modelo_nombre}:{self.pretrained}"

    @property
    def esta_cargado(self) -> bool:
        return self._cargado

    @property
    def dispositivo(self) -> Optional[str]:
        """Dispositivo real en uso tras la carga ('cpu'/'cuda'), o None."""
        return self._dispositivo

    @property
    def error_carga(self) -> Optional[str]:
        return self._error_carga

    def estado_texto(self) -> str:
        """Texto para la barra de estado de la GUI."""
        if self._error_carga:
            return f"Modelo CLIP: error ({self._error_carga})"
        if not self._cargado:
            return "Modelo CLIP: no cargado"
        return f"Modelo CLIP: cargado ({self._dispositivo.upper()})"

    def _resolver_dispositivo(self) -> str:
        import torch

        if self.dispositivo_preferido == "cpu":
            return "cpu"
        if self.dispositivo_preferido == "cuda":
            if torch.cuda.is_available():
                return "cuda"
            raise RuntimeError("CUDA solicitado pero no disponible")
        # auto
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _asegurar_modelo(self) -> None:
        if self._cargado:
            return
        with self._lock:
            if self._cargado:
                return
            try:
                import open_clip
                import torch

                self._dispositivo = self._resolver_dispositivo()
                modelo, _, preprocess = open_clip.create_model_and_transforms(
                    self.modelo_nombre,
                    pretrained=self.pretrained,
                    device=self._dispositivo,
                )
                modelo.eval()
                self._modelo = modelo
                self._preprocess = preprocess
                self._cargado = True
                self._error_carga = None
                # Evitar warning unused en type checkers
                _ = torch
            except Exception as exc:
                self._error_carga = str(exc)
                raise RuntimeError(
                    f"No se pudo cargar CLIP ({self.identificador}): {exc}"
                ) from exc

    def cargar(self) -> None:
        """Fuerza la descarga/carga del modelo (botón 'Descargar modelo')."""
        self._asegurar_modelo()

    def descargar(self) -> None:
        """Libera el modelo de memoria (sin borrar pesos del cache)."""
        with self._lock:
            self._modelo = None
            self._preprocess = None
            self._cargado = False
            self._dispositivo = None

    def encode_imagen(self, imagen_pil: Image.Image) -> np.ndarray:
        """Vector float32 de 512 dims, L2-normalizado."""
        matriz = self.encode_batch([imagen_pil], batch_size=1)
        return matriz[0]

    def encode_batch(
        self,
        imagenes_pil: list[Image.Image],
        batch_size: int = 16,
    ) -> np.ndarray:
        """Procesa en lotes. Retorna matriz (N, 512) float32 L2-normalizada."""
        if not imagenes_pil:
            return np.zeros((0, _DIM_EMBEDDING), dtype=np.float32)

        self._asegurar_modelo()
        import torch

        assert self._modelo is not None and self._preprocess is not None
        vectores: list[np.ndarray] = []

        with torch.no_grad():
            for inicio in range(0, len(imagenes_pil), batch_size):
                lote = imagenes_pil[inicio : inicio + batch_size]
                tensores = torch.stack(
                    [self._preprocess(img.convert("RGB")) for img in lote]
                ).to(self._dispositivo)
                feats = self._modelo.encode_image(tensores)
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                vectores.append(feats.detach().cpu().numpy().astype(np.float32))

        return np.vstack(vectores)

    def encode_desde_ruta(self, ruta: Ruta) -> np.ndarray:
        """Abre la imagen desde disco y genera el embedding."""
        with Image.open(ruta) as img:
            rgb = img.convert("RGB")
            # Copia en memoria: encode_batch no debe depender del archivo abierto
            copia = rgb.copy()
        return self.encode_imagen(copia)

    @staticmethod
    def dim_embedding() -> int:
        return _DIM_EMBEDDING
