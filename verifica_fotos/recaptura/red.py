"""Red neuronal para detección intrínseca de recaptura.

Decide, mirando **una sola imagen**, si es la fotografía de una pantalla que
muestra otra fotografía. Complementa al matching entre órdenes de trabajo, que
solo funciona cuando la imagen original también está en el conjunto.

Por qué una CNN y no features a mano
------------------------------------
Medido sobre los grupos de reutilización confirmados, a la resolución real de
trabajo (~0.3 MP, que es lo que entrega TOA):

- moiré (interferencia de rejilla): AUC 0.39 → **destruido por el downscale**
- nitidez / energía de alta frecuencia: AUC ~0.70
- contraste global: AUC 0.35

Las features espectrales escritas a mano se quedan sin material. Una CNN puede
aprender lo que no se puede escribir: reflejos, el brillo plano de una pantalla,
un bisel parcial en el borde, el encuadre típico de foto-de-foto.

Y a 400×700 la imagen entera cabe en la entrada de la red, así que el muestreo
por parches de `caracteristicas.py` deja de tener sentido: se diseñó para
preservar el moiré, que ya no está.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

LADO = 320                 # entrada cuadrada; ver `preparar_imagen`
MEDIA_IMAGENET = (0.485, 0.456, 0.406)
DESV_IMAGENET = (0.229, 0.224, 0.225)

BACKBONES = ("mobilenet_v3_small", "efficientnet_b0", "resnet18")


@dataclass
class Config:
    """Parámetros de entrenamiento."""

    backbone: str = "mobilenet_v3_small"
    congelado: bool = True        # Fase 1: solo la cabeza. Fase 2: ajuste fino.
    lado: int = LADO
    epocas: int = 12
    batch: int = 16
    lr: float = 1e-3
    lr_backbone: float = 1e-4     # solo si congelado=False
    peso_decay: float = 1e-4
    # Aumentación de tono: la recaptura es más oscura y plana que el original,
    # así que un jitter fuerte borra justamente la señal. Se deja suave para
    # evitar que la red memorice la exposición exacta de cada foto, sin destruir
    # la diferencia de clase.
    jitter: float = 0.10
    semilla: int = 42


def preparar_imagen(arr_rgb: np.ndarray, lado: int = LADO) -> np.ndarray:
    """
    Lleva la imagen a `lado`×`lado` **conservando la proporción**, con relleno.

    Deformar para encajar convertiría la orientación en un atajo: si las
    recapturas fueran mayoritariamente verticales y los originales apaisados, la
    red aprendería la forma del rectángulo en vez del contenido.
    """
    import cv2

    alto, ancho = arr_rgb.shape[:2]
    escala = lado / max(alto, ancho)
    nuevo = (max(1, int(round(ancho * escala))), max(1, int(round(alto * escala))))
    redim = cv2.resize(arr_rgb, nuevo, interpolation=cv2.INTER_AREA)

    lienzo = np.full((lado, lado, 3), 114, dtype=np.uint8)   # gris neutro
    y0 = (lado - redim.shape[0]) // 2
    x0 = (lado - redim.shape[1]) // 2
    lienzo[y0 : y0 + redim.shape[0], x0 : x0 + redim.shape[1]] = redim
    return lienzo


def normalizar(arr_rgb: np.ndarray):
    """uint8 HWC → tensor float CHW normalizado con estadísticas de ImageNet."""
    import torch

    x = torch.from_numpy(arr_rgb.astype(np.float32) / 255.0).permute(2, 0, 1)
    media = torch.tensor(MEDIA_IMAGENET).view(3, 1, 1)
    desv = torch.tensor(DESV_IMAGENET).view(3, 1, 1)
    return (x - media) / desv


def crear_backbone(nombre: str, congelado: bool):
    """Backbone preentrenado en ImageNet, sin su clasificador."""
    import torch.nn as nn
    from torchvision import models

    if nombre == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        dim = m.classifier[0].in_features
        m.classifier = nn.Identity()
    elif nombre == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        dim = m.classifier[1].in_features
        m.classifier = nn.Identity()
    elif nombre == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        dim = m.fc.in_features
        m.fc = nn.Identity()
    else:
        raise ValueError(f"backbone desconocido: {nombre}. Opciones: {BACKBONES}")

    if congelado:
        for p in m.parameters():
            p.requires_grad = False
        m.eval()
    return m, dim


def crear_modelo(config: Config):
    """Backbone + cabeza binaria."""
    import torch.nn as nn

    backbone, dim = crear_backbone(config.backbone, config.congelado)

    class DetectorRed(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = backbone
            self.cabeza = nn.Sequential(
                nn.Dropout(0.2),
                nn.Linear(dim, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(128, 1),
            )

        def forward(self, x):
            return self.cabeza(self.backbone(x)).squeeze(-1)

    return DetectorRed()


def aumentar(arr_rgb: np.ndarray, rng: np.random.Generator, jitter: float) -> np.ndarray:
    """Aumentación suave: geometría sí, tono con cuidado (ver `Config.jitter`)."""
    import cv2

    x = arr_rgb
    if rng.random() < 0.5:
        x = x[:, ::-1]                      # espejo horizontal
    if rng.random() < 0.5:                  # rotación pequeña
        ang = float(rng.uniform(-5, 5))
        h, w = x.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        x = cv2.warpAffine(x, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.5:                  # recorte aleatorio suave
        h, w = x.shape[:2]
        f = float(rng.uniform(0.88, 1.0))
        nh, nw = int(h * f), int(w * f)
        y0 = int(rng.integers(0, h - nh + 1))
        x0 = int(rng.integers(0, w - nw + 1))
        x = cv2.resize(x[y0 : y0 + nh, x0 : x0 + nw], (w, h), interpolation=cv2.INTER_LINEAR)
    if jitter > 0:
        brillo = 1.0 + float(rng.uniform(-jitter, jitter))
        contraste = 1.0 + float(rng.uniform(-jitter, jitter))
        media = x.reshape(-1, 3).mean(axis=0)
        x = np.clip((x.astype(np.float32) - media) * contraste + media * brillo, 0, 255)
        x = x.astype(np.uint8)
    return np.ascontiguousarray(x)


def guardar(modelo, config: Config, ruta: Path | str) -> None:
    import torch

    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"estado": modelo.state_dict(), "config": vars(config)}, str(ruta))


def cargar(ruta: Path | str):
    """Devuelve (modelo en modo evaluación, config)."""
    import torch

    bulto = torch.load(str(ruta), map_location="cpu", weights_only=False)
    config = Config(**bulto["config"])
    modelo = crear_modelo(config)
    modelo.load_state_dict(bulto["estado"])
    modelo.eval()
    return modelo, config
