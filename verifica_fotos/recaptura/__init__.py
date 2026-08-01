"""Detección intrínseca de recapturas (foto de pantalla) — sin necesitar la original.

Problema distinto al de `core/comparador.py`:
    - comparador  → ¿esta foto coincide con alguna otra? (necesita el par)
    - recaptura   → ¿esta foto es la foto de una pantalla? (una sola imagen)

Baseline por parches a resolución nativa + features espectrales + regresión
logística. Sin torch: el moiré vive en la alta frecuencia y se destruye al
redimensionar, así que aquí no se redimensiona nada.
"""

from recaptura.caracteristicas import (
    NOMBRES_FEATURES,
    features_foto,
    features_parche,
    muestrear_parches,
)
from recaptura.datos import Muestra, cargar_dataset, construir_grupos
from recaptura.modelo import DetectorRecaptura, agregar_scores

__all__ = [
    "NOMBRES_FEATURES",
    "features_foto",
    "features_parche",
    "muestrear_parches",
    "Muestra",
    "cargar_dataset",
    "construir_grupos",
    "DetectorRecaptura",
    "agregar_scores",
]
