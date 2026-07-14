"""Dataclasses del dominio: fotos, coincidencias y resultados de verificación."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Foto:
    """Registro de una foto en la base de referencia."""

    ruta_original: str
    nombre_archivo: str
    hash_perceptual: str
    hash_sha256: str
    embedding_blob: bytes
    embedding_modelo: str
    fecha_agregado: str
    id: Optional[int] = None
    tamano_bytes: Optional[int] = None
    ancho: Optional[int] = None
    alto: Optional[int] = None
    fecha_captura: Optional[str] = None
    gps_lat: Optional[float] = None
    gps_lon: Optional[float] = None
    camara: Optional[str] = None
    thumbnail_blob: Optional[bytes] = None
    etiqueta: Optional[str] = None

    @property
    def tiene_embedding(self) -> bool:
        """True si el embedding está almacenado y no vacío."""
        return bool(self.embedding_blob)


@dataclass
class Coincidencia:
    """Match candidato contra una foto de la base."""

    foto_id: int
    distancia_phash: Optional[int]
    similitud_coseno: Optional[float]
    nombre_archivo: Optional[str] = None
    ruta_original: Optional[str] = None
    fecha_agregado: Optional[str] = None
    thumbnail_blob: Optional[bytes] = None


@dataclass
class ResultadoVerificacion:
    """Veredicto de una foto sospechosa tras el pipeline híbrido."""

    ruta_verificada: str
    hash_perceptual: str
    resultado: str
    razon: str
    umbral_phash: int
    umbral_coseno: float
    fecha: str
    id: Optional[int] = None
    foto_match_id: Optional[int] = None
    distancia_phash: Optional[int] = None
    similitud_coseno: Optional[float] = None
    coincidencia: Optional[Coincidencia] = None
    coincidencias: list[Coincidencia] = field(default_factory=list)


# Valores posibles de resultado (para consistencia BD / UI)
RESULTADO_IDENTICA = "idéntica"
RESULTADO_SOSPECHOSA = "sospechosa"
RESULTADO_SOSPECHOSA_CNN = "sospechosa_cnn"
RESULTADO_FALSO_POSITIVO = "falso_positivo"
RESULTADO_ORIGINAL = "original"
RESULTADO_SOLO_PHASH = "sólo_phash"
RESULTADO_SOLO_CNN = "sólo_cnn"

MODO_SOLO_PHASH = "solo_phash"
MODO_HIBRIDO = "hibrido"

# Claves de configuración persistida
CLAVE_UMBRAL_PHASH = "umbral_phash"
CLAVE_UMBRAL_COSENO = "umbral_coseno"
CLAVE_UMBRAL_PHASH_AMPLIO = "umbral_phash_amplio"
CLAVE_MODO_VERIFICACION = "modo_verificacion"
CLAVE_RUTA_MODELO_CLIP = "ruta_modelo_clip"
CLAVE_TOP_K_CANDIDATOS = "top_k_candidatos"
CLAVE_DISPOSITIVO = "dispositivo"
CLAVE_BATCH_SIZE = "batch_size"
CLAVE_TEMA = "tema"

CONFIG_DEFAULTS: dict[str, str] = {
    CLAVE_UMBRAL_PHASH: "12",
    CLAVE_UMBRAL_COSENO: "0.85",
    CLAVE_UMBRAL_PHASH_AMPLIO: "18",
    CLAVE_MODO_VERIFICACION: MODO_HIBRIDO,
    CLAVE_RUTA_MODELO_CLIP: "",
    CLAVE_TOP_K_CANDIDATOS: "5",
    CLAVE_DISPOSITIVO: "auto",
    CLAVE_BATCH_SIZE: "16",
    CLAVE_TEMA: "dark",
}
