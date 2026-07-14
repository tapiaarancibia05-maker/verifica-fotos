"""Pipeline híbrido de verificación: pHash → CLIP/FAISS → veredicto."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from core.db import BaseDatos, fecha_iso_ahora
from core.embedder import Embedder
from core.hasher import distancia_hamming, hash_perceptual
from core.indice_vectorial import IndiceVectorial
from core.modelos import (
    RESULTADO_FALSO_POSITIVO,
    RESULTADO_IDENTICA,
    RESULTADO_ORIGINAL,
    RESULTADO_SOLO_CNN,
    RESULTADO_SOLO_PHASH,
    RESULTADO_SOSPECHOSA,
    RESULTADO_SOSPECHOSA_CNN,
    Coincidencia,
    Foto,
    ResultadoVerificacion,
    MODO_HIBRIDO,
    MODO_SOLO_PHASH,
)

Ruta = Union[str, Path]


class Comparador:
    """
    Etapa 1: candidatos pHash (umbral amplio).
    Etapa 2: refine con CLIP + FAISS.
    Combina scores según reglas configurables.
    """

    def __init__(
        self,
        bd: BaseDatos,
        indice: IndiceVectorial,
        embedder: Optional[Embedder] = None,
        *,
        umbral_phash: int = 12,
        umbral_phash_amplio: int = 18,
        umbral_coseno: float = 0.85,
        top_k: int = 5,
        modo: str = MODO_HIBRIDO,
        guardar_en_bd: bool = True,
    ) -> None:
        self.bd = bd
        self.indice = indice
        self.embedder = embedder
        self.umbral_phash = umbral_phash
        self.umbral_phash_amplio = umbral_phash_amplio
        self.umbral_coseno = umbral_coseno
        self.top_k = top_k
        self.modo = modo
        self.guardar_en_bd = guardar_en_bd

    def verificar(self, ruta: Ruta) -> ResultadoVerificacion:
        ruta_p = Path(ruta)
        phash = hash_perceptual(ruta_p)

        # Duplicado exacto por SHA (opcional vía candidatos pHash dist 0 + coseno)
        candidatos_phash = self.bd.candidatos_por_phash(
            phash, umbral_hamming=self.umbral_phash_amplio, top_k=None
        )
        mapa_dist: dict[int, int] = {}
        for foto, dist in candidatos_phash:
            if foto.id is not None:
                mapa_dist[foto.id] = dist

        usar_cnn = self.modo == MODO_HIBRIDO and self.embedder is not None
        if self.modo == MODO_SOLO_PHASH or not usar_cnn:
            return self._decidir_solo_phash(ruta_p, phash, candidatos_phash)

        embedding = self.embedder.encode_desde_ruta(ruta_p)

        if candidatos_phash:
            ids = [f.id for f, _ in candidatos_phash if f.id is not None]
            hits = self.indice.buscar_entre(embedding, ids, top_k=self.top_k)
        else:
            # Sin candidatos pHash: búsqueda global (recapturas muy transformadas)
            hits = self.indice.buscar(embedding, top_k=self.top_k)

        coincidencias = self._hits_a_coincidencias(hits, mapa_dist)
        mejor = coincidencias[0] if coincidencias else None
        resultado = self._combinar_scores(ruta_p, phash, mejor, coincidencias)

        if self.guardar_en_bd:
            resultado.id = self.bd.insertar_verificacion(resultado)
        return resultado

    def verificar_lote(self, rutas: list[Ruta]) -> list[ResultadoVerificacion]:
        return [self.verificar(r) for r in rutas]

    def _decidir_solo_phash(
        self,
        ruta: Path,
        phash: str,
        candidatos: list[tuple[Foto, int]],
    ) -> ResultadoVerificacion:
        if not candidatos:
            res = ResultadoVerificacion(
                ruta_verificada=str(ruta),
                hash_perceptual=phash,
                resultado=RESULTADO_ORIGINAL,
                razon="Sin candidatos pHash; modo solo_phash.",
                umbral_phash=self.umbral_phash,
                umbral_coseno=self.umbral_coseno,
                fecha=fecha_iso_ahora(),
            )
        else:
            foto, dist = candidatos[0]
            if dist <= 5:
                veredicto = RESULTADO_IDENTICA
                razon = (
                    f"pHash distancia {dist} (casi idéntica). "
                    f"Match: {foto.nombre_archivo}"
                )
            elif dist <= self.umbral_phash:
                veredicto = RESULTADO_SOLO_PHASH
                razon = (
                    f"pHash distancia {dist} ≤ {self.umbral_phash}. "
                    f"Match: {foto.nombre_archivo} (sin CLIP)."
                )
            else:
                veredicto = RESULTADO_ORIGINAL
                razon = (
                    f"Candidatos pHash lejanos (mejor dist={dist}). "
                    "Sin CLIP para confirmar."
                )
            coincidencia = Coincidencia(
                foto_id=foto.id or 0,
                distancia_phash=dist,
                similitud_coseno=None,
                nombre_archivo=foto.nombre_archivo,
                ruta_original=foto.ruta_original,
                fecha_agregado=foto.fecha_agregado,
                thumbnail_blob=foto.thumbnail_blob,
            )
            res = ResultadoVerificacion(
                ruta_verificada=str(ruta),
                hash_perceptual=phash,
                resultado=veredicto,
                razon=razon,
                umbral_phash=self.umbral_phash,
                umbral_coseno=self.umbral_coseno,
                fecha=fecha_iso_ahora(),
                foto_match_id=foto.id if veredicto != RESULTADO_ORIGINAL else None,
                distancia_phash=dist,
                coincidencia=coincidencia if veredicto != RESULTADO_ORIGINAL else None,
                coincidencias=[coincidencia],
            )
        if self.guardar_en_bd:
            res.id = self.bd.insertar_verificacion(res)
        return res

    def _hits_a_coincidencias(
        self,
        hits: list[tuple[int, float]],
        mapa_dist: dict[int, int],
    ) -> list[Coincidencia]:
        coincidencias: list[Coincidencia] = []
        for foto_id, sim in hits:
            foto = self.bd.obtener_foto(foto_id)
            if foto is None:
                continue
            dist = mapa_dist.get(foto_id)
            if dist is None and foto.hash_perceptual:
                # Calcular si vino de búsqueda global
                dist = None  # se completa abajo si hace falta
            coincidencias.append(
                Coincidencia(
                    foto_id=foto_id,
                    distancia_phash=dist,
                    similitud_coseno=sim,
                    nombre_archivo=foto.nombre_archivo,
                    ruta_original=foto.ruta_original,
                    fecha_agregado=foto.fecha_agregado,
                    thumbnail_blob=foto.thumbnail_blob,
                )
            )
        return coincidencias

    def _combinar_scores(
        self,
        ruta: Path,
        phash: str,
        mejor: Optional[Coincidencia],
        coincidencias: list[Coincidencia],
    ) -> ResultadoVerificacion:
        if mejor is None:
            return ResultadoVerificacion(
                ruta_verificada=str(ruta),
                hash_perceptual=phash,
                resultado=RESULTADO_ORIGINAL,
                razon="Sin match confiable en pHash ni CLIP.",
                umbral_phash=self.umbral_phash,
                umbral_coseno=self.umbral_coseno,
                fecha=fecha_iso_ahora(),
                coincidencias=coincidencias,
            )

        # Completar distancia pHash si falta
        dist = mejor.distancia_phash
        if dist is None:
            foto = self.bd.obtener_foto(mejor.foto_id)
            dist = (
                distancia_hamming(phash, foto.hash_perceptual)
                if foto
                else 64
            )
            mejor.distancia_phash = dist

        sim = mejor.similitud_coseno if mejor.similitud_coseno is not None else 0.0
        nombre = mejor.nombre_archivo or f"id={mejor.foto_id}"
        fecha = mejor.fecha_agregado or ""

        # Reglas del prompt (umbrales finos vs umbral_coseno de usuario)
        # Usamos umbral_coseno como umbral "sospechosa" configurable;
        # idéntica / CNN / FP usan offsets relativos documentados.
        umbral_identica = max(self.umbral_coseno, 0.95)
        umbral_sospechosa = self.umbral_coseno
        umbral_cnn = max(self.umbral_coseno, 0.90)
        umbral_fp = min(0.75, self.umbral_coseno - 0.10)
        umbral_solo_cnn = max(self.umbral_coseno - 0.02, 0.83)

        if dist <= 5 and sim >= umbral_identica:
            veredicto = RESULTADO_IDENTICA
            razon = (
                f"pHash y CLIP casi idénticos (dist={dist}, cos={sim:.3f}). "
                f"Match: {nombre} ({fecha})"
            )
        elif dist <= self.umbral_phash and sim >= umbral_sospechosa:
            segundo = (
                coincidencias[1].similitud_coseno
                if len(coincidencias) > 1 and coincidencias[1].similitud_coseno is not None
                else 0.0
            )
            margen = sim - float(segundo)
            # Recapturas reales suelen tener margen claro; matches tematicos, no
            if margen < 0.03 and dist >= 8 and sim < 0.95:
                veredicto = RESULTADO_FALSO_POSITIVO
                razon = (
                    f"pHash/CLIP ambiguos (dist={dist}, cos={sim:.3f}, margen={margen:.3f}). "
                    f"Probable falso positivo tematico vs {nombre}"
                )
            else:
                veredicto = RESULTADO_SOSPECHOSA
                razon = (
                    f"pHash y CNN coinciden (dist={dist}, cos={sim:.3f}). "
                    f"Recaptura probable. Match: {nombre} ({fecha})"
                )
        elif dist > self.umbral_phash and sim >= umbral_cnn:
            # Exige margen respecto al 2º para evitar matches temáticos genéricos
            segundo = (
                coincidencias[1].similitud_coseno
                if len(coincidencias) > 1 and coincidencias[1].similitud_coseno is not None
                else 0.0
            )
            margen = sim - float(segundo)
            if margen < 0.04 and sim < 0.96:
                veredicto = RESULTADO_ORIGINAL
                razon = (
                    f"CLIP similar a varias fotos (cos={sim:.3f}, margen={margen:.3f}); "
                    "sin evidencia de recaptura concreta."
                )
            else:
                veredicto = RESULTADO_SOSPECHOSA_CNN
                razon = (
                    f"pHash lejano (dist={dist}) pero CLIP muy similar (cos={sim:.3f}). "
                    f"Recaptura con transformación fuerte. Match: {nombre} ({fecha})"
                )
        elif dist <= self.umbral_phash and sim < umbral_fp:
            veredicto = RESULTADO_FALSO_POSITIVO
            razon = (
                f"pHash confundido (dist={dist}) pero CLIP descarta (cos={sim:.3f}). "
                f"Candidato falso: {nombre}"
            )
        elif dist <= self.umbral_phash and sim < umbral_sospechosa:
            # Zona gris: con CLIP disponible, pHash solo no basta → falso positivo / original
            if sim >= umbral_fp:
                veredicto = RESULTADO_FALSO_POSITIVO
                razon = (
                    f"pHash sugiere parecido (dist={dist}) pero CLIP no confirma (cos={sim:.3f}). "
                    f"Descartado vs {nombre}"
                )
            else:
                veredicto = RESULTADO_FALSO_POSITIVO
                razon = (
                    f"pHash débil/CLIP bajo (dist={dist}, cos={sim:.3f}). "
                    f"Descartado: {nombre}"
                )
        elif dist > self.umbral_phash and sim >= umbral_solo_cnn:
            segundo = (
                coincidencias[1].similitud_coseno
                if len(coincidencias) > 1 and coincidencias[1].similitud_coseno is not None
                else 0.0
            )
            margen = sim - float(segundo)
            if margen >= 0.03 or sim >= 0.92:
                veredicto = RESULTADO_SOLO_CNN
                razon = (
                    f"Solo CLIP sugiere parecido (dist={dist}, cos={sim:.3f}, margen={margen:.3f}). "
                    f"Match: {nombre} ({fecha})"
                )
            else:
                veredicto = RESULTADO_ORIGINAL
                razon = (
                    f"CLIP ambiguo entre varias fotos (cos={sim:.3f}, margen={margen:.3f})."
                )
        else:
            veredicto = RESULTADO_ORIGINAL
            razon = (
                f"Sin match confiable (mejor dist={dist}, cos={sim:.3f} vs {nombre})."
            )

        es_match = veredicto not in (
            RESULTADO_ORIGINAL,
            RESULTADO_FALSO_POSITIVO,
        )
        return ResultadoVerificacion(
            ruta_verificada=str(ruta),
            hash_perceptual=phash,
            resultado=veredicto,
            razon=razon,
            umbral_phash=self.umbral_phash,
            umbral_coseno=self.umbral_coseno,
            fecha=fecha_iso_ahora(),
            foto_match_id=mejor.foto_id if es_match else None,
            distancia_phash=dist,
            similitud_coseno=sim,
            coincidencia=mejor if es_match or veredicto == RESULTADO_FALSO_POSITIVO else None,
            coincidencias=coincidencias,
        )


def es_match_positivo(resultado: str, *, modo_estricto: bool = False) -> bool:
    """True si el veredicto cuenta como detección de recaptura/duplicado."""
    if modo_estricto:
        return resultado in {
            RESULTADO_IDENTICA,
            RESULTADO_SOSPECHOSA,
            RESULTADO_SOSPECHOSA_CNN,
        }
    return resultado in {
        RESULTADO_IDENTICA,
        RESULTADO_SOSPECHOSA,
        RESULTADO_SOSPECHOSA_CNN,
        RESULTADO_SOLO_PHASH,
        RESULTADO_SOLO_CNN,
    }
