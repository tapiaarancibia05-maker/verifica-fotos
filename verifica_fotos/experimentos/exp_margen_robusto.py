#!/usr/bin/env python3
"""
Experimento 2 — Margen robusto a casi-duplicados (sin tocar core por defecto).

Uso:
    python experimentos/exp_margen_robusto.py
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path
from typing import Optional

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import numpy as np  # noqa: E402

from core.comparador import Comparador, es_match_positivo  # noqa: E402
from core.db import BaseDatos  # noqa: E402
from core.embedder import Embedder, resetear_embedder  # noqa: E402
from core.hasher import distancia_hamming  # noqa: E402
from core.indexador import indexar_carpeta, listar_imagenes  # noqa: E402
from core.indice_vectorial import IndiceVectorial  # noqa: E402
from core.modelos import (  # noqa: E402
    CONFIG_DEFAULTS,
    CLAVE_TOP_K_CANDIDATOS,
    CLAVE_UMBRAL_COSENO,
    CLAVE_UMBRAL_PHASH,
    CLAVE_UMBRAL_PHASH_AMPLIO,
    RESULTADO_FALSO_POSITIVO,
    RESULTADO_IDENTICA,
    RESULTADO_ORIGINAL,
    RESULTADO_SOLO_CNN,
    RESULTADO_SOSPECHOSA,
    RESULTADO_SOSPECHOSA_CNN,
    Coincidencia,
    MODO_HIBRIDO,
)
from experimentos._util import BENCH  # noqa: E402

OUT_CSV = RAIZ / "experimentos" / "resultados_margen.csv"


def _decidir(
    dist: int,
    sim: float,
    coincidencias: list[Coincidencia],
    *,
    umbral_phash: int,
    umbral_coseno: float,
    margen_robusto: bool,
    bd: BaseDatos,
    emb_por_id: dict[int, np.ndarray],
) -> tuple[str, Optional[float], Optional[float]]:
    """
    Replica reglas de Comparador._combinar_scores.
    Si margen_robusto: el 2º candidato excluye casi-duplicados del top-1.
    Retorna (veredicto, margen_usado, margen_clasico).
    """
    if not coincidencias:
        return RESULTADO_ORIGINAL, None, None

    mejor = coincidencias[0]
    sim = float(mejor.similitud_coseno or 0.0)
    dist = int(mejor.distancia_phash if mejor.distancia_phash is not None else dist)

    # Margen clásico (top1 vs top2 inmediato)
    segundo_clasico = (
        float(coincidencias[1].similitud_coseno or 0.0)
        if len(coincidencias) > 1
        else 0.0
    )
    margen_clasico = sim - segundo_clasico

    # Margen robusto: excluir casi-duplicados del top-1
    segundo_rob = 0.0
    if margen_robusto and len(coincidencias) > 1:
        top1 = coincidencias[0]
        foto1 = bd.obtener_foto(top1.foto_id)
        emb1 = emb_por_id.get(top1.foto_id)
        for cand in coincidencias[1:]:
            foto2 = bd.obtener_foto(cand.foto_id)
            if foto1 and foto2:
                d_ph = distancia_hamming(foto1.hash_perceptual, foto2.hash_perceptual)
                if d_ph <= 10:
                    continue
            emb2 = emb_por_id.get(cand.foto_id)
            if emb1 is not None and emb2 is not None:
                c12 = float(np.dot(emb1, emb2))
                if c12 >= 0.97:
                    continue
            segundo_rob = float(cand.similitud_coseno or 0.0)
            break
        margen = sim - segundo_rob
    else:
        margen = margen_clasico

    umbral_identica = max(umbral_coseno, 0.95)
    umbral_sospechosa = umbral_coseno
    umbral_cnn = max(umbral_coseno, 0.90)
    umbral_fp = min(0.75, umbral_coseno - 0.10)
    umbral_solo_cnn = max(umbral_coseno - 0.02, 0.83)

    if dist <= 5 and sim >= umbral_identica:
        verd = RESULTADO_IDENTICA
    elif dist <= umbral_phash and sim >= umbral_sospechosa:
        if margen < 0.03 and dist >= 8 and sim < 0.95:
            verd = RESULTADO_FALSO_POSITIVO
        else:
            verd = RESULTADO_SOSPECHOSA
    elif dist > umbral_phash and sim >= umbral_cnn:
        if margen < 0.04 and sim < 0.96:
            verd = RESULTADO_ORIGINAL
        else:
            verd = RESULTADO_SOSPECHOSA_CNN
    elif dist <= umbral_phash and sim < umbral_fp:
        verd = RESULTADO_FALSO_POSITIVO
    elif dist <= umbral_phash and sim < umbral_sospechosa:
        verd = RESULTADO_FALSO_POSITIVO
    elif dist > umbral_phash and sim >= umbral_solo_cnn:
        if margen >= 0.03 or sim >= 0.92:
            verd = RESULTADO_SOLO_CNN
        else:
            verd = RESULTADO_ORIGINAL
    else:
        verd = RESULTADO_ORIGINAL

    return verd, margen, margen_clasico


def main() -> int:
    resetear_embedder()
    work = BENCH / ".bench_workdir"
    work.mkdir(exist_ok=True)
    ruta_db = work / "exp_margen.db"
    ruta_idx = work / "exp_margen.faiss"
    if ruta_db.exists():
        ruta_db.unlink()
    if ruta_idx.exists():
        ruta_idx.unlink()

    bd = BaseDatos(ruta_db)
    idx = IndiceVectorial(512)
    emb = Embedder(dispositivo="cpu")
    print("Indexando archivo_base...")
    indexar_carpeta(
        BENCH / "archivo_base",
        bd,
        idx,
        emb,
        batch_size=8,
        etiqueta="exp_margen",
        ruta_indice=ruta_idx,
    )

    # embeddings por id para filtro de casi-duplicados
    emb_por_id: dict[int, np.ndarray] = {}
    for foto in bd.listar_fotos():
        if foto.id is None:
            continue
        from core.hasher import deserializar_embedding

        emb_por_id[foto.id] = deserializar_embedding(foto.embedding_blob, 512)

    umbral_phash = int(CONFIG_DEFAULTS[CLAVE_UMBRAL_PHASH])
    umbral_amplio = int(CONFIG_DEFAULTS[CLAVE_UMBRAL_PHASH_AMPLIO])
    umbral_coseno = float(CONFIG_DEFAULTS[CLAVE_UMBRAL_COSENO])
    top_k = int(CONFIG_DEFAULTS[CLAVE_TOP_K_CANDIDATOS])

    # Pedimos más candidatos para poder saltar duplicados
    comp = Comparador(
        bd,
        idx,
        emb,
        umbral_phash=umbral_phash,
        umbral_phash_amplio=umbral_amplio,
        umbral_coseno=umbral_coseno,
        top_k=max(top_k, 10),
        modo=MODO_HIBRIDO,
        guardar_en_bd=False,
    )

    filas: list[dict] = []
    for cat, carpeta, esperado in [
        ("recaptura", BENCH / "recapturas", True),
        ("original_nueva", BENCH / "originales_nuevas", False),
    ]:
        for ruta in listar_imagenes(carpeta):
            res = comp.verificar(ruta)
            coincs = res.coincidencias or []
            dist = res.distancia_phash if res.distancia_phash is not None else 64
            sim = float(res.similitud_coseno or 0.0)

            verd_actual, margen_act, margen_clas = _decidir(
                dist,
                sim,
                coincs,
                umbral_phash=umbral_phash,
                umbral_coseno=umbral_coseno,
                margen_robusto=False,
                bd=bd,
                emb_por_id=emb_por_id,
            )
            # Usar el veredicto real del comparador como "actual"
            verd_actual = res.resultado

            verd_rob, margen_rob, _ = _decidir(
                dist,
                sim,
                coincs,
                umbral_phash=umbral_phash,
                umbral_coseno=umbral_coseno,
                margen_robusto=True,
                bd=bd,
                emb_por_id=emb_por_id,
            )

            filas.append(
                {
                    "categoria": cat,
                    "archivo": ruta.name,
                    "esperado_match": esperado,
                    "veredicto_actual": verd_actual,
                    "veredicto_margen_robusto": verd_rob,
                    "positivo_actual": es_match_positivo(verd_actual),
                    "positivo_robusto": es_match_positivo(verd_rob),
                    "phash": dist,
                    "cos": round(sim, 4),
                    "margen_clasico": None if margen_clas is None else round(margen_clas, 4),
                    "margen_robusto": None if margen_rob is None else round(margen_rob, 4),
                    "cambio": verd_actual != verd_rob,
                }
            )
            marca = "CAMBIO" if verd_actual != verd_rob else "igual"
            print(
                f"[{cat}] {ruta.name}: {verd_actual} -> {verd_rob} "
                f"(margen {margen_clas}->{margen_rob}) {marca}"
            )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)

    recaps = [r for r in filas if r["categoria"] == "recaptura"]
    nuevas = [r for r in filas if r["categoria"] == "original_nueva"]
    recup = sum(
        1
        for r in recaps
        if (not r["positivo_actual"]) and r["positivo_robusto"]
    )
    fp_nuevos = sum(
        1
        for r in nuevas
        if (not r["positivo_actual"]) and r["positivo_robusto"]
    )
    perdidos = sum(
        1
        for r in nuevas
        if r["positivo_actual"] and (not r["positivo_robusto"])
    )

    print("\n" + "=" * 60)
    print("RESUMEN MARGEN ROBUSTO")
    print("=" * 60)
    print(f"Recapturas que pasan a positivo: {recup}/{len(recaps)}")
    print(f"Nuevas que pasan a FP:           {fp_nuevos}/{len(nuevas)}")
    print(f"FP actuales que se corrigen:     {perdidos}/{len(nuevas)}")
    print(f"CSV: {OUT_CSV}")

    bd.cerrar()
    resetear_embedder()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
