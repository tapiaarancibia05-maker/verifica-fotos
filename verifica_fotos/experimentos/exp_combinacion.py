#!/usr/bin/env python3
"""
Experimento 3 — Combinación: actual / rectificación / margen robusto / ambos.

Uso:
    python experimentos/exp_combinacion.py

Genera experimentos/resultados_combinacion.csv y tabla 4 configs en consola.

Acierto operacional: top1 = original de pares.csv O casi-duplicado suyo
(pHash ≤ 10 o coseno ≥ 0.97).
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from core.comparador import Comparador, es_match_positivo  # noqa: E402
from core.db import BaseDatos  # noqa: E402
from core.embedder import Embedder, resetear_embedder  # noqa: E402
from core.hasher import deserializar_embedding, distancia_hamming  # noqa: E402
from core.indexador import indexar_carpeta, listar_imagenes  # noqa: E402
from core.indice_vectorial import IndiceVectorial  # noqa: E402
from core.modelos import (  # noqa: E402
    CLAVE_TOP_K_CANDIDATOS,
    CLAVE_UMBRAL_COSENO,
    CLAVE_UMBRAL_PHASH,
    CLAVE_UMBRAL_PHASH_AMPLIO,
    CONFIG_DEFAULTS,
    MODO_HIBRIDO,
)
from experimentos._util import (  # noqa: E402
    BENCH,
    abrir_rgb,
    cargar_pares,
    es_acierto_hermano,
    pil_a_np,
)
from experimentos.exp_margen_robusto import _decidir  # noqa: E402
from experimentos.exp_rectificacion import (  # noqa: E402
    detectar_cuadrilatero,
    rectificar,
)

OUT_CSV = RAIZ / "experimentos" / "resultados_combinacion.csv"
DIR_RECT = BENCH / ".exp_rectificadas"


def metricas(filas: list[dict], key_pos: str) -> dict:
    recaps = [r for r in filas if r["categoria"] == "recaptura"]
    nuevas = [r for r in filas if r["categoria"] == "original_nueva"]
    tp = sum(1 for r in recaps if r[key_pos])
    fp = sum(1 for r in nuevas if r[key_pos])
    fn = len(recaps) - tp
    tn = len(nuevas) - fp
    recall = tp / len(recaps) if recaps else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    tasa_fp = fp / len(nuevas) if nuevas else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": recall,
        "precision": precision,
        "tasa_fp": tasa_fp,
        "n_recap": len(recaps),
        "n_nuevas": len(nuevas),
    }


def main() -> int:
    try:
        pares = cargar_pares()
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return 1

    mapa_par = {p["recaptura"]: p["original"] for p in pares}
    DIR_RECT.mkdir(parents=True, exist_ok=True)

    resetear_embedder()
    work = BENCH / ".bench_workdir"
    work.mkdir(exist_ok=True)
    ruta_db = work / "exp_combo.db"
    ruta_idx = work / "exp_combo.faiss"
    for p in (ruta_db, ruta_idx):
        if p.exists():
            p.unlink()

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
        etiqueta="exp_combo",
        ruta_indice=ruta_idx,
    )

    emb_por_id: dict[int, np.ndarray] = {}
    nombre_por_id: dict[int, str] = {}
    phash_por_nombre: dict[str, object] = {}
    emb_por_nombre: dict[str, np.ndarray] = {}
    for foto in bd.listar_fotos():
        if foto.id is None:
            continue
        vec = deserializar_embedding(foto.embedding_blob, 512)
        emb_por_id[foto.id] = vec
        nombre_por_id[foto.id] = foto.nombre_archivo
        emb_por_nombre[foto.nombre_archivo] = vec
        phash_por_nombre[foto.nombre_archivo] = foto.hash_perceptual

    umbral_phash = int(CONFIG_DEFAULTS[CLAVE_UMBRAL_PHASH])
    umbral_amplio = int(CONFIG_DEFAULTS[CLAVE_UMBRAL_PHASH_AMPLIO])
    umbral_coseno = float(CONFIG_DEFAULTS[CLAVE_UMBRAL_COSENO])
    top_k = max(int(CONFIG_DEFAULTS[CLAVE_TOP_K_CANDIDATOS]), 10)

    comp = Comparador(
        bd,
        idx,
        emb,
        umbral_phash=umbral_phash,
        umbral_phash_amplio=umbral_amplio,
        umbral_coseno=umbral_coseno,
        top_k=top_k,
        modo=MODO_HIBRIDO,
        guardar_en_bd=False,
    )

    print("Rectificando recapturas...")
    rect_paths: dict[str, Path] = {}
    n_ok = n_fb = 0
    for nom_rec, nom_orig in mapa_par.items():
        ruta_rec = BENCH / "recapturas" / nom_rec
        ruta_orig = BENCH / "archivo_base" / nom_orig
        if not ruta_rec.exists():
            continue
        img = abrir_rgb(ruta_rec)
        arr = pil_a_np(img)
        if ruta_orig.exists():
            w_o, h_o = abrir_rgb(ruta_orig).size
        else:
            w_o, h_o = img.size
        pts, motivo = detectar_cuadrilatero(arr)
        if pts is not None:
            arr_r = rectificar(arr, pts, w_o, h_o)
            n_ok += 1
            det = "ok"
        else:
            arr_r = arr
            n_fb += 1
            det = motivo
        out = DIR_RECT / f"{Path(nom_rec).stem}_rect.jpg"
        Image.fromarray(arr_r).save(out, quality=92)
        rect_paths[nom_rec] = out
        print(f"  {nom_rec}: {det}")

    def evaluar_ruta(
        ruta: Path, margen_robusto: bool
    ) -> tuple[str, bool, float | None, int | None, str | None]:
        res = comp.verificar(ruta)
        coincs = res.coincidencias or []
        dist = res.distancia_phash if res.distancia_phash is not None else 64
        sim = float(res.similitud_coseno or 0.0)
        top1 = nombre_por_id.get(coincs[0].foto_id) if coincs else None
        if margen_robusto:
            verd, _, _ = _decidir(
                dist,
                sim,
                coincs,
                umbral_phash=umbral_phash,
                umbral_coseno=umbral_coseno,
                margen_robusto=True,
                bd=bd,
                emb_por_id=emb_por_id,
            )
        else:
            verd = res.resultado
        return verd, es_match_positivo(verd), sim, dist, top1

    def hermana(top1: str | None, original: str) -> bool:
        return es_acierto_hermano(
            top1,
            original,
            phash_por_nombre=phash_por_nombre,
            emb_por_nombre=emb_por_nombre,
            distancia_hamming_fn=distancia_hamming,
        )

    filas: list[dict] = []

    for ruta in listar_imagenes(BENCH / "recapturas"):
        nom = ruta.name
        original = mapa_par.get(nom, "")
        ruta_rect = rect_paths.get(nom, ruta)

        v_a, p_a, cos_a, ph_a, t_a = evaluar_ruta(ruta, False)
        v_m, p_m, _, _, t_m = evaluar_ruta(ruta, True)
        v_r, p_r, cos_r, ph_r, t_r = evaluar_ruta(ruta_rect, False)
        v_b, p_b, _, _, t_b = evaluar_ruta(ruta_rect, True)

        h_a = hermana(t_a, original) if original else False
        h_m = hermana(t_m, original) if original else False
        h_r = hermana(t_r, original) if original else False
        h_b = hermana(t_b, original) if original else False

        filas.append(
            {
                "categoria": "recaptura",
                "archivo": nom,
                "esperado_match": True,
                "original_par": original,
                "top1_actual": t_a or "",
                "top1_rectif": t_r or "",
                "top1_margen": t_m or "",
                "top1_ambos": t_b or "",
                "acierto_exacto_actual": (t_a == original) if original else False,
                "acierto_hermano_actual": h_a,
                "acierto_exacto_rectif": (t_r == original) if original else False,
                "acierto_hermano_rectif": h_r,
                "acierto_exacto_margen": (t_m == original) if original else False,
                "acierto_hermano_margen": h_m,
                "acierto_exacto_ambos": (t_b == original) if original else False,
                "acierto_hermano_ambos": h_b,
                "veredicto_actual": v_a,
                "positivo_actual": p_a,
                "veredicto_rectif": v_r,
                "positivo_rectif": p_r,
                "veredicto_margen": v_m,
                "positivo_margen": p_m,
                "veredicto_ambos": v_b,
                "positivo_ambos": p_b,
                "tp_op_actual": bool(p_a and h_a),
                "tp_op_rectif": bool(p_r and h_r),
                "tp_op_margen": bool(p_m and h_m),
                "tp_op_ambos": bool(p_b and h_b),
                "phash_raw": ph_a,
                "cos_raw": None if cos_a is None else round(cos_a, 4),
                "phash_rect": ph_r,
                "cos_rect": None if cos_r is None else round(cos_r, 4),
            }
        )
        marca = (
            "EXACTO"
            if t_a == original
            else ("HERMANO" if h_a else "FALLA")
        )
        print(
            f"[recap] {nom}: act={v_a} top1={t_a} {marca} | "
            f"rect={v_r} margen={v_m} ambos={v_b}"
        )

    for ruta in listar_imagenes(BENCH / "originales_nuevas"):
        v_a, p_a, cos_a, ph_a, t_a = evaluar_ruta(ruta, False)
        v_m, p_m, _, _, t_m = evaluar_ruta(ruta, True)
        filas.append(
            {
                "categoria": "original_nueva",
                "archivo": ruta.name,
                "esperado_match": False,
                "original_par": "",
                "top1_actual": t_a or "",
                "top1_rectif": t_a or "",
                "top1_margen": t_m or "",
                "top1_ambos": t_m or "",
                "acierto_exacto_actual": False,
                "acierto_hermano_actual": False,
                "acierto_exacto_rectif": False,
                "acierto_hermano_rectif": False,
                "acierto_exacto_margen": False,
                "acierto_hermano_margen": False,
                "acierto_exacto_ambos": False,
                "acierto_hermano_ambos": False,
                "veredicto_actual": v_a,
                "positivo_actual": p_a,
                "veredicto_rectif": v_a,
                "positivo_rectif": p_a,
                "veredicto_margen": v_m,
                "positivo_margen": p_m,
                "veredicto_ambos": v_m,
                "positivo_ambos": p_m,
                "tp_op_actual": False,
                "tp_op_rectif": False,
                "tp_op_margen": False,
                "tp_op_ambos": False,
                "phash_raw": ph_a,
                "cos_raw": None if cos_a is None else round(cos_a, 4),
                "phash_rect": ph_a,
                "cos_rect": None if cos_a is None else round(cos_a, 4),
            }
        )
        print(f"[nueva] {ruta.name}: act={v_a} margen={v_m}")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)

    configs = [
        ("(a) actual", "positivo_actual", "tp_op_actual", "acierto_hermano_actual"),
        ("(b) solo rectificacion", "positivo_rectif", "tp_op_rectif", "acierto_hermano_rectif"),
        ("(c) solo margen robusto", "positivo_margen", "tp_op_margen", "acierto_hermano_margen"),
        ("(d) ambos", "positivo_ambos", "tp_op_ambos", "acierto_hermano_ambos"),
    ]
    print("\n" + "=" * 70)
    print("TABLA 4 CONFIGURACIONES — detección (veredicto positivo)")
    print("=" * 70)
    print(f"{'config':28} {'recall':>8} {'prec':>8} {'FP':>8}  detalle")
    for label, key, _, _ in configs:
        m = metricas(filas, key)
        print(
            f"{label:28} {m['recall']*100:7.1f}% {m['precision']*100:7.1f}% "
            f"{m['tasa_fp']*100:7.1f}%  "
            f"TP={m['tp']}/{m['n_recap']} FP={m['fp']}/{m['n_nuevas']}"
        )

    print("\n" + "=" * 70)
    print("TABLA 4 — acierto operacional (positivo Y top1=exacto|hermano)")
    print("Hermano = pHash≤10 o cos≥0.97 con el original de pares.csv")
    print("=" * 70)
    print(f"{'config':28} {'rec_op':>8} {'top1_h':>8} {'prec_op':>8}  detalle")
    for label, key_pos, key_tp, key_h in configs:
        recaps = [r for r in filas if r["categoria"] == "recaptura"]
        nuevas = [r for r in filas if r["categoria"] == "original_nueva"]
        tp_op = sum(1 for r in recaps if r[key_tp])
        top1_h = sum(1 for r in recaps if r[key_h])
        fp = sum(1 for r in nuevas if r[key_pos])
        prec_op = tp_op / (tp_op + fp) if (tp_op + fp) else 0.0
        print(
            f"{label:28} {tp_op / len(recaps) * 100:7.1f}% "
            f"{top1_h / len(recaps) * 100:7.1f}% {prec_op * 100:7.1f}%  "
            f"TP_op={tp_op}/{len(recaps)} top1_hermano={top1_h}/{len(recaps)} "
            f"FP={fp}/{len(nuevas)}"
        )

    print(f"\nRectificaciones OK: {n_ok}  fallback: {n_fb}")
    print(f"CSV: {OUT_CSV}")

    bd.cerrar()
    resetear_embedder()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
