#!/usr/bin/env python3
"""
Experimento 1 — Rectificación de recapturas (detección de pantalla + warp).

Uso (desde la raíz del proyecto, venv activo):
    python experimentos/exp_rectificacion.py

Requiere: bench_real/pares.csv
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import cv2  # noqa: E402
import imagehash  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from core.embedder import Embedder, resetear_embedder  # noqa: E402
from core.hasher import distancia_hamming, hash_perceptual_desde_imagen  # noqa: E402
from core.indexador import listar_imagenes  # noqa: E402
from experimentos._util import (  # noqa: E402
    BENCH,
    PARES_CSV,
    abrir_rgb,
    cargar_pares,
    coseno,
    np_a_pil,
    pil_a_np,
)

DIR_RECT = BENCH / ".exp_rectificadas"
OUT_CSV = RAIZ / "experimentos" / "resultados_rectificacion.csv"


def canny_auto(gris: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    v = float(np.median(gris))
    lower = int(max(0, (1.0 - sigma) * v))
    upper = int(min(255, (1.0 + sigma) * v))
    return cv2.Canny(gris, lower, upper)


def detectar_cuadrilatero(img_rgb: np.ndarray) -> tuple[np.ndarray | None, str]:
    """Retorna (pts 4x2 float32 o None, motivo)."""
    gris = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gris, (5, 5), 0)
    edges = canny_auto(blur)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    contornos, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gris.shape
    area_min = 0.20 * h * w
    mejor = None
    mejor_area = 0.0
    for c in contornos:
        area = cv2.contourArea(c)
        if area < area_min:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            if area > mejor_area:
                mejor_area = area
                mejor = approx.reshape(4, 2).astype(np.float32)
    if mejor is None:
        return None, "sin_deteccion"
    return mejor, "ok"


def ordenar_esquinas(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def rectificar(
    img_rgb: np.ndarray, pts: np.ndarray, ancho_dst: int, alto_dst: int
) -> np.ndarray:
    src = ordenar_esquinas(pts)
    dst = np.array(
        [[0, 0], [ancho_dst - 1, 0], [ancho_dst - 1, alto_dst - 1], [0, alto_dst - 1]],
        dtype=np.float32,
    )
    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img_rgb, m, (ancho_dst, alto_dst))


def crop_resistant_match(img_a: Image.Image, img_b: Image.Image) -> tuple[int, int, bool]:
    """Retorna (segmentos_match, suma_hamming, match_bool heurístico)."""
    ha = imagehash.crop_resistant_hash(img_a)
    hb = imagehash.crop_resistant_hash(img_b)
    matches, dist_sum = ha.hash_diff(hb)
    # Heurística: al menos 2 segmentos match y distancia media razonable
    ok = matches >= 2 and (dist_sum / max(matches, 1)) <= 10
    return int(matches), int(dist_sum), bool(ok)


def main() -> int:
    try:
        pares = cargar_pares()
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return 1

    DIR_RECT.mkdir(parents=True, exist_ok=True)
    resetear_embedder()
    emb = Embedder(dispositivo="cpu")

    # Precomputar embeddings de toda la base (para mejor no-original)
    base_files = listar_imagenes(BENCH / "archivo_base")
    print(f"Indexando embeddings de {len(base_files)} fotos de archivo_base...")
    emb_base: dict[str, np.ndarray] = {}
    for ruta in base_files:
        emb_base[ruta.name] = emb.encode_imagen(abrir_rgb(ruta))

    filas: list[dict] = []
    n_ok = 0
    n_fallback = 0

    for par in pares:
        nom_rec = par["recaptura"]
        nom_orig = par["original"]
        ruta_rec = BENCH / "recapturas" / nom_rec
        ruta_orig = BENCH / "archivo_base" / nom_orig
        if not ruta_rec.exists() or not ruta_orig.exists():
            print(f"SKIP faltan archivos: {nom_rec} / {nom_orig}")
            continue

        img_rec = abrir_rgb(ruta_rec)
        img_orig = abrir_rgb(ruta_orig)
        arr_rec = pil_a_np(img_rec)
        w_o, h_o = img_orig.size

        # --- sin rectificar ---
        ph_antes = distancia_hamming(
            hash_perceptual_desde_imagen(img_rec),
            hash_perceptual_desde_imagen(img_orig),
        )
        cr_m, cr_d, cr_ok = crop_resistant_match(img_rec, img_orig)
        vec_rec = emb.encode_imagen(img_rec)
        vec_orig = emb_base[nom_orig]
        cos_antes = coseno(vec_rec, vec_orig)
        otros = [
            (n, coseno(vec_rec, v))
            for n, v in emb_base.items()
            if n != nom_orig
        ]
        otros.sort(key=lambda x: x[1], reverse=True)
        cos_no_antes = otros[0][1] if otros else 0.0
        mejor_no_antes = otros[0][0] if otros else ""

        # --- rectificar ---
        pts, motivo = detectar_cuadrilatero(arr_rec)
        if pts is not None:
            arr_rect = rectificar(arr_rec, pts, w_o, h_o)
            deteccion = "ok"
            n_ok += 1
        else:
            arr_rect = arr_rec
            deteccion = motivo
            n_fallback += 1

        img_rect = np_a_pil(arr_rect)
        out_path = DIR_RECT / f"{Path(nom_rec).stem}_rect.jpg"
        img_rect.save(out_path, quality=92)

        ph_despues = distancia_hamming(
            hash_perceptual_desde_imagen(img_rect),
            hash_perceptual_desde_imagen(img_orig),
        )
        vec_rect = emb.encode_imagen(img_rect)
        cos_despues = coseno(vec_rect, vec_orig)
        otros_r = [
            (n, coseno(vec_rect, v))
            for n, v in emb_base.items()
            if n != nom_orig
        ]
        otros_r.sort(key=lambda x: x[1], reverse=True)
        cos_no_despues = otros_r[0][1] if otros_r else 0.0
        mejor_no_despues = otros_r[0][0] if otros_r else ""

        sep_antes = cos_antes - cos_no_antes
        sep_despues = cos_despues - cos_no_despues

        # ¿Detectable con umbrales actuales? (pHash<=12 & cos>=0.85) o (cos>=0.90 CNN)
        def detectable(ph: int, cos: float) -> bool:
            if ph <= 12 and cos >= 0.85:
                return True
            if ph > 12 and cos >= 0.90:
                return True
            if ph > 12 and cos >= 0.83:
                return True  # sólo_cnn sin margen (optimistic)
            return False

        fila = {
            "recaptura": nom_rec,
            "original": nom_orig,
            "confianza_par": par.get("confianza", ""),
            "deteccion": deteccion,
            "phash_antes": ph_antes,
            "phash_despues": ph_despues,
            "crop_res_matches": cr_m,
            "crop_res_dist_sum": cr_d,
            "crop_res_ok": cr_ok,
            "cos_orig_antes": round(cos_antes, 4),
            "cos_orig_despues": round(cos_despues, 4),
            "cos_mejor_no_antes": round(cos_no_antes, 4),
            "cos_mejor_no_despues": round(cos_no_despues, 4),
            "sep_antes": round(sep_antes, 4),
            "sep_despues": round(sep_despues, 4),
            "mejor_no_antes": mejor_no_antes,
            "mejor_no_despues": mejor_no_despues,
            "detectable_antes": detectable(ph_antes, cos_antes),
            "detectable_despues": detectable(ph_despues, cos_despues),
            "imagen_rectificada": str(out_path.relative_to(BENCH)),
        }
        filas.append(fila)
        print(
            f"{nom_rec}: det={deteccion} pHash {ph_antes}->{ph_despues} "
            f"cos {cos_antes:.3f}->{cos_despues:.3f} "
            f"sep {sep_antes:.3f}->{sep_despues:.3f} "
            f"crop_res={cr_ok}({cr_m})"
        )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)

    ph_a = np.mean([r["phash_antes"] for r in filas])
    ph_d = np.mean([r["phash_despues"] for r in filas])
    cos_a = np.mean([r["cos_orig_antes"] for r in filas])
    cos_d = np.mean([r["cos_orig_despues"] for r in filas])
    sep_a = np.mean([r["sep_antes"] for r in filas])
    sep_d = np.mean([r["sep_despues"] for r in filas])
    det_a = sum(1 for r in filas if r["detectable_antes"])
    det_d = sum(1 for r in filas if r["detectable_despues"])
    cr_ok_n = sum(1 for r in filas if r["crop_res_ok"])

    print("\n" + "=" * 60)
    print("RESUMEN RECTIFICACION")
    print("=" * 60)
    print(f"Deteccion OK: {n_ok}/{len(filas)}  fallback: {n_fallback}/{len(filas)}")
    print(f"pHash medio:     {ph_a:.1f} -> {ph_d:.1f}")
    print(f"Coseno original: {cos_a:.3f} -> {cos_d:.3f}")
    print(f"Separacion:      {sep_a:.3f} -> {sep_d:.3f}")
    print(f"Detectables (umbrales optimistas): {det_a} -> {det_d} / {len(filas)}")
    print(f"crop_resistant_hash match: {cr_ok_n}/{len(filas)}")
    print(f"CSV: {OUT_CSV}")
    print(f"Imagenes: {DIR_RECT}")

    resetear_embedder()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
