#!/usr/bin/env python3
"""
Bloque 5b — Diagnóstico de anomalías de inliers (visual + anti-degeneración).

NO modifica pares.csv. NO toca core/comparador.py.

Uso:
    python experimentos/exp_diagnostico_matches.py
"""

from __future__ import annotations

import csv
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from core.hasher import (  # noqa: E402
    EXTENSIONES,
    distancia_hamming,
    hash_perceptual_desde_imagen,
)
from experimentos._util import BENCH, abrir_rgb, cargar_pares  # noqa: E402
from experimentos.exp_features_locales import (  # noqa: E402
    MAX_LADO,
    MIN_MATCHES_HOMO,
    NFEATURES,
    RANSAC_REPROJ,
    RATIO_LOWE,
    UMBRALES,
    construir_verdaderos,
    crear_detector,
    extraer,
    listar_imgs,
    preprocesar_gris,
)

DIR_VIS = RAIZ / "experimentos" / "matches_visual"
OUT_CSV = RAIZ / "experimentos" / "resultados_diagnostico.csv"
OUT_MD = RAIZ / "experimentos" / "resumen_diagnostico.md"
OUT_CURVA = RAIZ / "experimentos" / "resultados_features_sanos.csv"

# (consulta, base, etiqueta) — números SIFT del Bloque 5
CASOS_VISUAL = [
    # anomalías
    ("IMG_2952.HEIC", "20260720_180834.jpg", "anomalia_910"),
    ("IMG_2955.HEIC", "20260720_181252.jpg", "anomalia_484"),
    ("IMG_2949.HEIC", "20260720_181102.jpg", "anomalia_399"),
    ("IMG_2945.HEIC", "20260720_181544.jpg", "anomalia_305"),
    ("IMG_2951.HEIC", "20260720_180902.jpg", "anomalia_252"),
    # TP confirmados
    ("IMG_2947.HEIC", "20260720_181547.jpg", "tp"),
    ("IMG_2948.HEIC", "20260720_181126.jpg", "tp"),
    ("IMG_2950.HEIC", "20260720_180912.jpg", "tp"),
    ("IMG_2957.HEIC", "20260720_181544.jpg", "tp"),
    # borderline
    ("IMG_2954.HEIC", "20260720_180819.jpg", "border_59"),
]

AREA_MIN_FRAC = 0.20
DET_MIN, DET_MAX = 0.1, 10.0


@dataclass
class MatchResultado:
    matches_ratio: int
    inliers: int
    inliers_sanos: int
    inlier_ratio: float
    frac_area_q: float
    frac_area_b: float
    det_2x2: float | None
    degenerado: bool
    motivo_degen: str
    H: np.ndarray | None
    mask: np.ndarray | None
    buenos: list
    kp_q: list
    kp_b: list
    gris_q: np.ndarray
    gris_b: np.ndarray


def match_completo(
    gris_q: np.ndarray,
    gris_b: np.ndarray,
    detector_nombre: str = "SIFT",
) -> MatchResultado:
    detector = crear_detector(detector_nombre)
    kp_q, desc_q = extraer(detector, gris_q)
    kp_b, desc_b = extraer(detector, gris_b)

    vacio = MatchResultado(
        0, 0, 0, 0.0, 0.0, 0.0, None, True, "sin_descriptores",
        None, None, [], kp_q, kp_b, gris_q, gris_b,
    )
    if desc_q is None or desc_b is None or len(desc_q) < 2 or len(desc_b) < 2:
        return vacio

    norm = cv2.NORM_L2 if detector_nombre == "SIFT" else cv2.NORM_HAMMING
    bf = cv2.BFMatcher(norm, crossCheck=False)
    try:
        knn = bf.knnMatch(desc_q, desc_b, k=2)
    except cv2.error:
        return vacio

    buenos: list = []
    for par in knn:
        if len(par) < 2:
            continue
        m, n = par
        if m.distance < RATIO_LOWE * n.distance:
            buenos.append(m)

    n_match = len(buenos)
    if n_match < MIN_MATCHES_HOMO:
        return MatchResultado(
            n_match, 0, 0, 0.0, 0.0, 0.0, None, True, "pocos_matches",
            None, None, buenos, kp_q, kp_b, gris_q, gris_b,
        )

    src = np.float32([kp_q[m.queryIdx].pt for m in buenos]).reshape(-1, 1, 2)
    dst = np.float32([kp_b[m.trainIdx].pt for m in buenos]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_REPROJ)
    if mask is None or H is None:
        return MatchResultado(
            n_match, 0, 0, 0.0, 0.0, 0.0, None, True, "homografia_nula",
            None, None, buenos, kp_q, kp_b, gris_q, gris_b,
        )

    mask_flat = mask.ravel().astype(bool)
    inliers = int(mask_flat.sum())
    pts_q = src.reshape(-1, 2)[mask_flat]
    pts_b = dst.reshape(-1, 2)[mask_flat]

    hq, wq = gris_q.shape[:2]
    hb, wb = gris_b.shape[:2]
    area_q = float(hq * wq)
    area_b = float(hb * wb)

    def frac_bbox(pts: np.ndarray, area: float) -> float:
        if len(pts) < 2:
            return 0.0
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        return float(max(x1 - x0, 1.0) * max(y1 - y0, 1.0) / area)

    frac_q = frac_bbox(pts_q, area_q)
    frac_b = frac_bbox(pts_b, area_b)

    # Submatriz lineal 2×2 de H
    A = H[:2, :2]
    det = float(np.linalg.det(A))

    motivos: list[str] = []
    if frac_q < AREA_MIN_FRAC or frac_b < AREA_MIN_FRAC:
        motivos.append(
            f"dispersion(frac_q={frac_q:.3f},frac_b={frac_b:.3f}<{AREA_MIN_FRAC})"
        )
    if det <= 0:
        motivos.append(f"reflexion_o_det_neg(det={det:.4f})")
    elif det < DET_MIN or det > DET_MAX:
        motivos.append(f"det_fuera_rango(det={det:.4f})")

    degenerado = bool(motivos)
    inliers_sanos = 0 if degenerado else inliers
    motivo = ";".join(motivos) if motivos else "ok"

    return MatchResultado(
        n_match,
        inliers,
        inliers_sanos,
        inliers / n_match if n_match else 0.0,
        frac_q,
        frac_b,
        det,
        degenerado,
        motivo,
        H,
        mask,
        buenos,
        kp_q,
        kp_b,
        gris_q,
        gris_b,
    )


def dibujar_inliers(res: MatchResultado, ruta_out: Path, titulo: str) -> None:
    if res.mask is None or not res.buenos:
        # imagen vacía con mensaje
        canvas = np.zeros((200, 800, 3), dtype=np.uint8)
        cv2.putText(
            canvas, f"{titulo}: sin inliers", (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2,
        )
        cv2.imwrite(str(ruta_out), canvas)
        return

    mask_list = res.mask.ravel().tolist()
    img = cv2.drawMatches(
        res.gris_q,
        res.kp_q,
        res.gris_b,
        res.kp_b,
        res.buenos,
        None,
        matchColor=(0, 255, 0),
        singlePointColor=(255, 0, 0),
        matchesMask=mask_list,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    # banner
    banner = np.zeros((56, img.shape[1], 3), dtype=np.uint8)
    color = (0, 0, 255) if res.degenerado else (0, 200, 0)
    det_txt = f"{res.det_2x2:.3f}" if res.det_2x2 is not None else "na"
    txt = (
        f"{titulo} | inl={res.inliers} sanos={res.inliers_sanos} "
        f"fracQ={res.frac_area_q:.2f} fracB={res.frac_area_b:.2f} "
        f"det={det_txt} "
        f"{'DEGEN:'+res.motivo_degen if res.degenerado else 'OK'}"
    )
    cv2.putText(banner, txt[:140], (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
    out = np.vstack([banner, img])
    cv2.imwrite(str(ruta_out), out)


def main() -> int:
    cv2.setRNGSeed(42)
    DIR_VIS.mkdir(parents=True, exist_ok=True)

    try:
        pares = cargar_pares()
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return 1

    print("=" * 70)
    print("1) VISUALIZACIONES + CHEQUEOS (casos seleccionados, SIFT)")
    print("=" * 70)

    filas_diag: list[dict] = []
    for consulta, base, etiqueta in CASOS_VISUAL:
        rq = BENCH / "recapturas" / consulta
        rb = BENCH / "archivo_base" / base
        if not rq.exists() or not rb.exists():
            print(f"SKIP faltan: {consulta} / {base}")
            continue
        gris_q = preprocesar_gris(rq)
        gris_b = preprocesar_gris(rb)
        res = match_completo(gris_q, gris_b, "SIFT")
        stem_q = Path(consulta).stem
        stem_b = Path(base).stem.replace("20260720_", "")
        out_name = f"{etiqueta}_{stem_q}_vs_{stem_b}.jpg"
        out_path = DIR_VIS / out_name
        titulo = f"{etiqueta} {stem_q}↔{stem_b}"
        dibujar_inliers(res, out_path, titulo)
        fila = {
            "etiqueta": etiqueta,
            "consulta": consulta,
            "base": base,
            "matches_ratio_test": res.matches_ratio,
            "inliers": res.inliers,
            "inliers_sanos": res.inliers_sanos,
            "frac_area_q": round(res.frac_area_q, 4),
            "frac_area_b": round(res.frac_area_b, 4),
            "det_2x2": None if res.det_2x2 is None else round(res.det_2x2, 4),
            "degenerado": res.degenerado,
            "motivo": res.motivo_degen,
            "imagen": str(out_path.relative_to(RAIZ)).replace("\\", "/"),
        }
        filas_diag.append(fila)
        estado = "DEGEN" if res.degenerado else "OK"
        det_txt = f"{res.det_2x2:.3f}" if res.det_2x2 is not None else "na"
        print(
            f"[{etiqueta:12}] {consulta} ↔ {base}: "
            f"inl={res.inliers} sanos={res.inliers_sanos} "
            f"frac={res.frac_area_q:.2f}/{res.frac_area_b:.2f} "
            f"det={det_txt} {estado} ({res.motivo_degen}) → {out_name}"
        )

    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas_diag[0].keys()))
        w.writeheader()
        w.writerows(filas_diag)

    # --- Curva con inliers sanos (SIFT, bench completo) ---
    print("\n" + "=" * 70)
    print("2) CURVA DE DECISION CON INLIERS SANOS (SIFT, bench completo)")
    print("=" * 70)

    base_paths = listar_imgs(BENCH / "archivo_base")
    recap_paths = listar_imgs(BENCH / "recapturas")
    nuevas_paths = listar_imgs(BENCH / "originales_nuevas")

    phash_base = {
        p.name: hash_perceptual_desde_imagen(abrir_rgb(p)) for p in base_paths
    }
    verdaderos = construir_verdaderos(pares, phash_base)

    detector = crear_detector("SIFT")
    print("Cache descriptores base...")
    cache: dict[str, tuple] = {}
    gris_base: dict[str, np.ndarray] = {}
    for p in base_paths:
        g = preprocesar_gris(p)
        gris_base[p.name] = g
        cache[p.name] = extraer(detector, g)
        print(f"  {p.name}: kp={len(cache[p.name][0])}")

    filas_full: list[dict] = []
    scores_raw: dict[str, list[tuple[int, str]]] = defaultdict(list)
    scores_sanos: dict[str, list[tuple[int, str]]] = defaultdict(list)
    n_degen = 0
    n_cmp = 0
    t0 = time.perf_counter()

    consultas = [("recaptura", p) for p in recap_paths] + [
        ("original_nueva", p) for p in nuevas_paths
    ]
    for tipo, qpath in consultas:
        gris_q = preprocesar_gris(qpath)
        kp_q, desc_q = extraer(detector, gris_q)
        print(f"consulta {qpath.name} kp={len(kp_q)}")
        for bname, (kp_b, desc_b) in cache.items():
            # match usando grises (para chequeos espaciales)
            # reutilizamos match_completo sería re-detectar; inline con cache
            res = _match_con_cache(
                gris_q, kp_q, desc_q, gris_base[bname], kp_b, desc_b
            )
            n_cmp += 1
            if res.degenerado and res.inliers > 0:
                n_degen += 1
            es_par = (
                bname in verdaderos.get(qpath.name, set())
                if tipo == "recaptura"
                else False
            )
            filas_full.append(
                {
                    "consulta": qpath.name,
                    "base": bname,
                    "tipo_consulta": tipo,
                    "inliers": res.inliers,
                    "inliers_sanos": res.inliers_sanos,
                    "degenerado": res.degenerado,
                    "motivo": res.motivo_degen,
                    "frac_area_q": round(res.frac_area_q, 4),
                    "frac_area_b": round(res.frac_area_b, 4),
                    "det_2x2": None if res.det_2x2 is None else round(res.det_2x2, 4),
                    "es_par_verdadero": es_par,
                }
            )
            scores_raw[qpath.name].append((res.inliers, bname))
            scores_sanos[qpath.name].append((res.inliers_sanos, bname))

    print(f"Comparaciones: {n_cmp}  degeneradas(con inl>0): {n_degen}  "
          f"tiempo: {time.perf_counter()-t0:.1f}s")

    with open(OUT_CURVA, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas_full[0].keys()))
        w.writeheader()
        w.writerows(filas_full)

    def curva(scores: dict[str, list[tuple[int, str]]], label: str) -> list[str]:
        lines = [f"### {label}\n", "| umbral | recall | FP | detalle |", "|---:|---:|---:|---|"]
        print(f"\n--- {label} ---")
        print(f"{'umbral':>8} {'recall':>8} {'FP':>8}  detalle")
        for u in UMBRALES:
            tp = 0
            for q in recap_paths:
                sc = scores[q.name]
                if not sc:
                    continue
                top_inl, top_b = max(sc, key=lambda x: x[0])
                vset = verdaderos.get(q.name, set())
                if top_b in vset and top_inl >= u:
                    tp += 1
            fp = 0
            for q in nuevas_paths:
                sc = scores[q.name]
                if sc and max(s[0] for s in sc) >= u:
                    fp += 1
            recall = tp / len(recap_paths) if recap_paths else 0.0
            tasa_fp = fp / len(nuevas_paths) if nuevas_paths else 0.0
            det = f"TP={tp}/{len(recap_paths)} FP={fp}/{len(nuevas_paths)}"
            print(f"{u:8d} {recall*100:7.1f}% {tasa_fp*100:7.1f}%  {det}")
            lines.append(
                f"| {u} | {recall*100:.1f}% | {tasa_fp*100:.1f}% | {det} |"
            )
        lines.append("")
        return lines

    # Separación sanos por recaptura
    print("\n" + "=" * 70)
    print("SEPARACION CON INLIERS SANOS")
    print("=" * 70)
    print(
        f"{'consulta':16} {'inl_v':>6} {'san_v':>6} {'inl_f':>6} {'san_f':>6} "
        f"{'top1_raw':>8} {'top1_san':>8}"
    )
    sep_lines = [
        "## Separación raw vs sanos (SIFT)\n",
        "| consulta | inl_v | san_v | inl_f | san_f | top1_raw OK | top1_sanos OK |",
        "|---|---:|---:|---:|---:|:---:|:---:|",
    ]
    for q in recap_paths:
        vset = verdaderos.get(q.name, set())
        raw = scores_raw[q.name]
        san = scores_sanos[q.name]
        inl_v = max((i for i, b in raw if b in vset), default=0)
        san_v = max((i for i, b in san if b in vset), default=0)
        inl_f = max((i for i, b in raw if b not in vset), default=0)
        san_f = max((i for i, b in san if b not in vset), default=0)
        top_r = max(raw, key=lambda x: x[0])
        top_s = max(san, key=lambda x: x[0])
        ok_r = "SI" if top_r[1] in vset else "NO"
        ok_s = "SI" if top_s[1] in vset and top_s[0] > 0 else "NO"
        print(
            f"{q.name:16} {inl_v:6d} {san_v:6d} {inl_f:6d} {san_f:6d} "
            f"{ok_r:>8} {ok_s:>8}"
        )
        sep_lines.append(
            f"| {q.name} | {inl_v} | {san_v} | {inl_f} | {san_f} | {ok_r} | {ok_s} |"
        )
    sep_lines.append("")

    md: list[str] = [
        "# Resumen diagnóstico matches (Bloque 5b)\n",
        f"Imágenes en `{DIR_VIS.relative_to(RAIZ).as_posix()}/` "
        "(solo inliers RANSAC dibujados).\n",
        "## Casos visualizados\n",
        "| etiqueta | consulta | base | inl | sanos | fracQ | fracB | det | degen | motivo |",
        "|---|---|---|---:|---:|---:|---:|---:|:---:|---|",
    ]
    for fila in filas_diag:
        md.append(
            f"| {fila['etiqueta']} | {fila['consulta']} | {fila['base']} | "
            f"{fila['inliers']} | {fila['inliers_sanos']} | "
            f"{fila['frac_area_q']} | {fila['frac_area_b']} | {fila['det_2x2']} | "
            f"{'SI' if fila['degenerado'] else 'NO'} | {fila['motivo']} |"
        )
    md.append("")
    md.extend(sep_lines)
    md.append("## Curvas de decisión\n")
    md.extend(curva(scores_raw, "SIFT inliers RAW (sin filtro)"))
    md.extend(curva(scores_sanos, "SIFT inliers SANOS (anti-degeneración)"))
    md.append("## Criterios anti-degeneración\n")
    md.append(
        f"- Dispersión: bbox inliers ≥ {AREA_MIN_FRAC*100:.0f}% del área "
        "(consulta y base)."
    )
    md.append(
        f"- Homografía: det(H[:2,:2]) ∈ [{DET_MIN}, {DET_MAX}] y det > 0 "
        "(sin reflexión)."
    )
    md.append(
        "- Si falla alguno → `inliers_sanos = 0` y se marca degenerado.\n"
    )
    md.append(
        f"- Comparaciones totales: {n_cmp}; con inl>0 marcadas degeneradas: {n_degen}.\n"
    )
    md.append(
        "**Nota:** `pares.csv` no fue modificado. Revisar las imágenes en "
        "`matches_visual/` para corregir etiquetas a mano.\n"
    )

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"\nVisuales: {DIR_VIS}")
    print(f"Diag CSV: {OUT_CSV}")
    print(f"Full CSV: {OUT_CURVA}")
    print(f"MD: {OUT_MD}")
    return 0


def _match_con_cache(
    gris_q: np.ndarray,
    kp_q: list,
    desc_q: np.ndarray | None,
    gris_b: np.ndarray,
    kp_b: list,
    desc_b: np.ndarray | None,
) -> MatchResultado:
    """Igual que match_completo pero sin re-detectar keypoints."""
    vacio = MatchResultado(
        0, 0, 0, 0.0, 0.0, 0.0, None, True, "sin_descriptores",
        None, None, [], kp_q, kp_b, gris_q, gris_b,
    )
    if desc_q is None or desc_b is None or len(desc_q) < 2 or len(desc_b) < 2:
        return vacio

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    try:
        knn = bf.knnMatch(desc_q, desc_b, k=2)
    except cv2.error:
        return vacio

    buenos: list = []
    for par in knn:
        if len(par) < 2:
            continue
        m, n = par
        if m.distance < RATIO_LOWE * n.distance:
            buenos.append(m)

    n_match = len(buenos)
    if n_match < MIN_MATCHES_HOMO:
        return MatchResultado(
            n_match, 0, 0, 0.0, 0.0, 0.0, None, True, "pocos_matches",
            None, None, buenos, kp_q, kp_b, gris_q, gris_b,
        )

    src = np.float32([kp_q[m.queryIdx].pt for m in buenos]).reshape(-1, 1, 2)
    dst = np.float32([kp_b[m.trainIdx].pt for m in buenos]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_REPROJ)
    if mask is None or H is None:
        return MatchResultado(
            n_match, 0, 0, 0.0, 0.0, 0.0, None, True, "homografia_nula",
            None, None, buenos, kp_q, kp_b, gris_q, gris_b,
        )

    mask_flat = mask.ravel().astype(bool)
    inliers = int(mask_flat.sum())
    pts_q = src.reshape(-1, 2)[mask_flat]
    pts_b = dst.reshape(-1, 2)[mask_flat]
    hq, wq = gris_q.shape[:2]
    hb, wb = gris_b.shape[:2]

    def frac_bbox(pts: np.ndarray, area: float) -> float:
        if len(pts) < 2:
            return 0.0
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        return float(max(x1 - x0, 1.0) * max(y1 - y0, 1.0) / area)

    frac_q = frac_bbox(pts_q, float(hq * wq))
    frac_b = frac_bbox(pts_b, float(hb * wb))
    det = float(np.linalg.det(H[:2, :2]))

    motivos: list[str] = []
    if frac_q < AREA_MIN_FRAC or frac_b < AREA_MIN_FRAC:
        motivos.append(
            f"dispersion(frac_q={frac_q:.3f},frac_b={frac_b:.3f}<{AREA_MIN_FRAC})"
        )
    if det <= 0:
        motivos.append(f"reflexion_o_det_neg(det={det:.4f})")
    elif det < DET_MIN or det > DET_MAX:
        motivos.append(f"det_fuera_rango(det={det:.4f})")

    degenerado = bool(motivos)
    return MatchResultado(
        n_match,
        inliers,
        0 if degenerado else inliers,
        inliers / n_match if n_match else 0.0,
        frac_q,
        frac_b,
        det,
        degenerado,
        ";".join(motivos) if motivos else "ok",
        H,
        mask,
        buenos,
        kp_q,
        kp_b,
        gris_q,
        gris_b,
    )


if __name__ == "__main__":
    raise SystemExit(main())
