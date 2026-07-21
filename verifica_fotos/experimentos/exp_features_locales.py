#!/usr/bin/env python3
"""
Bloque 5 — Matching de features locales (SIFT/ORB) + RANSAC.

NO usa CLIP/torch. NO toca core/comparador.py.

Uso:
    python experimentos/exp_features_locales.py
"""

from __future__ import annotations

import csv
import os
import statistics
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

OUT_CSV = RAIZ / "experimentos" / "resultados_features.csv"
OUT_MD = RAIZ / "experimentos" / "resumen_features.md"
MAX_LADO = 1600
NFEATURES = 4000
RATIO_LOWE = 0.75
MIN_MATCHES_HOMO = 8
RANSAC_REPROJ = 5.0
UMBRALES = (10, 15, 20, 25, 30, 40, 50)
DETECTORES = ("SIFT", "ORB")


@dataclass
class Descriptores:
    nombre: str
    kp: list
    desc: np.ndarray | None


def listar_imgs(carpeta: Path) -> list[Path]:
    if not carpeta.is_dir():
        return []
    return sorted(
        p for p in carpeta.iterdir() if p.suffix.lower() in EXTENSIONES and p.is_file()
    )


def preprocesar_gris(ruta: Path) -> np.ndarray:
    """RGB via PIL → gris → resize máx 1600 → CLAHE."""
    rgb = np.asarray(abrir_rgb(ruta), dtype=np.uint8)
    gris = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gris.shape[:2]
    lado = max(h, w)
    if lado > MAX_LADO:
        escala = MAX_LADO / float(lado)
        gris = cv2.resize(
            gris,
            (int(round(w * escala)), int(round(h * escala))),
            interpolation=cv2.INTER_AREA,
        )
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gris)


def crear_detector(nombre: str):
    if nombre == "SIFT":
        return cv2.SIFT_create(nfeatures=NFEATURES)
    if nombre == "ORB":
        return cv2.ORB_create(nfeatures=NFEATURES)
    raise ValueError(nombre)


def extraer(detector, gris: np.ndarray) -> tuple[list, np.ndarray | None]:
    kp, desc = detector.detectAndCompute(gris, None)
    return kp, desc


def match_y_ransac(
    desc_q: np.ndarray | None,
    kp_q: list,
    desc_b: np.ndarray | None,
    kp_b: list,
    detector: str,
) -> tuple[int, int, float]:
    """Retorna (matches_ratio_test, inliers, inlier_ratio)."""
    if desc_q is None or desc_b is None or len(kp_q) < 2 or len(kp_b) < 2:
        return 0, 0, 0.0
    if len(desc_q) < 2 or len(desc_b) < 2:
        return 0, 0, 0.0

    norm = cv2.NORM_L2 if detector == "SIFT" else cv2.NORM_HAMMING
    bf = cv2.BFMatcher(norm, crossCheck=False)
    try:
        knn = bf.knnMatch(desc_q, desc_b, k=2)
    except cv2.error:
        return 0, 0, 0.0

    buenos: list = []
    for par in knn:
        if len(par) < 2:
            continue
        m, n = par
        if m.distance < RATIO_LOWE * n.distance:
            buenos.append(m)

    n_match = len(buenos)
    if n_match < MIN_MATCHES_HOMO:
        return n_match, 0, 0.0

    src = np.float32([kp_q[m.queryIdx].pt for m in buenos]).reshape(-1, 1, 2)
    dst = np.float32([kp_b[m.trainIdx].pt for m in buenos]).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_REPROJ)
    if mask is None:
        return n_match, 0, 0.0
    inliers = int(mask.ravel().sum())
    ratio = inliers / n_match if n_match else 0.0
    return n_match, inliers, ratio


def construir_verdaderos(
    pares: list[dict], phash_base: dict[str, object]
) -> dict[str, set[str]]:
    """consulta → set de nombres base que cuentan como par verdadero (exacto|hermano)."""
    out: dict[str, set[str]] = {}
    for fila in pares:
        rec = fila["recaptura"]
        orig = fila["original"]
        verdaderos = {orig}
        if orig in phash_base:
            ho = phash_base[orig]
            for nom, hb in phash_base.items():
                if distancia_hamming(ho, hb) <= 10:
                    verdaderos.add(nom)
        out[rec] = verdaderos
    return out


def main() -> int:
    cv2.setRNGSeed(42)

    try:
        pares = cargar_pares()
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return 1

    base_paths = listar_imgs(BENCH / "archivo_base")
    recap_paths = listar_imgs(BENCH / "recapturas")
    nuevas_paths = listar_imgs(BENCH / "originales_nuevas")
    if not base_paths or not recap_paths:
        print("ERROR: faltan imágenes en bench_real/")
        return 1

    print(f"Base={len(base_paths)}  Recapturas={len(recap_paths)}  Nuevas={len(nuevas_paths)}")
    print("Calculando pHash de la base (hermanos)...")
    phash_base: dict[str, object] = {}
    for p in base_paths:
        phash_base[p.name] = hash_perceptual_desde_imagen(abrir_rgb(p))
    verdaderos = construir_verdaderos(pares, phash_base)
    for rec, s in verdaderos.items():
        if len(s) > 1:
            print(f"  {rec}: verdaderos={sorted(s)}")

    filas: list[dict] = []
    tiempos: dict[str, list[float]] = {d: [] for d in DETECTORES}
    sep_por_det: dict[str, list[dict]] = {d: [] for d in DETECTORES}

    for det_nombre in DETECTORES:
        print(f"\n===== Detector {det_nombre} =====")
        detector = crear_detector(det_nombre)

        print("Cache descriptores base...")
        t0 = time.perf_counter()
        cache_base: dict[str, Descriptores] = {}
        for p in base_paths:
            gris = preprocesar_gris(p)
            kp, desc = extraer(detector, gris)
            cache_base[p.name] = Descriptores(p.name, kp, desc)
            print(f"  base {p.name}: kp={len(kp)}")
        print(f"  cache base en {time.perf_counter() - t0:.1f}s")

        consultas = [("recaptura", p) for p in recap_paths] + [
            ("original_nueva", p) for p in nuevas_paths
        ]

        # Acumuladores por consulta
        scores_por_q: dict[str, list[tuple[int, str, int, float]]] = defaultdict(list)

        for tipo, qpath in consultas:
            gris_q = preprocesar_gris(qpath)
            kp_q, desc_q = extraer(detector, gris_q)
            print(f"  consulta {qpath.name}: kp={len(kp_q)}")

            for bname, bdesc in cache_base.items():
                t1 = time.perf_counter()
                n_m, inl, inl_r = match_y_ransac(
                    desc_q, kp_q, bdesc.desc, bdesc.kp, det_nombre
                )
                dt = time.perf_counter() - t1
                tiempos[det_nombre].append(dt)

                es_par = False
                if tipo == "recaptura":
                    es_par = bname in verdaderos.get(qpath.name, set())

                filas.append(
                    {
                        "consulta": qpath.name,
                        "base": bname,
                        "tipo_consulta": tipo,
                        "detector": det_nombre,
                        "matches_ratio_test": n_m,
                        "inliers": inl,
                        "inlier_ratio": round(inl_r, 4),
                        "es_par_verdadero": es_par,
                        "segundos": round(dt, 4),
                    }
                )
                scores_por_q[qpath.name].append((inl, bname, n_m, inl_r))

        # Separación por recaptura
        for qpath in recap_paths:
            qn = qpath.name
            scores = scores_por_q[qn]
            vset = verdaderos.get(qn, set())
            inl_v = max((inl for inl, bn, _, _ in scores if bn in vset), default=0)
            mejor_v = max(
                ((inl, bn) for inl, bn, _, _ in scores if bn in vset),
                default=(0, ""),
            )
            inl_f = max((inl for inl, bn, _, _ in scores if bn not in vset), default=0)
            mejor_f = max(
                ((inl, bn) for inl, bn, _, _ in scores if bn not in vset),
                default=(0, ""),
            )
            top1 = max(scores, key=lambda x: x[0])
            sep = inl_v - inl_f
            sep_por_det[det_nombre].append(
                {
                    "consulta": qn,
                    "inliers_verdadero": inl_v,
                    "base_verdadero": mejor_v[1],
                    "inliers_mejor_falso": inl_f,
                    "base_mejor_falso": mejor_f[1],
                    "separacion": sep,
                    "top1_base": top1[1],
                    "top1_inliers": top1[0],
                    "top1_es_verdadero": top1[1] in vset,
                }
            )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)

    # --- Resumen ---
    lineas: list[str] = []
    lineas.append("# Resumen — Features locales (Bloque 5)\n")
    lineas.append(f"- Base: {len(base_paths)} | Recapturas: {len(recap_paths)} | Nuevas: {len(nuevas_paths)}")
    lineas.append(f"- Comparaciones totales (filas CSV): {len(filas)}")
    lineas.append("")

    print("\n" + "=" * 72)
    print("SEPARACION POR RECAPTURA")
    print("=" * 72)

    for det in DETECTORES:
        print(f"\n--- {det} ---")
        print(
            f"{'consulta':16} {'inl_v':>6} {'inl_f':>6} {'sep':>6} "
            f"{'top1_ok':>7}  verdadero / mejor_falso"
        )
        lineas.append(f"## Separación — {det}\n")
        lineas.append(
            "| consulta | inliers_v | inliers_falso | sep | top1 OK | base_v | mejor_falso |"
        )
        lineas.append("|---|---:|---:|---:|:---:|---|---|")
        for r in sep_por_det[det]:
            ok = "SI" if r["top1_es_verdadero"] else "NO"
            print(
                f"{r['consulta']:16} {r['inliers_verdadero']:6d} "
                f"{r['inliers_mejor_falso']:6d} {r['separacion']:6d} "
                f"{ok:>7}  {r['base_verdadero']} / {r['base_mejor_falso']}"
            )
            lineas.append(
                f"| {r['consulta']} | {r['inliers_verdadero']} | "
                f"{r['inliers_mejor_falso']} | {r['separacion']} | {ok} | "
                f"{r['base_verdadero']} | {r['base_mejor_falso']} |"
            )
        lineas.append("")

    lineas.append("## Distribuciones de inliers\n")
    print("\n" + "=" * 72)
    print("DISTRIBUCIONES INLIERS")
    print("=" * 72)
    for det in DETECTORES:
        verd = [int(f["inliers"]) for f in filas if f["detector"] == det and f["es_par_verdadero"]]
        falsos = [
            int(f["inliers"])
            for f in filas
            if f["detector"] == det and not f["es_par_verdadero"]
        ]
        def stats(xs: list[int]) -> str:
            if not xs:
                return "n=0"
            return (
                f"n={len(xs)} min={min(xs)} med={statistics.median(xs):.0f} "
                f"max={max(xs)} mean={statistics.mean(xs):.1f}"
            )
        print(f"{det} VERDADEROS: {stats(verd)}")
        print(f"{det} FALSOS:     {stats(falsos)}")
        lineas.append(f"- **{det} verdaderos:** {stats(verd)}")
        lineas.append(f"- **{det} falsos:** {stats(falsos)}")
    lineas.append("")

    lineas.append("## Curva de decisión (umbrales de inliers)\n")
    print("\n" + "=" * 72)
    print("CURVA DECISION")
    print("=" * 72)

    mejor = None  # (recall, -fp, -tiempo_med, det, umbral)
    for det in DETECTORES:
        print(f"\n--- {det} ---")
        print(f"{'umbral':>8} {'recall':>8} {'FP':>8}  detalle")
        lineas.append(f"### {det}\n")
        lineas.append("| umbral | recall | FP | detalle |")
        lineas.append("|---:|---:|---:|---|")
        for u in UMBRALES:
            tp = 0
            for r in sep_por_det[det]:
                if r["top1_es_verdadero"] and r["top1_inliers"] >= u:
                    tp += 1
            fp = 0
            for q in nuevas_paths:
                scores = [
                    int(f["inliers"])
                    for f in filas
                    if f["detector"] == det
                    and f["consulta"] == q.name
                    and f["tipo_consulta"] == "original_nueva"
                ]
                if scores and max(scores) >= u:
                    fp += 1
            recall = tp / len(recap_paths) if recap_paths else 0.0
            tasa_fp = fp / len(nuevas_paths) if nuevas_paths else 0.0
            det_txt = f"TP={tp}/{len(recap_paths)} FP={fp}/{len(nuevas_paths)}"
            print(f"{u:8d} {recall*100:7.1f}% {tasa_fp*100:7.1f}%  {det_txt}")
            lineas.append(
                f"| {u} | {recall*100:.1f}% | {tasa_fp*100:.1f}% | {det_txt} |"
            )
            cand = (recall, -fp, det, u)
            if mejor is None or cand > (mejor[0], mejor[1], mejor[3], mejor[4]):
                # prefer higher recall, then lower fp
                if mejor is None:
                    mejor = (recall, -fp, 0.0, det, u)
                else:
                    if (recall, -fp) > (mejor[0], mejor[1]):
                        mejor = (recall, -fp, 0.0, det, u)
                    elif (recall, -fp) == (mejor[0], mejor[1]):
                        # prefer FP=0 criterion success, then SIFT if tie on recall
                        if fp == 0 and -mejor[1] > 0:
                            mejor = (recall, -fp, 0.0, det, u)
        lineas.append("")

    # Elegir ganador con criterio de éxito: FP=0 y max recall; si empate SIFT
    ganador = None
    for det in DETECTORES:
        for u in UMBRALES:
            tp = sum(
                1
                for r in sep_por_det[det]
                if r["top1_es_verdadero"] and r["top1_inliers"] >= u
            )
            fp = 0
            for q in nuevas_paths:
                scores = [
                    int(f["inliers"])
                    for f in filas
                    if f["detector"] == det
                    and f["consulta"] == q.name
                    and f["tipo_consulta"] == "original_nueva"
                ]
                if scores and max(scores) >= u:
                    fp += 1
            recall = tp / len(recap_paths) if recap_paths else 0.0
            key = (1 if fp == 0 else 0, recall, 1 if det == "SIFT" else 0, -u)
            if ganador is None or key > ganador[0]:
                ganador = (key, det, u, recall, fp, tp)

    lineas.append("## Tiempos\n")
    print("\n" + "=" * 72)
    print("TIEMPOS")
    print("=" * 72)
    for det in DETECTORES:
        ts = tiempos[det]
        med = statistics.median(ts) if ts else 0
        total = sum(ts)
        print(
            f"{det}: n={len(ts)} med={med*1000:.1f} ms/cmp  "
            f"total={total:.1f}s  mean={statistics.mean(ts)*1000:.1f} ms"
        )
        lineas.append(
            f"- **{det}:** {len(ts)} cmp, mediana {med*1000:.1f} ms, "
            f"total {total:.1f}s"
        )
    lineas.append("")

    lineas.append("## Veredicto\n")
    print("\n" + "=" * 72)
    print("VEREDICTO")
    print("=" * 72)
    if ganador:
        _, det, u, recall, fp, tp = ganador
        ok_exito = recall >= 0.70 and fp == 0
        msg = (
            f"Mejor bajo criterio (prioriza FP=0, luego recall, luego SIFT): "
            f"**{det} @ inliers≥{u}** → recall {recall*100:.1f}% "
            f"({tp}/{len(recap_paths)}), FP={fp}/{len(nuevas_paths)}. "
            f"Criterio éxito (≥70% recall, FP=0): {'SÍ' if ok_exito else 'NO'}."
        )
        print(msg.replace("**", ""))
        lineas.append(msg)
        if ok_exito:
            lineas.append(
                "\n**Lectura:** la señal justifica rediseñar el comparador como "
                "pipeline candidatos (CLIP/pHash) → verificador geométrico "
                f"({det}, umbral {u})."
            )
        else:
            lineas.append(
                "\n**Lectura:** la señal no alcanza el criterio de éxito en este "
                "bench; revisar separaciones individuales antes de rediseñar."
            )

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")

    print(f"\nCSV: {OUT_CSV}")
    print(f"MD:  {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
