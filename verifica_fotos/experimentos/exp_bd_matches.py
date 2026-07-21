#!/usr/bin/env python3
"""
Experimento operacional — montón único (carpeta BD).

Sin carpetas recaptura/original: encuentra matches entre todas las fotos
con ORB+RANSAC (umbral inliers configurable).

Uso:
    python experimentos/exp_bd_matches.py
"""

from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import cv2  # noqa: E402

from experimentos._util import BENCH, cargar_pares  # noqa: E402
from experimentos.exp_features_locales import (  # noqa: E402
    crear_detector,
    extraer,
    listar_imgs,
    match_y_ransac,
    preprocesar_gris,
)

DIR_BD = BENCH / "BD"
OUT_CSV = RAIZ / "experimentos" / "resultados_bd_matches.csv"
OUT_MD = RAIZ / "experimentos" / "resumen_bd_matches.md"
UMBRAL = 15


class UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def main() -> int:
    cv2.setRNGSeed(42)
    paths = listar_imgs(DIR_BD)
    if len(paths) < 2:
        print(f"ERROR: se necesitan ≥2 imágenes en {DIR_BD}")
        return 1

    nombres = [p.name for p in paths]
    print(f"BD: {len(paths)} fotos en {DIR_BD}")
    print(f"Comparaciones: {len(paths)*(len(paths)-1)//2} (ORB, umbral≥{UMBRAL})")

    # GT opcional (solo para anotar el reporte; no guía el matching)
    gt_pairs: set[tuple[str, str]] = set()
    try:
        for fila in cargar_pares():
            a, b = fila["recaptura"], fila["original"]
            gt_pairs.add(tuple(sorted((a, b))))
    except FileNotFoundError:
        pass

    print("Extrayendo descriptores ORB...")
    det = crear_detector("ORB")
    cache: dict[str, tuple] = {}
    t0 = time.perf_counter()
    for p in paths:
        g = preprocesar_gris(p)
        cache[p.name] = extraer(det, g)
        print(f"  {p.name}: kp={len(cache[p.name][0])}")
    print(f"Cache en {time.perf_counter()-t0:.1f}s")

    print("Matching all-pairs...")
    filas: list[dict] = []
    matches_fuertes: list[tuple[int, str, str]] = []
    t1 = time.perf_counter()
    n_cmp = 0
    for i, a in enumerate(nombres):
        kp_a, desc_a = cache[a]
        for b in nombres[i + 1 :]:
            kp_b, desc_b = cache[b]
            _, inl, ratio = match_y_ransac(desc_a, kp_a, desc_b, kp_b, "ORB")
            n_cmp += 1
            es_gt = tuple(sorted((a, b))) in gt_pairs
            fila = {
                "foto_a": a,
                "foto_b": b,
                "inliers": inl,
                "inlier_ratio": round(ratio, 4),
                "match": inl >= UMBRAL,
                "en_pares_csv": es_gt,
            }
            filas.append(fila)
            if inl >= UMBRAL:
                matches_fuertes.append((inl, a, b))
        if (i + 1) % 5 == 0 or i == len(nombres) - 1:
            print(f"  progreso {i+1}/{len(nombres)}...")

    dt = time.perf_counter() - t1
    print(f"Listo: {n_cmp} cmp en {dt:.1f}s ({dt/max(n_cmp,1)*1000:.0f} ms/cmp)")

    matches_fuertes.sort(reverse=True)

    # Clustering
    uf = UnionFind(nombres)
    for inl, a, b in matches_fuertes:
        uf.union(a, b)

    clusters: dict[str, list[str]] = {}
    for n in nombres:
        clusters.setdefault(uf.find(n), []).append(n)
    for v in clusters.values():
        v.sort()
    clusters_multi = sorted(
        [c for c in clusters.values() if len(c) > 1],
        key=lambda c: (-len(c), c[0]),
    )
    singles = sorted(c[0] for c in clusters.values() if len(c) == 1)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)

    # Consola
    print("\n" + "=" * 70)
    print(f"MATCHES ORB (inliers ≥ {UMBRAL}) — {len(matches_fuertes)} pares")
    print("=" * 70)
    print(f"{'inl':>5}  {'foto_a':28}  {'foto_b':28}  GT?")
    for inl, a, b in matches_fuertes:
        gt = "SI" if tuple(sorted((a, b))) in gt_pairs else ""
        print(f"{inl:5d}  {a:28}  {b:28}  {gt}")

    print("\n" + "=" * 70)
    print(f"CLUSTERS (≥2 fotos) — {len(clusters_multi)} grupos")
    print("=" * 70)
    for i, c in enumerate(clusters_multi, 1):
        heic = [x for x in c if x.upper().endswith(".HEIC")]
        jpg = [x for x in c if not x.upper().endswith(".HEIC")]
        print(f"\n  Grupo {i} ({len(c)} fotos):")
        print(f"    JPG:  {', '.join(jpg) if jpg else '(ninguno)'}")
        print(f"    HEIC: {', '.join(heic) if heic else '(ninguno)'}")

    print(f"\nSin match ({len(singles)} fotos):")
    for s in singles:
        print(f"  - {s}")

    # Cobertura vs pares.csv
    md = [
        f"# Matches no supervisados — carpeta BD ({len(paths)} fotos)\n",
        f"- Umbral ORB: inliers ≥ **{UMBRAL}**",
        f"- Pares match: **{len(matches_fuertes)}**",
        f"- Clusters multi: **{len(clusters_multi)}**",
        f"- Sin pareja: **{len(singles)}**",
        f"- Tiempo: {dt:.1f}s ({n_cmp} comparaciones)\n",
        "## Pares detectados\n",
        "| inliers | foto_a | foto_b | en pares.csv |",
        "|---:|---|---|:---:|",
    ]
    for inl, a, b in matches_fuertes:
        gt = "SI" if tuple(sorted((a, b))) in gt_pairs else ""
        md.append(f"| {inl} | `{a}` | `{b}` | {gt} |")

    md.append("\n## Clusters\n")
    for i, c in enumerate(clusters_multi, 1):
        md.append(f"### Grupo {i} ({len(c)} fotos)\n")
        for x in c:
            md.append(f"- `{x}`")
        md.append("")

    md.append("## Sin match\n")
    for s in singles:
        md.append(f"- `{s}`")
    md.append("")

    if gt_pairs:
        encontrados = {tuple(sorted((a, b))) for _, a, b in matches_fuertes}
        hit = sum(1 for p in gt_pairs if p in encontrados)
        md.append(
            f"\n## Vs pares.csv\n\n"
            f"GT pairs recuperados: **{hit}/{len(gt_pairs)}** "
            f"({100*hit/len(gt_pairs):.0f}%)\n"
        )
        miss = [p for p in gt_pairs if p not in encontrados]
        if miss:
            md.append("No recuperados:\n")
            for a, b in miss:
                # buscar inliers
                inl = next(
                    (r["inliers"] for r in filas if {r["foto_a"], r["foto_b"]} == {a, b}),
                    "?",
                )
                md.append(f"- `{a}` ↔ `{b}` (inliers={inl})")
            md.append("")
        print(f"\nVs pares.csv: {hit}/{len(gt_pairs)} GT recuperados")

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"\nCSV: {OUT_CSV}")
    print(f"MD:  {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
