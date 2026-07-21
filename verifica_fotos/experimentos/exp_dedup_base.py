#!/usr/bin/env python3
"""
Bloque 5 — Clustering de casi-duplicados en archivo_base (pHash ≤ 10).

Uso:
    python experimentos/exp_dedup_base.py
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from core.hasher import (  # noqa: E402
    EXTENSIONES,
    distancia_hamming,
    hash_perceptual_desde_imagen,
)
from experimentos._util import BENCH, abrir_rgb  # noqa: E402

OUT_CSV = RAIZ / "experimentos" / "clusters_base.csv"
UMBRAL = 10


class UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {x: x for x in items}
        self.rank = {x: 0 for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def listar_imgs(carpeta: Path) -> list[Path]:
    return sorted(
        p for p in carpeta.iterdir() if p.suffix.lower() in EXTENSIONES and p.is_file()
    )


def main() -> int:
    base_dir = BENCH / "archivo_base"
    paths = listar_imgs(base_dir)
    if not paths:
        print(f"ERROR: no hay imágenes en {base_dir}")
        return 1

    print(f"Calculando pHash de {len(paths)} fotos...")
    nombres = [p.name for p in paths]
    hashes = {
        p.name: hash_perceptual_desde_imagen(abrir_rgb(p)) for p in paths
    }

    uf = UnionFind(nombres)
    for i, a in enumerate(nombres):
        for b in nombres[i + 1 :]:
            if distancia_hamming(hashes[a], hashes[b]) <= UMBRAL:
                uf.union(a, b)

    # cluster_id estable: orden por primer miembro lexicográfico
    roots: dict[str, list[str]] = {}
    for n in nombres:
        roots.setdefault(uf.find(n), []).append(n)
    for miembros in roots.values():
        miembros.sort()

    clusters_ordenados = sorted(roots.values(), key=lambda m: m[0])
    mapa: dict[str, int] = {}
    for cid, miembros in enumerate(clusters_ordenados):
        for m in miembros:
            mapa[m] = cid

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["foto", "cluster_id"])
        w.writeheader()
        for n in sorted(nombres):
            w.writerow({"foto": n, "cluster_id": mapa[n]})

    n_clusters = len(clusters_ordenados)
    multi = [c for c in clusters_ordenados if len(c) > 1]
    print("\n" + "=" * 60)
    print("DEDUP archivo_base (pHash ≤ 10)")
    print("=" * 60)
    print(f"Fotos totales:     {len(nombres)}")
    print(f"Lugares únicos:    {n_clusters} (clusters)")
    print(f"Clusters multi:    {len(multi)}")
    if multi:
        print("\nClusters con casi-duplicados:")
        for c in multi:
            cid = mapa[c[0]]
            print(f"  cluster {cid}: {', '.join(c)}")
    print(f"\nCSV: {OUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
