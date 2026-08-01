"""Carga del dataset de recapturas y agrupamiento por escena.

El agrupamiento es la parte crítica: una recaptura y su original son LA MISMA
ESCENA. Si caen en folds distintos, el modelo aprende a reconocer postes en vez
de pantallas y la métrica sale inflada. Todo split debe ser por grupo.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
BENCH = RAIZ / "bench_real"

EXTENSIONES = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".tif", ".tiff", ".bmp"}


@dataclass
class Muestra:
    """Una foto etiquetada."""

    ruta: Path
    etiqueta: int  # 1 = recaptura, 0 = original
    grupo: str     # escena; nunca se parte un grupo entre train y test
    origen: str    # carpeta de procedencia


class _UnionFind:
    def __init__(self) -> None:
        self.padre: dict[str, str] = {}

    def agregar(self, x: str) -> None:
        self.padre.setdefault(x, x)

    def find(self, x: str) -> str:
        self.agregar(x)
        while self.padre[x] != x:
            self.padre[x] = self.padre[self.padre[x]]
            x = self.padre[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.padre[rb] = ra


def _listar(carpeta: Path) -> list[Path]:
    if not carpeta.is_dir():
        return []
    return sorted(p for p in carpeta.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONES)


def construir_grupos(
    nombres: list[str],
    pares_csv: Path | None = None,
    hermanos: list[tuple[str, str]] | None = None,
) -> dict[str, str]:
    """
    nombre de archivo → id de grupo (escena).

    Une: (a) recaptura↔original de pares.csv, (b) casi-duplicados de la base
    pasados en `hermanos`. Lo no vinculado queda en su propio grupo.
    """
    uf = _UnionFind()
    for n in nombres:
        uf.agregar(n)

    if pares_csv is not None and pares_csv.exists():
        with open(pares_csv, encoding="utf-8-sig", newline="") as f:
            for fila in csv.DictReader(f):
                rec, orig = fila.get("recaptura"), fila.get("original")
                if rec and orig:
                    uf.union(rec, orig)

    for a, b in hermanos or []:
        uf.union(a, b)

    return {n: uf.find(n) for n in nombres}


def cargar_dataset(
    *,
    dirs_recapturas: list[Path] | None = None,
    dirs_originales: list[Path] | None = None,
    pares_csv: Path | None = None,
    hermanos: list[tuple[str, str]] | None = None,
) -> list[Muestra]:
    """
    Arma el dataset desde carpetas etiquetadas por su nombre.

    Por defecto usa el layout de bench_real/: recapturas/ = positivos,
    archivo_base/ + originales_nuevas/ = negativos.
    """
    dirs_recapturas = dirs_recapturas or [BENCH / "recapturas"]
    dirs_originales = dirs_originales or [BENCH / "archivo_base", BENCH / "originales_nuevas"]
    pares_csv = pares_csv if pares_csv is not None else BENCH / "pares.csv"

    rutas: list[tuple[Path, int, str]] = []
    for d in dirs_recapturas:
        rutas += [(p, 1, d.name) for p in _listar(d)]
    for d in dirs_originales:
        rutas += [(p, 0, d.name) for p in _listar(d)]

    nombres = [p.name for p, _, _ in rutas]
    grupos = construir_grupos(nombres, pares_csv=pares_csv, hermanos=hermanos)

    return [
        Muestra(ruta=p, etiqueta=y, grupo=grupos[p.name], origen=origen)
        for p, y, origen in rutas
    ]


def resumen_dataset(muestras: list[Muestra]) -> dict:
    pos = sum(1 for m in muestras if m.etiqueta == 1)
    grupos = {m.grupo for m in muestras}
    grupos_mixtos = 0
    for g in grupos:
        etiquetas = {m.etiqueta for m in muestras if m.grupo == g}
        if len(etiquetas) > 1:
            grupos_mixtos += 1
    return {
        "total": len(muestras),
        "positivos": pos,
        "negativos": len(muestras) - pos,
        "grupos": len(grupos),
        "grupos_con_ambas_clases": grupos_mixtos,
    }
