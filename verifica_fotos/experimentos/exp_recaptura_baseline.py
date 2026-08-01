#!/usr/bin/env python3
"""
Baseline de detección INTRÍNSECA de recaptura (sin necesitar la original).

Problema distinto al de core/comparador.py: aquí se decide con una sola imagen
si es la foto de una pantalla. Features espectrales por parche a resolución
nativa + regresión logística, validado con Leave-One-Group-Out (grupo = escena).

Incluye una AUDITORÍA DE ATAJOS: verifica si las clases se separan por
metadatos triviales (formato, dimensiones). Si se separan, cualquier métrica
del baseline es un artefacto del dataset, no evidencia de que detecte moiré.

Uso:
    python experimentos/exp_recaptura_baseline.py
    python experimentos/exp_recaptura_baseline.py --parches 24 --recalcular
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

# La consola de Windows llega en cp1252 y revienta con ≈ / ≥
for _flujo in (sys.stdout, sys.stderr):
    try:
        _flujo.reconfigure(encoding="utf-8")
    except Exception:  # pragma: no cover - depende de la terminal
        pass

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from recaptura.caracteristicas import NOMBRES_FEATURES, features_foto  # noqa: E402
from recaptura.datos import Muestra, cargar_dataset, resumen_dataset  # noqa: E402
from recaptura.modelo import (  # noqa: E402
    DetectorRecaptura,
    agregar_scores,
    auc_roc,
    metricas_en_umbral,
)

OUT_CSV = RAIZ / "experimentos" / "resultados_recaptura_baseline.csv"
OUT_MD = RAIZ / "experimentos" / "resumen_recaptura_baseline.md"
CACHE = RAIZ / "experimentos" / ".cache_recaptura.npz"

# Casi-duplicados de la base confirmados en el informe técnico (§3)
HERMANOS = [("20260720_181544.jpg", "20260720_181547.jpg")]


def auditar_atajos(muestras: list[Muestra]) -> dict:
    """
    ¿Se separan las clases por metadatos triviales?

    Si sí, el clasificador espectral puede estar aprendiendo "iPhone vertical"
    en vez de "pantalla", y la métrica no significa nada.
    """
    info: dict[int, list[tuple]] = {0: [], 1: []}
    for m in muestras:
        with Image.open(m.ruta) as im:
            info[m.etiqueta].append((im.size, im.format))

    fmt = {c: Counter(f for _s, f in v) for c, v in info.items()}
    dim = {c: Counter(s for s, _f in v) for c, v in info.items()}

    formatos_pos, formatos_neg = set(fmt[1]), set(fmt[0])
    dims_pos, dims_neg = set(dim[1]), set(dim[0])

    return {
        "formatos_pos": dict(fmt[1]),
        "formatos_neg": dict(fmt[0]),
        "dims_pos": {f"{w}x{h}": n for (w, h), n in dim[1].items()},
        "dims_neg": {f"{w}x{h}": n for (w, h), n in dim[0].items()},
        "formato_separa": not (formatos_pos & formatos_neg),
        "dimension_separa": not (dims_pos & dims_neg),
    }


def control_metadatos(muestras: list[Muestra]) -> float:
    """AUC usando SOLO ancho/alto/aspecto. Debe ser ~0.5 en un dataset sano."""
    X, y = [], []
    for m in muestras:
        with Image.open(m.ruta) as im:
            w, h = im.size
        X.append([w, h, w / max(h, 1)])
        y.append(m.etiqueta)
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    det = DetectorRecaptura(iteraciones=800).entrenar(X, y)
    return auc_roc(y, det.predecir_proba(X))


def extraer_features(
    muestras: list[Muestra], n_parches: int, recalcular: bool
) -> tuple[list[np.ndarray], float]:
    """Features por foto (lista de matrices n_parches × n_features)."""
    claves = [str(m.ruta) for m in muestras]
    if CACHE.exists() and not recalcular:
        datos = np.load(CACHE, allow_pickle=True)
        if list(datos["claves"]) == claves and int(datos["n_parches"]) == n_parches:
            print(f"Features desde cache: {CACHE.name}")
            return list(datos["features"]), 0.0

    print(f"Extrayendo features de {len(muestras)} fotos ({n_parches} parches, 256px nativo)...")
    t0 = time.perf_counter()
    feats: list[np.ndarray] = []
    for i, m in enumerate(muestras, 1):
        f = features_foto(m.ruta, n_parches=n_parches)
        feats.append(f)
        print(f"  [{i:2d}/{len(muestras)}] {m.ruta.name:32} parches={f.shape[0]}")
    dt = time.perf_counter() - t0
    print(f"Listo en {dt:.1f}s ({dt/max(len(muestras),1):.2f}s/foto)")

    np.savez_compressed(
        CACHE,
        claves=np.array(claves, dtype=object),
        features=np.array(feats, dtype=object),
        n_parches=n_parches,
    )
    return feats, dt


def cv_leave_one_group_out(
    muestras: list[Muestra], feats: list[np.ndarray], top_k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Score por foto, entrenando siempre sin su grupo (escena)."""
    grupos = sorted({m.grupo for m in muestras})
    scores = np.zeros(len(muestras), dtype=np.float64)
    y = np.array([m.etiqueta for m in muestras], dtype=int)

    for g in grupos:
        idx_test = [i for i, m in enumerate(muestras) if m.grupo == g]
        idx_train = [i for i, m in enumerate(muestras) if m.grupo != g]

        y_train = np.array([muestras[i].etiqueta for i in idx_train])
        if len(set(y_train.tolist())) < 2:
            # Sin ambas clases en train no se puede ajustar: score neutro
            for i in idx_test:
                scores[i] = 0.5
            continue

        X_tr = np.vstack([feats[i] for i in idx_train])
        y_tr = np.concatenate(
            [np.full(feats[i].shape[0], muestras[i].etiqueta) for i in idx_train]
        )
        det = DetectorRecaptura().entrenar(X_tr, y_tr, nombres_features=NOMBRES_FEATURES)
        for i in idx_test:
            scores[i] = (
                agregar_scores(det.predecir_proba(feats[i]), top_k=top_k)
                if feats[i].shape[0]
                else 0.5
            )
    return scores, y


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parches", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--recalcular", action="store_true")
    args = ap.parse_args()

    muestras = cargar_dataset(hermanos=HERMANOS)
    if not muestras:
        print("ERROR: no hay fotos en bench_real/. Revisa las carpetas.")
        return 1

    res = resumen_dataset(muestras)
    print("=" * 72)
    print("DATASET")
    print("=" * 72)
    print(
        f"  fotos={res['total']}  positivos={res['positivos']}  "
        f"negativos={res['negativos']}  grupos(escena)={res['grupos']}"
    )
    print(f"  grupos con recaptura+original juntos: {res['grupos_con_ambas_clases']}")

    print("\n" + "=" * 72)
    print("AUDITORÍA DE ATAJOS")
    print("=" * 72)
    aud = auditar_atajos(muestras)
    print(f"  formatos positivos: {aud['formatos_pos']}")
    print(f"  formatos negativos: {aud['formatos_neg']}")
    print(f"  dims positivos:     {aud['dims_pos']}")
    print(f"  dims negativos:     {aud['dims_neg']}")
    auc_ctrl = control_metadatos(muestras)
    print(f"\n  AUC usando SOLO ancho/alto/aspecto: {auc_ctrl:.3f}   (sano ≈ 0.5)")
    contaminado = aud["formato_separa"] or aud["dimension_separa"] or auc_ctrl > 0.9
    if contaminado:
        print("  >>> DATASET CONTAMINADO: las clases se separan sin mirar la imagen.")
        print("  >>> Las métricas de abajo NO miden detección de recaptura.")

    feats, _ = extraer_features(muestras, args.parches, args.recalcular)

    print("\n" + "=" * 72)
    print("VALIDACIÓN Leave-One-Group-Out (grupo = escena)")
    print("=" * 72)
    scores, y = cv_leave_one_group_out(muestras, feats, args.top_k)
    auc = auc_roc(y, scores)
    met = metricas_en_umbral(y, scores, 0.5)
    print(f"  AUC = {auc:.3f}")
    print(
        f"  @0.5 → recall={met['recall']:.1%}  precision={met['precision']:.1%}  "
        f"tasa_FP={met['tasa_fp']:.1%}  (TP={met['tp']} FP={met['fp']} "
        f"FN={met['fn']} TN={met['tn']})"
    )

    print("\n  Score por foto (ordenado):")
    orden = np.argsort(-scores)
    for i in orden:
        m = muestras[i]
        marca = "REC" if m.etiqueta == 1 else "   "
        print(f"    {scores[i]:.3f}  {marca}  {m.ruta.name:32} grupo={m.grupo[:24]}")

    # Modelo global solo para leer importancias
    X_all = np.vstack(feats)
    y_all = np.concatenate([np.full(f.shape[0], m.etiqueta) for f, m in zip(feats, muestras)])
    det_global = DetectorRecaptura().entrenar(X_all, y_all, nombres_features=NOMBRES_FEATURES)
    print("\n  Features más pesadas (modelo global, informativo):")
    for nombre, peso in det_global.importancias()[:8]:
        print(f"    {nombre:20} {peso:+.3f}")

    # ¿Qué señal física está separando? AUC de cada feature por separado,
    # a nivel foto (media de sus parches).
    print("\n" + "=" * 72)
    print("DIAGNÓSTICO: poder discriminante de cada feature por separado")
    print("=" * 72)
    por_foto = np.stack([f.mean(axis=0) for f in feats])
    aucs: list[tuple[str, float, float, float]] = []
    for j, nombre in enumerate(NOMBRES_FEATURES):
        col = por_foto[:, j]
        a = auc_roc(y, col)
        aucs.append((nombre, a, float(col[y == 1].mean()), float(col[y == 0].mean())))
    aucs.sort(key=lambda t: abs(t[1] - 0.5), reverse=True)
    print(f"  {'feature':20} {'AUC':>6}  {'media recap':>12} {'media orig':>12}")
    for nombre, a, mp, mn in aucs:
        print(f"  {nombre:20} {a:6.3f}  {mp:12.3f} {mn:12.3f}")

    auc_moire = dict((n, a) for n, a, _, _ in aucs)["fft_pico_anillo"]
    # Un AUC alto solo es evidencia de moiré si las clases NO se separan ya por
    # cámara/formato: dos pipelines de cámara distintos cambian toda la
    # estructura fina del espectro y explicarían igual de bien el resultado.
    if contaminado:
        veredicto_moire = (
            f"AUC={auc_moire:.3f}, pero **no interpretable**: positivos y negativos "
            "vienen de cámaras y formatos distintos, así que cualquier diferencia "
            "espectral se explica igual de bien por el pipeline de cámara que por "
            "la pantalla. Se necesita el set controlado para decidir."
        )
    elif abs(auc_moire - 0.5) > 0.25:
        veredicto_moire = f"AUC={auc_moire:.3f} → hay firma de moiré en las recapturas."
    else:
        veredicto_moire = (
            f"AUC={auc_moire:.3f} → sin firma de moiré; habrá que apoyarse en "
            "nitidez, gamut y banding."
        )
    print(f"\n  fft_pico_anillo: {veredicto_moire}")

    n_invertidas = sum(1 for _n, a, _mp, _mn in aucs if a < 0.15)
    if contaminado and n_invertidas:
        print(
            f"  Señal de alarma: {n_invertidas} features separan casi perfecto en "
            "sentido INVERSO. Que muchas features discriminen en ambas direcciones "
            "es típico de dos cámaras distintas, no de una pista forense sutil."
        )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["archivo", "etiqueta", "grupo", "origen", "score_logo"])
        for i, m in enumerate(muestras):
            w.writerow([m.ruta.name, m.etiqueta, m.grupo, m.origen, round(float(scores[i]), 4)])

    md = [
        "# Baseline detección de recaptura (intrínseca)\n",
        f"- Fotos: **{res['total']}** ({res['positivos']} recapturas / {res['negativos']} originales)",
        f"- Grupos (escena): **{res['grupos']}**",
        f"- Parches por foto: {args.parches} × 256px a resolución nativa",
        f"- Validación: Leave-One-Group-Out\n",
        "## Auditoría de atajos\n",
        f"- Formatos positivos: `{aud['formatos_pos']}`",
        f"- Formatos negativos: `{aud['formatos_neg']}`",
        f"- Dimensiones positivos: `{aud['dims_pos']}`",
        f"- Dimensiones negativos: `{aud['dims_neg']}`",
        f"- AUC solo con ancho/alto/aspecto: **{auc_ctrl:.3f}** (sano ≈ 0.5)",
        "",
    ]
    if contaminado:
        md += [
            "> **DATASET CONTAMINADO.** Las clases se separan por metadatos sin mirar",
            "> el contenido. Las métricas siguientes miden el atajo, no la detección",
            "> de moiré. No usar como evidencia de que el detector funciona.\n",
        ]
    md += [
        "## Resultados LOGO\n",
        f"- AUC: **{auc:.3f}**",
        f"- @0.5 → recall **{met['recall']:.1%}**, precisión **{met['precision']:.1%}**, "
        f"tasa FP **{met['tasa_fp']:.1%}**",
        "",
        "| score | clase | archivo |",
        "|---:|:--:|---|",
    ]
    for i in orden:
        md.append(
            f"| {scores[i]:.3f} | {'recaptura' if muestras[i].etiqueta else 'original'} "
            f"| `{muestras[i].ruta.name}` |"
        )
    md += ["", "## Features más pesadas (modelo global)\n", "| feature | peso |", "|---|---:|"]
    for nombre, peso in det_global.importancias()[:10]:
        md.append(f"| `{nombre}` | {peso:+.3f} |")
    md += [
        "",
        "## Poder discriminante por feature (nivel foto)\n",
        "| feature | AUC | media recapturas | media originales |",
        "|---|---:|---:|---:|",
    ]
    for nombre, a, mp, mn in aucs:
        md.append(f"| `{nombre}` | {a:.3f} | {mp:.3f} | {mn:.3f} |")
    md += ["", f"**`fft_pico_anillo`**: {veredicto_moire}", ""]

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nCSV: {OUT_CSV}")
    print(f"MD:  {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
