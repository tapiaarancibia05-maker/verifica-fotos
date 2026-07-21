#!/usr/bin/env python3
"""Ranking top-5 coincidencias SIFT/ORB por recaptura (GT actual)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import cv2  # noqa: E402

from core.hasher import hash_perceptual_desde_imagen  # noqa: E402
from experimentos._util import BENCH, abrir_rgb, cargar_pares  # noqa: E402
from experimentos.exp_features_locales import (  # noqa: E402
    construir_verdaderos,
    crear_detector,
    extraer,
    listar_imgs,
    match_y_ransac,
    preprocesar_gris,
)


def main() -> int:
    cv2.setRNGSeed(42)
    pares = cargar_pares()
    mapa = {p["recaptura"]: p["original"] for p in pares}
    base_paths = listar_imgs(BENCH / "archivo_base")
    recap_paths = listar_imgs(BENCH / "recapturas")
    phash = {
        p.name: hash_perceptual_desde_imagen(abrir_rgb(p)) for p in base_paths
    }
    verdaderos = construir_verdaderos(pares, phash)

    print("PARES.csv actuales:")
    for p in pares:
        print(
            f"  {p['recaptura']} -> {p['original']} "
            f"[{p.get('confianza', '')}]"
        )

    for det_name in ("SIFT", "ORB"):
        print("\n" + "=" * 70)
        print(f"DETECTOR {det_name} — top-5 por inliers")
        print("=" * 70)
        det = crear_detector(det_name)
        cache = {}
        for p in base_paths:
            g = preprocesar_gris(p)
            cache[p.name] = extraer(det, g)

        for q in recap_paths:
            gq = preprocesar_gris(q)
            kq, dq = extraer(det, gq)
            scores = []
            for bn, (kb, db) in cache.items():
                nm, inl, ratio = match_y_ransac(dq, kq, db, kb, det_name)
                scores.append((inl, nm, ratio, bn))
            scores.sort(reverse=True)
            exp = mapa.get(q.name, "?")
            vset = verdaderos.get(q.name, set())
            top1 = scores[0]
            ok = "OK" if top1[3] in vset else "FAIL"
            print(f"\n{q.name}  esperado={exp}  top1={ok}")
            for i, (inl, nm, ratio, bn) in enumerate(scores[:5]):
                tag = ""
                if bn == exp:
                    tag = " <-- ESPERADO"
                elif bn in vset:
                    tag = " <-- HERMANO"
                print(f"  {i+1}. inl={inl:4d} matches={nm:4d}  {bn}{tag}")

            # detalle FN
            if top1[3] not in vset:
                inl_esp = next((s[0] for s in scores if s[3] == exp), 0)
                print(
                    f"  !! FN: top1={top1[3]} ({top1[0]}) vs esperado "
                    f"{exp} ({inl_esp})"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
