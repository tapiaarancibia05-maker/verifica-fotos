#!/usr/bin/env python3
"""
Auditoría de reutilización de fotos entre órdenes de trabajo.

Escenario real: una carpeta por OT, fotos con nombres genéricos. Se busca la
misma fotografía entregada en OTs distintas.

Método, en cuatro filtros encadenados:

0. **Prefiltro pHash** → descarta pares sin ninguna posibilidad. ORB es O(N²) a
   ~85 ms por par: 369 fotos son 1.6 h. El prefiltro deja ~2-14% de los pares
   sin perder ningún grupo, porque la reutilización forma camarillas y basta
   con que sobrevivan aristas suficientes para reconstruirlas.
1. **ORB + RANSAC** sobre los pares que pasan → inliers.
2. **Residuo tras alinear** con la homografía. Distingue "misma foto" de
   "mismo objeto fotografiado dos veces": el equipo de medición aparece en
   muchas OTs de forma legítima y ORB lo empareja, pero el residuo se dispara.
3. **Coherencia del overlay** GPS/fecha quemado por la app de captura.
   Contenido idéntico + ubicación o fecha incompatibles = reutilización.

El paso 3 requiere leer el overlay. Sin OCR instalado el script deja los pares
listos y marcados para revisión manual.

Uso:
    python experimentos/exp_auditoria_ots.py --raiz "ruta/a/carpeta_de_OTs"
    python experimentos/exp_auditoria_ots.py --raiz A --raiz B   # varios meses
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

for _f in (sys.stdout, sys.stderr):
    try:
        _f.reconfigure(encoding="utf-8")
    except Exception:  # pragma: no cover
        pass

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from core.hasher import distancia_hamming, hash_perceptual  # noqa: E402
from experimentos.exp_features_locales import (  # noqa: E402
    crear_detector,
    extraer,
    preprocesar_gris,
)
from recaptura.borde_pantalla import score_marco  # noqa: E402
from recaptura.meses import (  # noqa: E402
    VENTANA_DEFECTO,
    CarpetaMes,
    hay_ambiguedad_de_anio,
    seleccionar_ventana,
)
from recaptura.overlay import distancia_metros, leer_overlay  # noqa: E402

UMBRAL_INLIERS = 100      # par candidato a "misma foto"
UMBRAL_NCC = 0.60         # correlación tras alinear; decide "misma foto"
UMBRAL_RESIDUO = 25.0     # solo informativo (ver correlacion_alineada)
UMBRAL_PHASH = 26         # prefiltro; ver nota de calibración abajo

# AVISO SOBRE EL UMBRAL NCC: no separa limpio en el margen. Medido sobre mayo+
# junio: grupos de reutilización 0.61–0.93; fotos legítimas del mismo OTDR en
# distintas OTs, 0.24–0.77. Se solapan. El umbral 0.60 está puesto para NO
# perder reutilización real, a costa de arrastrar candidatos legítimos. Por eso
# la salida es una lista para confirmar, no un veredicto. La confirmación
# barata es el overlay GPS/fecha: contenido igual + metadatos incompatibles.
RATIO_LOWE = 0.75
RANSAC_REPROJ = 5.0

# Calibración del prefiltro (2026-07-31, 185 fotos / 14 OTs de mayo, 2 grupos
# de reutilización confirmados por el usuario): a nivel de GRUPO, pHash ≤ 18 ya
# los recupera ambos usando el 0.4% de las comparaciones. Se deja 26 por margen:
# en bench_real las recapturas quedaban a pHash 22–44 de su original, bastante
# más lejos que aquí, probablemente porque el downscale a ~0.4 MP del sistema de
# reportes suaviza las diferencias. Revalidar con fotos a resolución nativa
# antes de bajarlo.


class UnionFind:
    def __init__(self) -> None:
        self.padre: dict = {}

    def find(self, x):
        self.padre.setdefault(x, x)
        while self.padre[x] != x:
            self.padre[x] = self.padre[self.padre[x]]
            x = self.padre[x]
        return x

    def union(self, a, b) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.padre[rb] = ra


def _homografia(desc_a, kp_a, desc_b, kp_b):
    if desc_a is None or desc_b is None or len(desc_a) < 2 or len(desc_b) < 2:
        return None, 0
    knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc_a, desc_b, k=2)
    buenos = [m for m, n in (p for p in knn if len(p) == 2) if m.distance < RATIO_LOWE * n.distance]
    if len(buenos) < 8:
        return None, len(buenos)
    src = np.float32([kp_a[m.queryIdx].pt for m in buenos]).reshape(-1, 1, 2)
    dst = np.float32([kp_b[m.trainIdx].pt for m in buenos]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_REPROJ)
    if H is None:
        return None, len(buenos)
    return (H, int(mask.sum())), len(buenos)


def residuo_alineado(gris_a: np.ndarray, gris_b: np.ndarray, H: np.ndarray) -> float:
    """Diferencia absoluta media tras superponer A sobre B. Solo informativo."""
    warp = cv2.warpPerspective(gris_a, H, (gris_b.shape[1], gris_b.shape[0]))
    valido = (warp > 0) & (gris_b > 0)
    if not valido.any():
        return 255.0
    return float(np.abs(warp.astype(np.float32) - gris_b.astype(np.float32))[valido].mean())


def correlacion_alineada(gris_a: np.ndarray, gris_b: np.ndarray, H: np.ndarray) -> float:
    """
    Correlación cruzada normalizada tras alinear. −1..1.

    **No usar la diferencia absoluta para decidir.** Una recaptura se muestra en
    pantalla con otro brillo: en junio hubo un grupo real con un desfase de +71
    niveles, que daba residuo 72 (rechazado) pese a ser la misma foto. La NCC
    quita brillo y contraste globales antes de comparar y no se deja engañar.
    """
    warp = cv2.warpPerspective(gris_a, H, (gris_b.shape[1], gris_b.shape[0]))
    valido = (warp > 0) & (gris_b > 0)
    if not valido.any():
        return 0.0
    x = warp[valido].astype(np.float64)
    y = gris_b[valido].astype(np.float64)
    xn = (x - x.mean()) / (x.std() + 1e-9)
    yn = (y - y.mean()) / (y.std() + 1e-9)
    return float((xn * yn).mean())


def agrupar_reutilizacion(pares: list[dict]) -> dict:
    """
    Agrupa las fotos reutilizadas **entre órdenes de trabajo distintas**.

    Regla de negocio: que una foto se repita **dentro** de una misma OT es
    normal — el técnico dispara dos o tres veces el mismo elemento. Lo que no
    corresponde es que la misma foto aparezca en OTs **distintas**.

    Por eso solo los pares con `cruza_ot` entran, tanto al union-find como a la
    pertenencia al grupo. Una foto que solo empareja con compañeras de su propia
    OT nunca llega al informe, por muchos inliers que tenga.
    """
    sospechosos = [p for p in pares if p["cruza_ot"] and p["misma_foto"]]
    uf = UnionFind()
    claves = lambda p: (  # noqa: E731
        (p["ot_a"], p["foto_a"], p["origen_a"]),
        (p["ot_b"], p["foto_b"], p["origen_b"]),
    )
    for p in sospechosos:
        a, b = claves(p)
        uf.union(a, b)

    grupos: dict = defaultdict(list)
    for p in sospechosos:
        for k in claves(p):
            if k not in grupos[uf.find(k)]:
                grupos[uf.find(k)].append(k)
    return grupos


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--raiz", type=Path, action="append", default=None,
        help="carpeta con una subcarpeta por OT; repetible",
    )
    ap.add_argument(
        "--meses", type=Path, default=None,
        help="carpeta que contiene las carpetas mensuales; usa ventana móvil",
    )
    ap.add_argument(
        "--ventana", type=int, default=VENTANA_DEFECTO,
        help=f"cuántos meses auditar juntos (defecto {VENTANA_DEFECTO})",
    )
    ap.add_argument("--umbral-inliers", type=int, default=UMBRAL_INLIERS)
    ap.add_argument("--umbral-ncc", type=float, default=UMBRAL_NCC)
    ap.add_argument("--umbral-residuo", type=float, default=UMBRAL_RESIDUO)
    ap.add_argument("--umbral-phash", type=int, default=UMBRAL_PHASH)
    ap.add_argument("--sin-prefiltro", action="store_true", help="fuerza all-pairs")
    ap.add_argument("--sin-cache", action="store_true", help="ignora resultados guardados")
    ap.add_argument("--salida", type=Path, default=RAIZ / "experimentos" / "auditoria_ots")
    args = ap.parse_args()

    if not args.raiz and not args.meses:
        print("ERROR: indica --meses <carpeta padre> o --raiz <carpeta de OTs>")
        return 1

    # --- Ventana móvil de meses ---
    carpetas: list[CarpetaMes] = []
    if args.meses:
        if not args.meses.is_dir():
            print(f"ERROR: no existe {args.meses}")
            return 1
        carpetas = seleccionar_ventana(args.meses, args.ventana)
        if not carpetas:
            print(f"ERROR: ninguna carpeta con nombre de mes en {args.meses}")
            return 1
        if hay_ambiguedad_de_anio(carpetas):
            print(
                "AVISO: hay meses sin año en el nombre y la ventana cruza de "
                "diciembre a enero. Renombra a 'Enero 2027' para fijar el orden."
            )
        raices = [c.ruta for c in carpetas]
        etiquetas = {c.ruta.name: c.etiqueta for c in carpetas}
        print("Ventana auditada: " + " → ".join(c.etiqueta for c in carpetas))
        print(f"Mes más reciente: {carpetas[-1].etiqueta}")
    else:
        raices = list(args.raiz)
        etiquetas = {r.name: r.name for r in raices}

    for r in raices:
        if not r.is_dir():
            print(f"ERROR: no existe {r}")
            return 1

    cv2.setRNGSeed(42)
    fotos = [
        (d.name, p, raiz.name)
        for raiz in raices
        for d in sorted(raiz.iterdir())
        if d.is_dir()
        for p in sorted(d.rglob("*.jpg"))
    ]
    if len(fotos) < 2:
        print("ERROR: se necesitan al menos 2 fotos")
        return 1
    ots = {ot for ot, _, _ in fotos}
    total_pares = len(fotos) * (len(fotos) - 1) // 2
    print(f"{len(fotos)} fotos en {len(ots)} órdenes de trabajo, {len(raices)} origen(es)")
    print(f"Pares posibles: {total_pares}")

    # --- Paso 0: prefiltro pHash ---
    if args.sin_prefiltro:
        candidatos = [(i, j) for i in range(len(fotos)) for j in range(i + 1, len(fotos))]
    else:
        t0 = time.perf_counter()
        hashes = [hash_perceptual(p) for _ot, p, _o in fotos]
        candidatos = [
            (i, j)
            for i in range(len(fotos))
            for j in range(i + 1, len(fotos))
            if distancia_hamming(hashes[i], hashes[j]) <= args.umbral_phash
        ]
        print(
            f"Prefiltro pHash ≤ {args.umbral_phash}: {len(candidatos)} pares "
            f"({100*len(candidatos)/max(total_pares,1):.1f}%) en {time.perf_counter()-t0:.0f}s"
        )

    # Solo se necesitan descriptores de las fotos que aparecen en algún candidato
    usadas = sorted({i for par in candidatos for i in par})
    det = crear_detector("ORB")
    print(f"Extrayendo descriptores de {len(usadas)} fotos...")
    t0 = time.perf_counter()
    grises: dict[int, np.ndarray] = {}
    descs: dict[int, tuple] = {}
    for i in usadas:
        g = preprocesar_gris(fotos[i][1])
        grises[i] = g
        descs[i] = extraer(det, g)
    print(f"  {time.perf_counter()-t0:.0f}s")

    # Caché entre corridas: al agregar julio, las comparaciones junio×mayo ya se
    # hicieron el mes pasado y su resultado no cambia. Se guardan también los
    # pares sin coincidencia, que son la enorme mayoría y el grueso del costo.
    args.salida.mkdir(parents=True, exist_ok=True)
    ruta_cache = args.salida / "cache_pares.json"
    cache: dict[str, list] = {}
    if ruta_cache.exists() and not args.sin_cache:
        try:
            cache = json.loads(ruta_cache.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            cache = {}

    def clave_par(i: int, j: int) -> str:
        a = f"{fotos[i][2]}/{fotos[i][0]}/{fotos[i][1].name}"
        b = f"{fotos[j][2]}/{fotos[j][0]}/{fotos[j][1].name}"
        return "|".join(sorted((a, b)))

    print(f"Verificando {len(candidatos)} pares con ORB+RANSAC (~85 ms c/u)...")
    t1 = time.perf_counter()
    pares = []
    reusados = 0
    for n, (i, j) in enumerate(candidatos, 1):
        k = clave_par(i, j)
        if k in cache:
            inliers, corr, resid = cache[k]
            reusados += 1
            if inliers < args.umbral_inliers:
                continue
        else:
            kp_a, desc_a = descs[i]
            kp_b, desc_b = descs[j]
            res, _n = _homografia(desc_a, kp_a, desc_b, kp_b)
            if res is None:
                cache[k] = [0, 0.0, 255.0]
                continue
            H, inliers = res
            resid = residuo_alineado(grises[i], grises[j], H)
            corr = correlacion_alineada(grises[i], grises[j], H)
            cache[k] = [inliers, round(corr, 4), round(resid, 1)]
            if inliers < args.umbral_inliers:
                continue
        pares.append(
            {
                "origen_a": fotos[i][2], "ot_a": fotos[i][0], "foto_a": fotos[i][1].name,
                "origen_b": fotos[j][2], "ot_b": fotos[j][0], "foto_b": fotos[j][1].name,
                "inliers": inliers, "ncc": round(corr, 3), "residuo": round(resid, 1),
                "cruza_ot": fotos[i][0] != fotos[j][0],
                "cruza_origen": fotos[i][2] != fotos[j][2],
                "misma_foto": corr >= args.umbral_ncc,
            }
        )
        if n % 200 == 0:
            print(f"  {n}/{len(candidatos)}  ({time.perf_counter()-t1:.0f}s)")
    print(
        f"  {time.perf_counter()-t1:.0f}s | {len(pares)} pares sobre umbral"
        + (f" | {reusados} reusados de la corrida anterior" if reusados else "")
    )
    ruta_cache.write_text(json.dumps(cache), encoding="utf-8")
    if not pares:
        print("\nSin pares por encima del umbral: no se detecta reutilización.")
        return 0

    csv_pares = args.salida / "pares.csv"
    with open(csv_pares, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pares[0].keys()))
        w.writeheader()
        w.writerows(sorted(pares, key=lambda r: -r["inliers"]))

    rutas = {(ot, p.name, origen): p for ot, p, origen in fotos}
    grupos = agrupar_reutilizacion(pares)

    marcos = {k: score_marco(rutas[k])[0] for m in grupos.values() for k in m}

    # Overlays solo de las fotos agrupadas: son pocas y el OCR cuesta ~2 s cada
    # una. Es lo que convierte "estas fotos son iguales" en "estos registros no
    # pueden ser ambos correctos", así que el informe lo necesita.
    print("\nLeyendo overlay GPS/fecha de las fotos agrupadas...")
    overlays: dict = {}
    for miembros in grupos.values():
        for k in miembros:
            try:
                overlays[k] = leer_overlay(rutas[k])
            except Exception as exc:  # pragma: no cover - depende del motor OCR
                print(f"  aviso: no se pudo leer {k[1]}: {exc}")

    print("\n" + "=" * 72)
    print(f"GRUPOS DE FOTOS COMPARTIDAS ENTRE OTs: {len(grupos)}")
    print("=" * 72)
    lineas = [
        "# Auditoría de reutilización entre órdenes de trabajo\n",
        f"- Fotos: **{len(fotos)}** en **{len(ots)}** OTs",
        f"- Criterio: ORB inliers ≥ {args.umbral_inliers} y residuo ≤ {args.umbral_residuo}",
        f"- Prefiltro pHash ≤ {args.umbral_phash}"
        + (" (desactivado)" if args.sin_prefiltro else ""),
        f"- Grupos que cruzan OTs: **{len(grupos)}**\n",
    ]
    reciente = carpetas[-1].ruta.name if carpetas else None
    for i, miembros in enumerate(sorted(grupos.values(), key=lambda m: -len(m)), 1):
        ots_g = sorted({o for o, _, _ in miembros})
        origenes = sorted({o for _, _, o in miembros})
        meses_g = " + ".join(etiquetas.get(o, o) for o in origenes)

        # Densidad = fotos por OT. Reutilizar el trabajo de otra orden implica
        # copiar VARIAS fotos de esa orden (2-3 por OT). En cambio un objeto que
        # reaparece en muchas órdenes —el OTDR, un vehículo, un cartel— aporta
        # exactamente una foto por orden. Es el único indicio que separa los dos
        # casos cuando la correlación no alcanza: en junio el OTDR dio NCC 0.77,
        # por encima de un grupo de reutilización real que dio 0.69.
        densidad = len(miembros) / max(len(ots_g), 1)
        objeto_recurrente = densidad < 1.5 and len(ots_g) >= 3
        # Un grupo que toca el mes recién agregado es hallazgo nuevo; el resto
        # ya se reportó en la corrida del mes pasado.
        nuevo = reciente is not None and reciente in origenes
        marca = "  ** NUEVO **" if nuevo else ""
        if objeto_recurrente:
            marca += "  [1 foto por OT: probable objeto recurrente, no reutilización]"
        cabecera = (
            f"Grupo {i}: {len(miembros)} fotos en {len(ots_g)} OTs"
            f" ({'cruza meses: ' if len(origenes) > 1 else ''}{meses_g}){marca}"
        )
        print(f"\n  {cabecera}")
        lineas.append(f"## {cabecera}\n")
        lineas.append("| mes | OT | foto | score marco pantalla |")
        lineas.append("|---|---|---|---:|")
        for ot, nombre, origen in sorted(miembros):
            m = marcos.get((ot, nombre, origen), 0.0)
            aviso = "  <-- marco de pantalla" if m >= 0.5 else ""
            print(f"      [{etiquetas.get(origen, origen)}] {ot} / {nombre}   marco={m:.2f}{aviso}")
            lineas.append(f"| {etiquetas.get(origen, origen)} | `{ot}` | `{nombre}` | {m:.2f} |")
        lineas.append("")
    lineas += [
        "\n## Verificación pendiente\n",
        "Cada grupo debe contrastarse contra el **overlay GPS/fecha** quemado en la",
        "imagen. Contenido idéntico con ubicación o fecha incompatibles confirma la",
        "reutilización; si el overlay coincide, son tomas legítimas del mismo momento.",
        "",
    ]
    (args.salida / "resumen.md").write_text("\n".join(lineas) + "\n", encoding="utf-8")

    ruta_json = args.salida / "resultado.json"
    ruta_json.write_text(
        json.dumps(
            _volcar_resultado(
                grupos, rutas, marcos, overlays, etiquetas, carpetas,
                total_fotos=len(fotos), total_ots=len(ots),
                pares_intra=sum(1 for p in pares if not p["cruza_ot"] and p["misma_foto"]),
                por_mes={
                    etiquetas.get(raiz.name, raiz.name): {
                        "fotos": sum(1 for _o, _p, org in fotos if org == raiz.name),
                        "ots": len({o for o, _p, org in fotos if org == raiz.name}),
                    }
                    for raiz in raices
                },
            ),
            indent=2, ensure_ascii=False, default=str,
        ),
        encoding="utf-8",
    )

    print(f"\nCSV:  {csv_pares}")
    print(f"MD:   {args.salida / 'resumen.md'}")
    print(f"JSON: {ruta_json}   (entrada de generar_informe_pdf.py)")
    return 0


def _volcar_resultado(
    grupos, rutas, marcos, overlays, etiquetas, carpetas,
    *, total_fotos: int, total_ots: int, pares_intra: int, por_mes: dict,
) -> dict:
    """
    Estructura el resultado para que el informe se genere solo.

    El PDF no debe leer el Markdown ni tener cifras escritas a mano: cada vez
    que cambien los datos, el informe tiene que reflejarlos sin tocar código.
    """
    meses_info: dict[str, dict] = {}
    for c in carpetas:
        meses_info[c.ruta.name] = {"etiqueta": c.etiqueta, "orden": [c.anio, c.mes]}

    reciente = carpetas[-1].ruta.name if carpetas else None
    salida_grupos = []
    for idx, miembros in enumerate(sorted(grupos.values(), key=lambda m: -len(m)), 1):
        ots_g = sorted({o for o, _, _ in miembros})
        origenes = sorted({o for _, _, o in miembros})
        densidad = len(miembros) / max(len(ots_g), 1)

        fotos_g = []
        for ot, archivo, origen in sorted(miembros):
            ov = overlays.get((ot, archivo, origen))
            fotos_g.append({
                "ot": ot,
                "archivo": archivo,
                "mes": etiquetas.get(origen, origen),
                "ruta": str(rutas[(ot, archivo, origen)]),
                "marco_pantalla": round(marcos.get((ot, archivo, origen), 0.0), 2),
                "lat": ov.lat if ov else None,
                "lon": ov.lon if ov else None,
                "fecha": ov.fecha.isoformat() if ov and ov.fecha else None,
            })

        # Una lectura representativa por OT, para contrastar entre órdenes
        repr_ot: dict[str, dict] = {}
        for f in fotos_g:
            if f["ot"] not in repr_ot and f["lat"] is not None and f["fecha"]:
                repr_ot[f["ot"]] = f

        incompat = []
        claves = sorted(repr_ot)
        for i in range(len(claves)):
            for j in range(i + 1, len(claves)):
                a, b = repr_ot[claves[i]], repr_ot[claves[j]]
                from recaptura.overlay import Overlay
                from datetime import datetime as _dt
                oa = Overlay(lat=a["lat"], lon=a["lon"], fecha=None, texto="")
                ob = Overlay(lat=b["lat"], lon=b["lon"], fecha=None, texto="")
                metros = distancia_metros(oa, ob)
                dias = abs(
                    (_dt.fromisoformat(a["fecha"]) - _dt.fromisoformat(b["fecha"])).total_seconds()
                ) / 86400
                incompat.append({
                    "ot_a": claves[i], "ot_b": claves[j],
                    "km": round(metros / 1000, 1) if metros is not None else None,
                    "dias": round(dias, 1),
                })

        salida_grupos.append({
            "id": idx,
            "n_fotos": len(miembros),
            "n_ots": len(ots_g),
            "ots": ots_g,
            "meses": [etiquetas.get(o, o) for o in origenes],
            "cruza_meses": len(origenes) > 1,
            "nuevo": reciente is not None and reciente in origenes,
            "densidad": round(densidad, 2),
            "objeto_recurrente": densidad < 1.5 and len(ots_g) >= 3,
            "fotos": fotos_g,
            "incompatibilidades": incompat,
        })

    ots_afectadas = sorted({o for g in salida_grupos if not g["objeto_recurrente"] for o in g["ots"]})
    return {
        "generado": datetime.now().isoformat(timespec="seconds"),
        "meses": meses_info,
        "ventana": [c.etiqueta for c in carpetas],
        "total_fotos": total_fotos,
        "total_ots": total_ots,
        "por_mes": por_mes,
        "pares_intra_ot_descartados": pares_intra,
        "grupos": salida_grupos,
        "fotos_reutilizadas": sum(g["n_fotos"] for g in salida_grupos if not g["objeto_recurrente"]),
        "ots_afectadas": ots_afectadas,
    }


if __name__ == "__main__":
    raise SystemExit(main())
