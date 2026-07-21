#!/usr/bin/env python3
"""
Bloque 6 — Pipeline candidatos (CLIP/pHash) → verificador ORB.

NO modifica el default de core/comparador.py.

Uso:
    python experimentos/exp_pipeline_candidatos.py
"""

from __future__ import annotations

import csv
import os
import statistics
import sys
import time
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from core.comparador import Comparador, es_match_positivo  # noqa: E402
from core.db import BaseDatos  # noqa: E402
from core.embedder import Embedder, resetear_embedder  # noqa: E402
from core.hasher import (  # noqa: E402
    deserializar_embedding,
    distancia_hamming,
    hash_perceptual,
    hash_perceptual_desde_imagen,
)
from core.indexador import indexar_carpeta  # noqa: E402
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
)
from experimentos.exp_diagnostico_matches import match_completo  # noqa: E402
from experimentos.exp_features_locales import (  # noqa: E402
    construir_verdaderos,
    crear_detector,
    extraer,
    listar_imgs,
    match_y_ransac,
    preprocesar_gris,
)

OUT_CSV = RAIZ / "experimentos" / "resultados_pipeline.csv"
OUT_MD = RAIZ / "experimentos" / "resumen_pipeline.md"
KS = (3, 5, 10)
UMBRALES_ORB = (10, 15, 20, 25, 30)
ORB_UMBRAL_TECHO = 15


def main() -> int:
    cv2.setRNGSeed(42)
    try:
        pares = cargar_pares()
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return 1

    mapa = {p["recaptura"]: p["original"] for p in pares}
    base_paths = listar_imgs(BENCH / "archivo_base")
    recap_paths = listar_imgs(BENCH / "recapturas")
    nuevas_paths = listar_imgs(BENCH / "originales_nuevas")
    print(
        f"pares.csv OK ({len(pares)}). Base={len(base_paths)} "
        f"Recap={len(recap_paths)} Nuevas={len(nuevas_paths)}"
    )
    print("Techo Bloque 5: ORB brute-force @≥15 → 11/11 recall, FP=0 (GT corregido).")

    resetear_embedder()
    work = BENCH / ".bench_workdir"
    work.mkdir(exist_ok=True)
    ruta_db = work / "exp_pipeline.db"
    ruta_idx = work / "exp_pipeline.faiss"
    for p in (ruta_db, ruta_idx):
        if p.exists():
            p.unlink()

    bd = BaseDatos(ruta_db)
    idx = IndiceVectorial(512)
    emb = Embedder(dispositivo="cpu")
    print("Indexando archivo_base (CLIP)...")
    indexar_carpeta(
        BENCH / "archivo_base",
        bd,
        idx,
        emb,
        batch_size=8,
        etiqueta="exp_pipeline",
        ruta_indice=ruta_idx,
    )

    nombre_por_id: dict[int, str] = {}
    id_por_nombre: dict[str, int] = {}
    phash_por_nombre: dict[str, object] = {}
    emb_por_nombre: dict[str, np.ndarray] = {}
    ruta_por_nombre: dict[str, Path] = {p.name: p for p in base_paths}

    for foto in bd.listar_fotos():
        if foto.id is None:
            continue
        nombre_por_id[foto.id] = foto.nombre_archivo
        id_por_nombre[foto.nombre_archivo] = foto.id
        phash_por_nombre[foto.nombre_archivo] = foto.hash_perceptual
        emb_por_nombre[foto.nombre_archivo] = deserializar_embedding(
            foto.embedding_blob, 512
        )

    verdaderos = construir_verdaderos(pares, phash_por_nombre)

    umbral_phash = int(CONFIG_DEFAULTS[CLAVE_UMBRAL_PHASH])
    umbral_amplio = int(CONFIG_DEFAULTS[CLAVE_UMBRAL_PHASH_AMPLIO])
    umbral_coseno = float(CONFIG_DEFAULTS[CLAVE_UMBRAL_COSENO])
    top_k_default = int(CONFIG_DEFAULTS[CLAVE_TOP_K_CANDIDATOS])

    comp = Comparador(
        bd,
        idx,
        emb,
        umbral_phash=umbral_phash,
        umbral_phash_amplio=umbral_amplio,
        umbral_coseno=umbral_coseno,
        top_k=max(top_k_default, 10),
        modo=MODO_HIBRIDO,
        guardar_en_bd=False,
    )

    # --- Cache ORB descriptores base ---
    print("Cache ORB descriptores base...")
    det_orb = crear_detector("ORB")
    cache_orb: dict[str, tuple] = {}
    gris_base: dict[str, np.ndarray] = {}
    t_cache0 = time.perf_counter()
    for p in base_paths:
        g = preprocesar_gris(p)
        gris_base[p.name] = g
        cache_orb[p.name] = extraer(det_orb, g)
    print(f"  cache ORB en {time.perf_counter() - t_cache0:.1f}s")

    def orb_inliers(gris_q, kp_q, desc_q, bname: str, sanos: bool) -> int:
        kp_b, desc_b = cache_orb[bname]
        if sanos:
            res = _match_orb_sanos(gris_q, kp_q, desc_q, gris_base[bname], kp_b, desc_b)
            return res
        nm, inl, _ = match_y_ransac(desc_q, kp_q, desc_b, kp_b, "ORB")
        return inl

    def clip_topk(ruta: Path, k: int) -> list[tuple[str, float]]:
        """Retorna [(nombre, coseno), ...] ordenado desc."""
        vec = emb.encode_desde_ruta(ruta)
        hits = idx.buscar(vec, top_k=k)
        out = []
        for foto_id, sim in hits:
            nom = nombre_por_id.get(foto_id)
            if nom:
                out.append((nom, float(sim)))
        return out

    def phash_amplio(ruta: Path) -> list[str]:
        ph = hash_perceptual(ruta)
        cands = bd.candidatos_por_phash(ph, umbral_hamming=umbral_amplio, top_k=None)
        return [f.nombre_archivo for f, _ in cands]

    def union_cands(clip_list: list[tuple[str, float]], ph_list: list[str]) -> list[str]:
        seen = set()
        out: list[str] = []
        for n, _ in clip_list:
            if n not in seen:
                seen.add(n)
                out.append(n)
        for n in ph_list:
            if n not in seen:
                seen.add(n)
                out.append(n)
        return out

    def es_verdadero(consulta: str, match: str | None) -> bool:
        if not match:
            return False
        return match in verdaderos.get(consulta, set())

    filas: list[dict] = []
    coberturas: dict[int, list[bool]] = {k: [] for k in KS}
    coberturas_union: dict[int, list[bool]] = {k: [] for k in KS}

    # Tiempos
    tiempos_clip: list[float] = []
    tiempos_orb_k: dict[tuple[str, int], list[float]] = {}
    tiempos_brute: list[float] = []

    # Precompute ORB brute scores for all queries (techo + reuso)
    print("\n=== (b) ORB brute-force techo ===")
    brute_scores: dict[str, list[tuple[int, str]]] = {}
    for tipo, paths in (
        ("recaptura", recap_paths),
        ("original_nueva", nuevas_paths),
    ):
        for q in paths:
            t0 = time.perf_counter()
            gq = preprocesar_gris(q)
            kq, dq = extraer(det_orb, gq)
            scores = []
            for bname in cache_orb:
                inl = orb_inliers(gq, kq, dq, bname, sanos=False)
                scores.append((inl, bname))
            scores.sort(reverse=True)
            brute_scores[q.name] = scores
            dt = time.perf_counter() - t0
            tiempos_brute.append(dt)
            top_inl, top_b = scores[0]
            print(
                f"  [{tipo}] {q.name}: top1={top_b} inl={top_inl} "
                f"({dt*1000:.0f} ms)"
            )

    # (a) CLIP solo — Comparador actual
    print("\n=== (a) CLIP/Comparador actual ===")
    for tipo, paths, esperado_pos in (
        ("recaptura", recap_paths, True),
        ("original_nueva", nuevas_paths, False),
    ):
        for q in paths:
            t0 = time.perf_counter()
            res = comp.verificar(q)
            dt = time.perf_counter() - t0
            tiempos_clip.append(dt)
            top1 = None
            if res.coincidencias:
                fid = res.coincidencias[0].foto_id
                top1 = nombre_por_id.get(fid)
            pos = es_match_positivo(res.resultado)
            acierto = es_verdadero(q.name, top1) if tipo == "recaptura" else False
            filas.append(
                {
                    "config": "a_clip_solo",
                    "k": "",
                    "umbral_orb": "",
                    "consulta": q.name,
                    "tipo": tipo,
                    "top1": top1 or "",
                    "inliers": "",
                    "veredicto_pos": pos,
                    "acierto_hermano": acierto if tipo == "recaptura" else "",
                    "cobertura_topk": "",
                    "n_candidatos": "",
                    "ms": round(dt * 1000, 1),
                    "esperado": mapa.get(q.name, ""),
                }
            )
            print(
                f"  [{tipo}] {q.name}: {res.resultado} top1={top1} "
                f"pos={pos} ({dt*1000:.0f} ms)"
            )

    # Pipeline c/d
    print("\n=== (c/d) CLIP top-k [∪ pHash] → ORB ===")
    for usar_union in (False, True):
        tag = "d_clip_phash_orb" if usar_union else "c_clip_orb"
        for k in KS:
            for q in list(recap_paths) + list(nuevas_paths):
                tipo = "recaptura" if q in recap_paths else "original_nueva"
                t0 = time.perf_counter()
                clip_list = clip_topk(q, k)
                ph_list = phash_amplio(q) if usar_union else []
                cands = (
                    union_cands(clip_list, ph_list) if usar_union else [n for n, _ in clip_list]
                )
                t_cand = time.perf_counter() - t0

                gq = preprocesar_gris(q)
                kq, dq = extraer(det_orb, gq)
                t1 = time.perf_counter()
                scores = []
                for bname in cands:
                    if bname not in cache_orb:
                        continue
                    inl = orb_inliers(gq, kq, dq, bname, sanos=False)
                    scores.append((inl, bname))
                scores.sort(reverse=True)
                t_orb = time.perf_counter() - t1
                key_t = (tag, k)
                tiempos_orb_k.setdefault(key_t, []).append(t_cand + t_orb)

                vset = verdaderos.get(q.name, set())
                cob = any(c in vset for c in cands) if tipo == "recaptura" else False
                if tipo == "recaptura":
                    if usar_union:
                        coberturas_union[k].append(cob)
                    else:
                        coberturas[k].append(cob)

                for u in UMBRALES_ORB:
                    elegibles = [(inl, bn) for inl, bn in scores if inl >= u]
                    if elegibles:
                        top_inl, top_b = elegibles[0]
                        pos = True
                    else:
                        top_inl, top_b = 0, ""
                        pos = False

                    acierto = False
                    if tipo == "recaptura" and pos:
                        acierto = es_verdadero(q.name, top_b)

                    filas.append(
                        {
                            "config": tag,
                            "k": k,
                            "umbral_orb": u,
                            "consulta": q.name,
                            "tipo": tipo,
                            "top1": top_b,
                            "inliers": top_inl,
                            "veredicto_pos": pos,
                            "acierto_hermano": (
                                acierto if tipo == "recaptura" else ""
                            ),
                            "cobertura_topk": cob if tipo == "recaptura" else "",
                            "n_candidatos": len(cands),
                            "ms": round((t_cand + t_orb) * 1000, 1),
                            "esperado": mapa.get(q.name, ""),
                            "candidatos": "|".join(cands),
                        }
                    )

            print(f"  {tag} k={k}: cobertura listo")

    # Brute force rows for curve
    for q in list(recap_paths) + list(nuevas_paths):
        tipo = "recaptura" if q in recap_paths else "original_nueva"
        scores = brute_scores[q.name]
        for u in UMBRALES_ORB:
            elegibles = [(inl, bn) for inl, bn in scores if inl >= u]
            if elegibles:
                top_inl, top_b = elegibles[0]
                pos = True
            else:
                top_inl, top_b = 0, ""
                pos = False
            acierto = (
                es_verdadero(q.name, top_b) if (tipo == "recaptura" and pos) else False
            )
            filas.append(
                {
                    "config": "b_orb_brute",
                    "k": "all",
                    "umbral_orb": u,
                    "consulta": q.name,
                    "tipo": tipo,
                    "top1": top_b,
                    "inliers": top_inl,
                    "veredicto_pos": pos,
                    "acierto_hermano": acierto if tipo == "recaptura" else "",
                    "cobertura_topk": True if tipo == "recaptura" else "",
                    "n_candidatos": len(base_paths),
                    "ms": "",
                    "esperado": mapa.get(q.name, ""),
                    "candidatos": "",
                }
            )

    # Write CSV
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for f in filas for k in f.keys()})
    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(filas)

    # --- Métricas ---
    def metricas(config: str, k, umbral) -> dict:
        recaps = [
            r
            for r in filas
            if r["config"] == config
            and r["tipo"] == "recaptura"
            and str(r["k"]) == str(k)
            and str(r["umbral_orb"]) == str(umbral)
        ]
        nuevas = [
            r
            for r in filas
            if r["config"] == config
            and r["tipo"] == "original_nueva"
            and str(r["k"]) == str(k)
            and str(r["umbral_orb"]) == str(umbral)
        ]
        # clip solo: k/umbral vacíos
        if config == "a_clip_solo":
            recaps = [r for r in filas if r["config"] == config and r["tipo"] == "recaptura"]
            nuevas = [
                r for r in filas if r["config"] == config and r["tipo"] == "original_nueva"
            ]
        tp = sum(1 for r in recaps if r["veredicto_pos"] and r["acierto_hermano"])
        # también contar pos con acierto
        fp = sum(1 for r in nuevas if r["veredicto_pos"])
        fn = len(recaps) - tp
        recall = tp / len(recaps) if recaps else 0.0
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        tasa_fp = fp / len(nuevas) if nuevas else 0.0
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "n_recap": len(recaps),
            "n_nuevas": len(nuevas),
            "recall": recall,
            "precision": prec,
            "tasa_fp": tasa_fp,
        }

    md: list[str] = []
    md.append("# Resumen pipeline candidatos → ORB (Bloque 6)\n")
    md.append(
        f"- Base={len(base_paths)} Recap={len(recap_paths)} Nuevas={len(nuevas_paths)}\n"
    )

    print("\n" + "=" * 70)
    print("COBERTURA TOP-K (original o hermano en candidatos)")
    print("=" * 70)
    md.append("## 1. Cobertura de candidatos\n")
    md.append("| k | CLIP only | CLIP ∪ pHash amplio |")
    md.append("|---:|---:|---:|")
    for k in KS:
        c = sum(coberturas[k]) / len(coberturas[k]) if coberturas[k] else 0
        u = (
            sum(coberturas_union[k]) / len(coberturas_union[k])
            if coberturas_union[k]
            else 0
        )
        print(f"  k={k}: CLIP {c*100:.1f}%  CLIP∪pHash {u*100:.1f}%")
        md.append(f"| {k} | {c*100:.1f}% | {u*100:.1f}% |")
    md.append("")

    # Fallos de cobertura
    md.append("### Recapturas fuera del top-k CLIP\n")
    print("\nFallos cobertura CLIP:")
    hay_fallo_cob = False
    for k in KS:
        for q in recap_paths:
            clip_list = clip_topk(q, k)
            cands = [n for n, _ in clip_list]
            vset = verdaderos.get(q.name, set())
            if not any(c in vset for c in cands):
                hay_fallo_cob = True
                print(f"  k={k} {q.name}: esperado={mapa[q.name]} topk={cands}")
                md.append(
                    f"- k={k} `{q.name}` esperado=`{mapa[q.name]}` "
                    f"topk={cands}"
                )
    if not hay_fallo_cob:
        print("  (ninguno)")
        md.append("- (ninguno — cobertura 100% en k=3/5/10)\n")
    else:
        md.append("")

    print("\n" + "=" * 70)
    print("TABLA RECALL / FP")
    print("=" * 70)
    md.append("## 2. Recall / FP\n")

    # (a)
    ma = metricas("a_clip_solo", "", "")
    print(
        f"(a) CLIP solo: recall={ma['recall']*100:.1f}% "
        f"FP={ma['tasa_fp']*100:.1f}% TP={ma['tp']}/{ma['n_recap']} "
        f"FP={ma['fp']}/{ma['n_nuevas']}"
    )
    md.append(
        f"- **(a) CLIP solo:** recall {ma['recall']*100:.1f}% "
        f"FP {ma['tasa_fp']*100:.1f}% "
        f"(TP={ma['tp']}/{ma['n_recap']} FP={ma['fp']}/{ma['n_nuevas']})\n"
    )

    md.append("### (b) ORB brute-force\n")
    md.append("| umbral | recall | FP | detalle |")
    md.append("|---:|---:|---:|---|")
    print("\n(b) ORB brute:")
    for u in UMBRALES_ORB:
        m = metricas("b_orb_brute", "all", u)
        det = f"TP={m['tp']}/{m['n_recap']} FP={m['fp']}/{m['n_nuevas']}"
        print(f"  u={u}: recall={m['recall']*100:.1f}% FP={m['tasa_fp']*100:.1f}% {det}")
        md.append(
            f"| {u} | {m['recall']*100:.1f}% | {m['tasa_fp']*100:.1f}% | {det} |"
        )
    md.append("")

    mejor = None  # (recall, -fp, -k, config, k, u)
    for tag, label in (
        ("c_clip_orb", "(c) CLIP→ORB"),
        ("d_clip_phash_orb", "(d) CLIP∪pHash→ORB"),
    ):
        print(f"\n{label}:")
        md.append(f"### {label}\n")
        md.append("| k | umbral | recall | FP | detalle |")
        md.append("|---:|---:|---:|---:|---|")
        for k in KS:
            for u in UMBRALES_ORB:
                m = metricas(tag, k, u)
                det = f"TP={m['tp']}/{m['n_recap']} FP={m['fp']}/{m['n_nuevas']}"
                print(
                    f"  k={k} u={u}: recall={m['recall']*100:.1f}% "
                    f"FP={m['tasa_fp']*100:.1f}% {det}"
                )
                md.append(
                    f"| {k} | {u} | {m['recall']*100:.1f}% | "
                    f"{m['tasa_fp']*100:.1f}% | {det} |"
                )
                key = (m["recall"], -m["fp"], -k, 1 if tag.startswith("c") else 0, tag, k, u)
                if mejor is None or key > mejor[0]:
                    # prefer FP=0 first
                    score = (1 if m["fp"] == 0 else 0, m["recall"], -k, tag, k, u, m)
                    if mejor is None or score[:3] > mejor[0][:3]:
                        mejor = (score[:3], tag, k, u, m)
                    elif score[:3] == mejor[0][:3] and tag.startswith("c"):
                        mejor = (score[:3], tag, k, u, m)
        md.append("")

    # Fallos pipeline en mejor config
    print("\n" + "=" * 70)
    print("TIEMPOS")
    print("=" * 70)
    med_clip = statistics.median(tiempos_clip) * 1000 if tiempos_clip else 0
    med_brute = statistics.median(tiempos_brute) * 1000 if tiempos_brute else 0
    print(f"CLIP/Comparador mediana: {med_clip:.0f} ms/foto")
    print(f"ORB brute mediana:       {med_brute:.0f} ms/foto")
    md.append("## 5. Tiempos (mediana)\n")
    md.append(f"- CLIP/Comparador: **{med_clip:.0f} ms**/foto")
    md.append(f"- ORB brute-force: **{med_brute:.0f} ms**/foto")
    for (tag, k), ts in sorted(tiempos_orb_k.items()):
        med = statistics.median(ts) * 1000
        print(f"{tag} k={k}: {med:.0f} ms/foto")
        md.append(f"- {tag} k={k}: **{med:.0f} ms**/foto")
    md.append("")

    print("\n" + "=" * 70)
    print("VEREDICTO")
    print("=" * 70)
    md.append("## 6. Veredicto\n")
    if mejor:
        _, tag, k, u, m = mejor
        ok = m["recall"] >= 0.90 and m["fp"] == 0
        msg = (
            f"Mejor config (prioriza FP=0, luego recall, k pequeño): "
            f"**{tag} k={k} umbral={u}** → recall {m['recall']*100:.1f}% "
            f"({m['tp']}/{m['n_recap']}), FP={m['fp']}/{m['n_nuevas']}. "
            f"Criterio ≥90% y FP=0: {'SÍ' if ok else 'NO'}."
        )
        print(msg.replace("**", ""))
        md.append(msg + "\n")
        if ok:
            md.append(
                "**Lectura:** integrar a `core/` en el siguiente bloque: "
                "candidatos CLIP (k≈{}) → verificador ORB (inliers≥{}). "
                "Flag off por defecto hasta exponer en Config.\n".format(k, u)
            )
        else:
            md.append(
                "**Lectura:** no integrar aún; revisar fallos de cobertura/verificador.\n"
            )

    # FN detail for recommended
    if mejor:
        _, tag, k, u, m = mejor
        md.append("## 3–4. Fallos (mejor config)\n")
        print("\nFallos mejor config:")
        for r in filas:
            if (
                r["config"] == tag
                and str(r["k"]) == str(k)
                and str(r["umbral_orb"]) == str(u)
                and r["tipo"] == "recaptura"
            ):
                if not (r["veredicto_pos"] and r["acierto_hermano"]):
                    print(
                        f"  FN {r['consulta']}: top={r['top1']} inl={r['inliers']} "
                        f"cob={r['cobertura_topk']} esp={r['esperado']} "
                        f"cands={r.get('candidatos','')}"
                    )
                    md.append(
                        f"- FN `{r['consulta']}` top=`{r['top1']}` "
                        f"inl={r['inliers']} cob={r['cobertura_topk']} "
                        f"esp=`{r['esperado']}` cands=`{r.get('candidatos','')}`"
                    )
        fps = [
            r
            for r in filas
            if r["config"] == tag
            and str(r["k"]) == str(k)
            and str(r["umbral_orb"]) == str(u)
            and r["tipo"] == "original_nueva"
            and r["veredicto_pos"]
        ]
        for r in fps:
            print(f"  FP {r['consulta']}: top={r['top1']} inl={r['inliers']}")
            md.append(
                f"- FP `{r['consulta']}` top=`{r['top1']}` inl={r['inliers']}"
            )
        if m["tp"] == m["n_recap"] and m["fp"] == 0:
            md.append("- (sin FN ni FP)\n")

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"\nCSV: {OUT_CSV}")
    print(f"MD:  {OUT_MD}")
    bd.cerrar()
    resetear_embedder()
    return 0


def _match_orb_sanos(gris_q, kp_q, desc_q, gris_b, kp_b, desc_b) -> int:
    """Inliers ORB con filtro anti-degeneración; 0 si degenera."""
    from experimentos.exp_diagnostico_matches import AREA_MIN_FRAC, DET_MIN, DET_MAX
    from experimentos.exp_features_locales import MIN_MATCHES_HOMO, RATIO_LOWE, RANSAC_REPROJ

    if desc_q is None or desc_b is None or len(desc_q) < 2 or len(desc_b) < 2:
        return 0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    try:
        knn = bf.knnMatch(desc_q, desc_b, k=2)
    except cv2.error:
        return 0
    buenos = []
    for par in knn:
        if len(par) < 2:
            continue
        m, n = par
        if m.distance < RATIO_LOWE * n.distance:
            buenos.append(m)
    if len(buenos) < MIN_MATCHES_HOMO:
        return 0
    src = np.float32([kp_q[m.queryIdx].pt for m in buenos]).reshape(-1, 1, 2)
    dst = np.float32([kp_b[m.trainIdx].pt for m in buenos]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_REPROJ)
    if H is None or mask is None:
        return 0
    mask_flat = mask.ravel().astype(bool)
    inliers = int(mask_flat.sum())
    pts_q = src.reshape(-1, 2)[mask_flat]
    pts_b = dst.reshape(-1, 2)[mask_flat]
    hq, wq = gris_q.shape[:2]
    hb, wb = gris_b.shape[:2]

    def frac(pts, area):
        if len(pts) < 2:
            return 0.0
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        return float(max(x1 - x0, 1) * max(y1 - y0, 1) / area)

    fq = frac(pts_q, float(hq * wq))
    fb = frac(pts_b, float(hb * wb))
    det = float(np.linalg.det(H[:2, :2]))
    if fq < AREA_MIN_FRAC or fb < AREA_MIN_FRAC:
        return 0
    if det <= 0 or det < DET_MIN or det > DET_MAX:
        return 0
    return inliers


if __name__ == "__main__":
    raise SystemExit(main())
