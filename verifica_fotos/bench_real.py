#!/usr/bin/env python3
"""
bench_real.py — Bench de fotos reales para Verifica Fotos.

Este script evalúa el pipeline híbrido (pHash + CLIP + FAISS) contra fotos
reales del contexto de trabajo, no sintéticas. Sirve para validar si los
umbrales calibrados con el dataset sintético generalizan bien a fotos de
campo, o si necesitan reajuste.

CÓMO USARLO
    1. Junta las fotos siguiendo la guía al final de este archivo.
    2. Estructura las carpetas así:
           bench_real/
           ├── archivo_base/         (15 originales)
           ├── recapturas/           (10 recapturas)
           └── originales_nuevas/    (5 originales genuinas nuevas)
    3. Corre:
           python bench_real.py --datos ./bench_real
    4. Revisa:
           - bench_real/resultados.csv   (fila por fila)
           - bench_real/metricas.txt     (resumen)
           - bench_real/histograma.png   (distribución de distancias)

REQUISITOS
    Debe correrse desde la raíz del proyecto (con .venv activo).
    Depende de: core/db.py, core/hasher.py, core/embedder.py,
                core/indice_vectorial.py, core/comparador.py, core/indexador.py

    Adicional (para gráficos):
        pip install matplotlib

ADAPTACIÓN A APIs REALES DEL CORE
    - db.BaseDatos(ruta) en lugar de crear_conexion/crear_schema
    - bd.obtener_foto(id) en lugar de obtener_foto_por_id
    - indexar_carpeta(carpeta, bd, idx, emb, batch_size=...)
    - Comparador(...).verificar(ruta) -> ResultadoVerificacion
    - es_match_positivo(veredicto) para conteo de matches
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from datetime import datetime
from pathlib import Path

# Fix del conflicto OpenMP torch vs faiss — antes de cualquier import de esos
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Añadir raíz del proyecto al path para poder importar los módulos core
RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))

from core.comparador import Comparador, es_match_positivo  # noqa: E402
from core.db import BaseDatos  # noqa: E402
from core.embedder import Embedder, resetear_embedder  # noqa: E402
from core.indexador import indexar_carpeta, listar_imagenes  # noqa: E402
from core.indice_vectorial import IndiceVectorial  # noqa: E402
from core.modelos import MODO_HIBRIDO  # noqa: E402


def ejecutar_bench(dir_datos: Path) -> int:
    dir_archivo = dir_datos / "archivo_base"
    dir_recap = dir_datos / "recapturas"
    dir_nuevas = dir_datos / "originales_nuevas"

    # ── Validación de estructura ────────────────────────────────
    for d, minimo in [(dir_archivo, 5), (dir_recap, 3), (dir_nuevas, 2)]:
        if not d.is_dir():
            print(f"ERROR: Falta la carpeta: {d}", file=sys.stderr)
            return 1
        n = len(listar_imagenes(d))
        if n < minimo:
            print(
                f"ERROR: {d} tiene solo {n} fotos, minimo {minimo}",
                file=sys.stderr,
            )
            return 1

    n_base = len(listar_imagenes(dir_archivo))
    n_recap = len(listar_imagenes(dir_recap))
    n_nuevas = len(listar_imagenes(dir_nuevas))

    print(f"\n{'=' * 60}")
    print("BENCH REAL — Verifica Fotos")
    print(f"{'=' * 60}")
    print(f"Archivo base:      {n_base} fotos")
    print(f"Recapturas:        {n_recap} fotos (deben dar match)")
    print(f"Originales nuevas: {n_nuevas} fotos (NO deben dar match)")
    print(f"{'=' * 60}\n")

    # ── Setup BD e índice temporal (no toca la BD de producción) ─
    dir_trabajo = dir_datos / ".bench_workdir"
    dir_trabajo.mkdir(exist_ok=True)
    ruta_db = dir_trabajo / "bench.db"
    ruta_indice = dir_trabajo / "bench.faiss"
    if ruta_db.exists():
        ruta_db.unlink()
    if ruta_indice.exists():
        ruta_indice.unlink()

    resetear_embedder()
    bd = BaseDatos(ruta_db)
    idx = IndiceVectorial(dim=512)
    emb = Embedder(dispositivo="cpu")

    # ── Indexar archivo base ────────────────────────────────────
    print("Indexando archivo base (esto carga el modelo CLIP la primera vez)...")
    t0 = datetime.now()
    stats = indexar_carpeta(
        dir_archivo,
        bd,
        idx,
        emb,
        batch_size=8,
        etiqueta="bench_real",
        ruta_indice=ruta_indice,
    )
    dt = (datetime.now() - t0).total_seconds() or 0.001
    print(
        f"OK {stats['agregadas']} fotos indexadas en {dt:.1f}s "
        f"({stats['agregadas'] / dt:.1f} fotos/s)"
    )
    idx.guardar(ruta_indice)

    comparador = Comparador(
        bd,
        idx,
        emb,
        umbral_phash=12,
        umbral_phash_amplio=18,
        umbral_coseno=0.85,
        top_k=5,
        modo=MODO_HIBRIDO,
        guardar_en_bd=False,
    )

    # ── Verificar cada foto candidata ───────────────────────────
    resultados: list[dict] = []
    for categoria, dir_categoria, esperado_match in [
        ("recaptura", dir_recap, True),
        ("original_nueva", dir_nuevas, False),
    ]:
        print(f"\nVerificando {categoria}...")
        for ruta_foto in listar_imagenes(dir_categoria):
            res = comparador.verificar(ruta_foto)
            veredicto = res.resultado
            distancia_phash = res.distancia_phash
            cos = res.similitud_coseno
            foto_match_id = res.foto_match_id

            nombre_match = ""
            if foto_match_id:
                fila = bd.obtener_foto(foto_match_id)
                if fila:
                    nombre_match = fila.nombre_archivo

            es_positivo = es_match_positivo(veredicto, modo_estricto=False)
            correcto = es_positivo == esperado_match

            resultados.append(
                {
                    "ruta": str(ruta_foto.relative_to(dir_datos)).replace("\\", "/"),
                    "categoria": categoria,
                    "esperado_match": esperado_match,
                    "veredicto": veredicto,
                    "es_positivo": es_positivo,
                    "correcto": correcto,
                    "phash": distancia_phash if distancia_phash is not None else "",
                    "cos": f"{cos:.4f}" if cos is not None else "",
                    "match_con": nombre_match,
                }
            )
            marca = "OK" if correcto else "FAIL"
            phash_str = (
                f"pHash={distancia_phash}" if distancia_phash is not None else "pHash=-"
            )
            cos_str = f"cos={cos:.3f}" if cos is not None else "cos=-"
            print(
                f"  {marca} [{veredicto:16s}] {phash_str:10s} {cos_str:10s} "
                f"{ruta_foto.name}"
            )

    # ── Métricas ────────────────────────────────────────────────
    tp = sum(1 for r in resultados if r["esperado_match"] and r["es_positivo"])
    fn = sum(1 for r in resultados if r["esperado_match"] and not r["es_positivo"])
    fp = sum(1 for r in resultados if not r["esperado_match"] and r["es_positivo"])
    tn = sum(1 for r in resultados if not r["esperado_match"] and not r["es_positivo"])

    total_positivos_esperados = tp + fn
    total_negativos_esperados = tn + fp
    total_marcados = tp + fp

    recall = tp / total_positivos_esperados if total_positivos_esperados else 0.0
    precision = tp / total_marcados if total_marcados else 0.0
    tasa_fp = fp / total_negativos_esperados if total_negativos_esperados else 0.0

    print(f"\n{'=' * 60}")
    print("METRICAS")
    print(f"{'=' * 60}")
    print(
        f"Recall recapturas:  {recall * 100:5.1f}%  "
        f"({tp}/{total_positivos_esperados})"
    )
    print(f"Precision:          {precision * 100:5.1f}%  (TP={tp}, FP={fp})")
    print(
        f"Tasa falsos pos:    {tasa_fp * 100:5.1f}%  "
        f"({fp}/{total_negativos_esperados})"
    )
    print(f"{'=' * 60}")

    print("\nEvaluacion contra criterios objetivo:")

    def check(label: str, valor: float, umbral: float, mayor_es_mejor: bool = True) -> str:
        ok = valor >= umbral if mayor_es_mejor else valor <= umbral
        simbolo = ">=" if mayor_es_mejor else "<="
        return (
            f"  {'OK' if ok else 'FAIL'} {label}: {valor * 100:.1f}% "
            f"(objetivo: {simbolo}{umbral * 100:.0f}%)"
        )

    print(check("Recall", recall, 0.85, True))
    print(check("Precision", precision, 0.90, True))
    print(check("Tasa FP", tasa_fp, 0.10, False))

    # ── Guardar CSV con resultados ──────────────────────────────
    csv_path = dir_datos / "resultados.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(resultados[0].keys()))
        w.writeheader()
        w.writerows(resultados)
    print(f"\nOK Resultados fila-por-fila:  {csv_path}")

    metricas_path = dir_datos / "metricas.txt"
    with open(metricas_path, "w", encoding="utf-8") as f:
        f.write("Bench Real — Verifica Fotos\n")
        f.write(f"Fecha: {datetime.now().isoformat()}\n\n")
        f.write(f"Archivo base:      {n_base} fotos\n")
        f.write(f"Recapturas:        {n_recap} fotos\n")
        f.write(f"Originales nuevas: {n_nuevas} fotos\n\n")
        f.write(
            f"Recall recapturas:  {recall * 100:.1f}% "
            f"({tp}/{total_positivos_esperados})\n"
        )
        f.write(f"Precision:          {precision * 100:.1f}% (TP={tp}, FP={fp})\n")
        f.write(
            f"Tasa falsos pos:    {tasa_fp * 100:.1f}% "
            f"({fp}/{total_negativos_esperados})\n"
        )
    print(f"OK Resumen metricas:          {metricas_path}")

    # ── Histograma (opcional si matplotlib está disponible) ─────
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        recap_phash = [
            int(r["phash"])
            for r in resultados
            if r["categoria"] == "recaptura" and r["phash"] != ""
        ]
        nueva_phash = [
            int(r["phash"])
            for r in resultados
            if r["categoria"] == "original_nueva" and r["phash"] != ""
        ]
        recap_cos = [
            float(r["cos"])
            for r in resultados
            if r["categoria"] == "recaptura" and r["cos"] != ""
        ]
        nueva_cos = [
            float(r["cos"])
            for r in resultados
            if r["categoria"] == "original_nueva" and r["cos"] != ""
        ]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        ax1.hist(
            [recap_phash, nueva_phash],
            bins=range(0, 40, 2),
            label=["Recaptura (debe match)", "Nueva (no match)"],
            color=["tomato", "steelblue"],
        )
        ax1.axvline(
            x=12, color="green", linestyle="--", label="Umbral pHash actual (12)"
        )
        ax1.axvline(
            x=18, color="orange", linestyle="--", label="Umbral candidatos (18)"
        )
        ax1.set_xlabel("Distancia pHash (Hamming)")
        ax1.set_ylabel("Cantidad de fotos")
        ax1.set_title("Distribucion pHash — separacion esperada")
        ax1.legend()

        ax2.hist(
            [recap_cos, nueva_cos],
            bins=[i / 20 for i in range(10, 21)],
            label=["Recaptura (debe match)", "Nueva (no match)"],
            color=["tomato", "steelblue"],
        )
        ax2.axvline(
            x=0.85, color="green", linestyle="--", label="Umbral cos actual (0.85)"
        )
        ax2.set_xlabel("Similitud coseno CLIP")
        ax2.set_ylabel("Cantidad de fotos")
        ax2.set_title("Distribucion CLIP — separacion esperada")
        ax2.legend()

        plt.tight_layout()
        hist_path = dir_datos / "histograma.png"
        plt.savefig(hist_path, dpi=100)
        print(f"OK Histograma de distribucion: {hist_path}")
    except ImportError:
        print("INFO matplotlib no instalado -> sin grafico de histograma")
        print("   Para generarlo: pip install matplotlib")

    print(f"\n{'=' * 60}")
    print("INTERPRETACION")
    print(f"{'=' * 60}")
    if recall >= 0.85 and precision >= 0.90 and tasa_fp <= 0.10:
        print("OK El pipeline generaliza bien a fotos reales.")
        print("  Los umbrales sinteticos son validos. Puedes proceder con la GUI.")
    elif recall < 0.85:
        print("WARN Recall bajo: se estan escapando recapturas reales.")
        print("  Acciones sugeridas:")
        print("   - Revisar el CSV para ver que recapturas se perdieron")
        print("   - Considerar bajar el umbral coseno de 0.85 a 0.80-0.83")
        print("   - Considerar subir el umbral pHash de candidatos de 18 a 22")
    elif tasa_fp > 0.10:
        print("WARN Muchos falsos positivos: fotos no relacionadas dan match.")
        print("  Acciones sugeridas:")
        print("   - Subir el umbral coseno de 0.85 a 0.88")
        print("   - Aumentar el margen entre 1o y 2o score CLIP")
    print(f"{'=' * 60}\n")

    bd.cerrar()
    resetear_embedder()
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--datos",
        required=True,
        help="Carpeta con archivo_base/, recapturas/ y originales_nuevas/",
    )
    args = ap.parse_args()

    dir_datos = Path(args.datos).resolve()
    if not dir_datos.exists():
        print(f"ERROR: La carpeta {dir_datos} no existe", file=sys.stderr)
        sys.exit(1)

    codigo = ejecutar_bench(dir_datos)
    sys.exit(codigo)


if __name__ == "__main__":
    main()
