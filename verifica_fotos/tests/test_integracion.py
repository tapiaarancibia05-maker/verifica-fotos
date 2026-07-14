"""
Test de integración end-to-end: dataset sintético → indexar → verificar → métricas.

Requiere torch + open_clip (descarga ViT-B/32 la primera vez).
Ejecutar:
    pytest tests/test_integracion.py -v -s
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

from core.comparador import Comparador, es_match_positivo
from core.db import BaseDatos
from core.embedder import Embedder, resetear_embedder
from core.indexador import indexar_carpeta, listar_imagenes
from core.indice_vectorial import IndiceVectorial
from core.modelos import MODO_HIBRIDO

ROOT = Path(__file__).resolve().parents[1]
DATASET_SCRIPT = Path(__file__).resolve().parent / "dataset" / "generar_dataset.py"

pytestmark = pytest.mark.integration


def _asegurarse_generador() -> None:
    if not DATASET_SCRIPT.exists():
        pytest.skip(f"No se encontró {DATASET_SCRIPT}")


def _importar_generador():
    _asegurarse_generador()
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "generar_dataset", DATASET_SCRIPT
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["generar_dataset"] = mod
    spec.loader.exec_module(mod)
    return mod


def _leer_ground_truth(csv_path: Path) -> list[dict]:
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _parse_bool(valor: str) -> bool:
    return str(valor).strip().lower() in {"1", "true", "yes", "si", "sí"}


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pytest.importorskip("torch")
    pytest.importorskip("open_clip")
    pytest.importorskip("faiss")

    salida = tmp_path_factory.mktemp("dataset_prueba")
    gen = _importar_generador()
    import random

    random.seed(42)
    # Evitar UnicodeEncodeError en consolas Windows cp1252
    import os

    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    gen.generar(salida)
    assert (salida / "archivo_base").is_dir()
    assert (salida / "ground_truth.csv").is_file()
    return salida


@pytest.fixture(scope="module")
def pipeline(dataset_dir: Path, tmp_path_factory: pytest.TempPathFactory):
    resetear_embedder()
    work = tmp_path_factory.mktemp("vf_integracion")
    bd = BaseDatos(work / "base.db")
    indice = IndiceVectorial(dim=512)
    embedder = Embedder(dispositivo="cpu")
    # Forzar carga CLIP una vez
    embedder.cargar()

    stats = indexar_carpeta(
        dataset_dir / "archivo_base",
        bd,
        indice,
        embedder,
        batch_size=8,
        etiqueta="integracion",
        ruta_indice=work / "indice.faiss",
    )
    assert stats["agregadas"] == 18, stats
    assert bd.contar_fotos() == 18

    comparador = Comparador(
        bd,
        indice,
        embedder,
        umbral_phash=12,
        umbral_phash_amplio=18,
        umbral_coseno=0.85,
        top_k=5,
        modo=MODO_HIBRIDO,
        guardar_en_bd=True,
    )
    yield {
        "bd": bd,
        "indice": indice,
        "embedder": embedder,
        "comparador": comparador,
        "dataset": dataset_dir,
    }
    bd.cerrar()
    resetear_embedder()


def test_integracion_metricas_vs_ground_truth(pipeline: dict) -> None:
    """
    Criterios:
      - recall ≥ 85% en recapturas (incl. extremas)
      - precisión ≥ 90%
      - tasa de falsos positivos ≤ 10% (sobre casos que no deben matchear)
    """
    dataset: Path = pipeline["dataset"]
    comparador: Comparador = pipeline["comparador"]

    gt = _leer_ground_truth(dataset / "ground_truth.csv")
    assert len(gt) == 23  # 8+4+6+5

    # Verificar en lote todas las rutas del ground truth
    predicciones: dict[str, bool] = {}
    detalles: list[dict] = []
    for fila in gt:
        rel = fila["ruta_relativa"].replace("\\", "/")
        ruta = dataset / rel
        assert ruta.is_file(), f"Falta foto del dataset: {ruta}"
        res = comparador.verificar(ruta)
        # Modo permisivo: incluye solo_phash/solo_cnn (recapturas agresivas)
        pred_match = es_match_positivo(res.resultado, modo_estricto=False)
        predicciones[rel] = pred_match
        detalles.append(
            {
                "ruta": rel,
                "categoria": fila["categoria"],
                "esperado": _parse_bool(fila["deberia_matchear"]),
                "predicho": pred_match,
                "veredicto": res.resultado,
                "phash": res.distancia_phash,
                "coseno": res.similitud_coseno,
                "razon": res.razon,
            }
        )

    # --- Métricas ---
    recapturas = [d for d in detalles if d["categoria"].startswith("recaptura")]
    negativos = [d for d in detalles if not d["esperado"]]
    positivos_pred = [d for d in detalles if d["predicho"]]

    tp_recap = sum(1 for d in recapturas if d["predicho"])
    recall = tp_recap / len(recapturas) if recapturas else 0.0

    tp = sum(1 for d in detalles if d["predicho"] and d["esperado"])
    fp = sum(1 for d in detalles if d["predicho"] and not d["esperado"])
    precision = tp / (tp + fp) if (tp + fp) else 1.0

    fp_neg = sum(1 for d in negativos if d["predicho"])
    tasa_fp = fp_neg / len(negativos) if negativos else 0.0

    resumen = (
        f"\n=== Integración Verifica Fotos ===\n"
        f"Recall recapturas: {recall:.1%} ({tp_recap}/{len(recapturas)})\n"
        f"Precisión:         {precision:.1%} (TP={tp}, FP={fp})\n"
        f"Tasa FP:           {tasa_fp:.1%} ({fp_neg}/{len(negativos)})\n"
    )
    for d in detalles:
        ok = "OK" if d["predicho"] == d["esperado"] else "FALLA"
        resumen += (
            f"  [{ok}] {d['categoria']:20} {d['veredicto']:16} "
            f"pHash={d['phash']} cos={d['coseno']}\n"
            f"         {d['ruta']}\n"
        )
    print(resumen)

    assert recall >= 0.85, f"Recall insuficiente: {recall:.1%}{resumen}"
    assert precision >= 0.90, f"Precisión insuficiente: {precision:.1%}{resumen}"
    assert tasa_fp <= 0.10, f"Demasiados FP: {tasa_fp:.1%}{resumen}"


def test_listar_imagenes_archivo_base(dataset_dir: Path) -> None:
    fotos = listar_imagenes(dataset_dir / "archivo_base")
    assert len(fotos) == 18
