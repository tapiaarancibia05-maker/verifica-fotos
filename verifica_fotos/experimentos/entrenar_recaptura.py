#!/usr/bin/env python3
"""
Entrena la red que detecta recapturas mirando una sola imagen.

Estructura de datos esperada (ver PROTOCOLO_CAPTURA_RECAPTURAS.md):

    dataset/
    ├── positivos/<celular>_<pantalla>/    # recapturas, BAJADAS DE TOA
    └── negativos/<celular>/               # fotos genuinas, bajadas de TOA

El nombre de la subcarpeta identifica la **condición** (cámara + pantalla) y se
usa para dejar combinaciones completas fuera del entrenamiento: es la única
forma de saber si el detector generaliza a hardware que no vio.

Uso:
    python experimentos/entrenar_recaptura.py --datos ruta/al/dataset
    python experimentos/entrenar_recaptura.py --datos ... --sin-congelar --epocas 20
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

for _f in (sys.stdout, sys.stderr):
    try:
        _f.reconfigure(encoding="utf-8")
    except Exception:  # pragma: no cover
        pass

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from recaptura.datos import EXTENSIONES, construir_grupos  # noqa: E402
from recaptura.modelo import auc_roc, metricas_en_umbral  # noqa: E402
from recaptura.red import (  # noqa: E402
    BACKBONES,
    Config,
    aumentar,
    crear_modelo,
    guardar,
    normalizar,
    preparar_imagen,
)

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # pragma: no cover
    pass


def listar(carpeta: Path) -> list[tuple[Path, str]]:
    """(ruta, condición) de cada imagen bajo `carpeta`/<condición>/."""
    salida: list[tuple[Path, str]] = []
    if not carpeta.is_dir():
        return salida
    for sub in sorted(carpeta.iterdir()):
        if sub.is_dir():
            for p in sorted(sub.rglob("*")):
                if p.is_file() and p.suffix.lower() in EXTENSIONES:
                    salida.append((p, sub.name))
        elif sub.is_file() and sub.suffix.lower() in EXTENSIONES:
            salida.append((sub, "(sin_condicion)"))
    return salida


def cargar_muestras(raiz: Path) -> list[dict]:
    muestras = []
    for etiqueta, sub in ((1, "positivos"), (0, "negativos")):
        for ruta, condicion in listar(raiz / sub):
            muestras.append({
                "ruta": ruta, "etiqueta": etiqueta,
                "condicion": condicion, "nombre": ruta.name,
            })
    if not muestras:
        return muestras
    grupos = construir_grupos([m["nombre"] for m in muestras], pares_csv=raiz / "pares.csv")
    for m in muestras:
        m["grupo"] = grupos[m["nombre"]]
    return muestras


def auditar_atajos(muestras: list[dict]) -> dict:
    """¿Se separan las clases sin mirar el contenido? Ver exp_recaptura_baseline."""
    info = {0: [], 1: []}
    for m in muestras:
        with Image.open(m["ruta"]) as im:
            info[m["etiqueta"]].append((im.size, im.format))
    fmt = {c: {f for _s, f in v} for c, v in info.items()}
    dim = {c: {s for s, _f in v} for c, v in info.items()}
    return {
        "formato_separa": not (fmt[1] & fmt[0]) and bool(fmt[1]) and bool(fmt[0]),
        "dimension_separa": not (dim[1] & dim[0]) and bool(dim[1]) and bool(dim[0]),
        "formatos": {c: sorted(map(str, v)) for c, v in fmt.items()},
        "dims": {c: sorted(f"{w}x{h}" for w, h in v) for c, v in dim.items()},
    }


def particionar(muestras: list[dict], condicion_fuera: str | None, semilla: int):
    """
    Separa validación dejando fuera una condición completa si se pide.

    Sin `condicion_fuera` se parte por **grupo de escena**: una recaptura y su
    original son la misma escena, y si caen en lados distintos el modelo
    memoriza postes en vez de aprender a reconocer pantallas.
    """
    if condicion_fuera:
        entrena = [m for m in muestras if m["condicion"] != condicion_fuera]
        valida = [m for m in muestras if m["condicion"] == condicion_fuera]
        # La validación necesita ambas clases; se completa con negativos
        if not any(m["etiqueta"] == 0 for m in valida):
            rng = np.random.default_rng(semilla)
            negs = [m for m in entrena if m["etiqueta"] == 0]
            rng.shuffle(negs)
            corte = max(1, len(negs) // 5)
            valida += negs[:corte]
            entrena = [m for m in entrena if m not in negs[:corte]]
        return entrena, valida

    rng = np.random.default_rng(semilla)
    grupos = sorted({m["grupo"] for m in muestras})
    rng.shuffle(grupos)
    corte = max(1, int(len(grupos) * 0.25))
    fuera = set(grupos[:corte])
    return (
        [m for m in muestras if m["grupo"] not in fuera],
        [m for m in muestras if m["grupo"] in fuera],
    )


def _lote(muestras, indices, config, rng, entrenando: bool):
    import torch

    tensores = []
    for i in indices:
        with Image.open(muestras[i]["ruta"]) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        arr = preparar_imagen(arr, config.lado)
        if entrenando:
            arr = aumentar(arr, rng, config.jitter)
        tensores.append(normalizar(arr))
    x = torch.stack(tensores)
    y = torch.tensor([float(muestras[i]["etiqueta"]) for i in indices])
    return x, y


def evaluar(modelo, muestras, config) -> tuple[np.ndarray, np.ndarray]:
    import torch

    modelo.eval()
    scores = []
    with torch.no_grad():
        for ini in range(0, len(muestras), config.batch):
            idx = list(range(ini, min(ini + config.batch, len(muestras))))
            x, _ = _lote(muestras, idx, config, None, entrenando=False)
            scores.append(torch.sigmoid(modelo(x)).numpy())
    return np.concatenate(scores), np.array([m["etiqueta"] for m in muestras])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datos", required=True, type=Path)
    ap.add_argument("--backbone", default="mobilenet_v3_small", choices=BACKBONES)
    ap.add_argument("--epocas", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lado", type=int, default=320)
    ap.add_argument("--sin-congelar", action="store_true",
                    help="ajuste fino del backbone (fase 2); necesita más datos")
    ap.add_argument("--dejar-fuera", default=None,
                    help="condición (subcarpeta) a excluir del entrenamiento")
    ap.add_argument("--salida", type=Path, default=RAIZ / "experimentos" / "modelo_recaptura")
    args = ap.parse_args()

    import torch

    config = Config(
        backbone=args.backbone, congelado=not args.sin_congelar,
        lado=args.lado, epocas=args.epocas, batch=args.batch,
    )
    torch.manual_seed(config.semilla)
    rng = np.random.default_rng(config.semilla)

    muestras = cargar_muestras(args.datos)
    if len(muestras) < 8:
        print(f"ERROR: solo {len(muestras)} imágenes en {args.datos}.")
        print("Estructura esperada: <datos>/positivos/<condicion>/ y <datos>/negativos/<condicion>/")
        return 1
    n_pos = sum(m["etiqueta"] for m in muestras)
    if n_pos == 0 or n_pos == len(muestras):
        print("ERROR: hacen falta ejemplos de ambas clases.")
        return 1

    print(f"{len(muestras)} imágenes | positivos={n_pos} negativos={len(muestras)-n_pos}")
    print(f"condiciones: {dict(Counter(m['condicion'] for m in muestras))}")

    print("\n--- Auditoría de atajos ---")
    aud = auditar_atajos(muestras)
    print(f"  formatos: {aud['formatos']}")
    print(f"  dimensiones: {aud['dims']}")
    contaminado = aud["formato_separa"] or aud["dimension_separa"]
    if contaminado:
        print("  >>> DATASET CONTAMINADO: las clases se separan sin mirar la imagen.")
        print("  >>> Los positivos deben pasar por TOA igual que los negativos.")
        print("  >>> Las métricas de abajo NO miden detección de recaptura.")

    entrena, valida = particionar(muestras, args.dejar_fuera, config.semilla)
    print(f"\nentrenamiento={len(entrena)}  validación={len(valida)}"
          + (f"  (dejando fuera: {args.dejar_fuera})" if args.dejar_fuera else "  (split por escena)"))
    if not valida or len({m["etiqueta"] for m in valida}) < 2:
        print("ERROR: la validación quedó sin ambas clases. Usa --dejar-fuera o agrega datos.")
        return 1

    modelo = crear_modelo(config)
    entrenables = [p for p in modelo.parameters() if p.requires_grad]
    print(f"parámetros entrenables: {sum(p.numel() for p in entrenables)/1e6:.2f} M "
          f"({'cabeza sola' if config.congelado else 'backbone + cabeza'})")

    grupos_opt = [{"params": modelo.cabeza.parameters(), "lr": config.lr}]
    if not config.congelado:
        grupos_opt.append({"params": modelo.backbone.parameters(), "lr": config.lr_backbone})
    opt = torch.optim.AdamW(grupos_opt, weight_decay=config.peso_decay)

    n_p = sum(m["etiqueta"] for m in entrena)
    n_n = len(entrena) - n_p
    pos_weight = torch.tensor([max(n_n, 1) / max(n_p, 1)])
    perdida_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    print(f"\n--- Entrenamiento ({config.epocas} épocas) ---")
    historial = []
    t0 = time.perf_counter()
    for epoca in range(1, config.epocas + 1):
        modelo.train()
        if config.congelado:
            modelo.backbone.eval()      # congela también las BatchNorm
        orden = rng.permutation(len(entrena))
        total = 0.0
        for ini in range(0, len(orden), config.batch):
            idx = orden[ini : ini + config.batch].tolist()
            x, y = _lote(entrena, idx, config, rng, entrenando=True)
            opt.zero_grad()
            perdida = perdida_fn(modelo(x), y)
            perdida.backward()
            opt.step()
            total += float(perdida) * len(idx)

        sc, yv = evaluar(modelo, valida, config)
        auc = auc_roc(yv, sc)
        historial.append({"epoca": epoca, "perdida": total / len(entrena), "auc_val": auc})
        print(f"  época {epoca:2d}  pérdida={total/len(entrena):.4f}  AUC_val={auc:.3f}")
    dt = time.perf_counter() - t0

    sc, yv = evaluar(modelo, valida, config)
    auc = auc_roc(yv, sc)
    met = metricas_en_umbral(yv, sc, 0.5)
    print(f"\n--- Resultado ({dt/60:.1f} min) ---")
    print(f"  AUC validación: {auc:.3f}")
    print(f"  @0.5 → recall={met['recall']:.1%} precisión={met['precision']:.1%} "
          f"tasa_FP={met['tasa_fp']:.1%}")
    if contaminado:
        print("  >>> Recordatorio: el dataset está contaminado; estas cifras no son válidas.")
    elif auc < 0.75:
        print("  La señal es débil. Con este material la vía neuronal no se sostiene sola;")
        print("  úsala como triage y apóyate en el matching entre órdenes.")

    args.salida.mkdir(parents=True, exist_ok=True)
    guardar(modelo, config, args.salida / "modelo.pt")
    (args.salida / "metricas.json").write_text(
        json.dumps({
            "auc_validacion": auc, "umbral_0.5": met, "historial": historial,
            "n_entrenamiento": len(entrena), "n_validacion": len(valida),
            "positivos": n_pos, "negativos": len(muestras) - n_pos,
            "dataset_contaminado": contaminado, "auditoria": aud,
            "config": vars(config), "minutos": round(dt / 60, 2),
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nModelo:   {args.salida / 'modelo.pt'}")
    print(f"Métricas: {args.salida / 'metricas.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
