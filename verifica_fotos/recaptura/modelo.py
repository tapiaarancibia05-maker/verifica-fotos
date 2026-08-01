"""Clasificador de recaptura: regresión logística en numpy, sin sklearn.

Se evita sklearn a propósito: la app se empaqueta con PyInstaller y sklearn
pesa ~100 MB. Para una cabeza lineal sobre features tabulares, 40 líneas de
numpy hacen lo mismo y el .exe no engorda.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_EPS = 1e-9


def agregar_scores(scores_parche: np.ndarray, *, top_k: int = 5) -> float:
    """
    Score de la foto a partir de los scores de sus parches.

    Media de los `top_k` mayores: una recaptura muestra moiré en algunas
    regiones y no en todas (el max solo es ruidoso; la media lo diluye).
    """
    s = np.asarray(scores_parche, dtype=np.float64).ravel()
    if s.size == 0:
        return 0.0
    k = min(top_k, s.size)
    return float(np.sort(s)[-k:].mean())


class DetectorRecaptura:
    """Regresión logística con estandarización y regularización L2."""

    def __init__(self, *, lr: float = 0.5, iteraciones: int = 600, l2: float = 1e-2) -> None:
        self.lr = lr
        self.iteraciones = iteraciones
        self.l2 = l2
        self.media: np.ndarray | None = None
        self.escala: np.ndarray | None = None
        self.pesos: np.ndarray | None = None
        self.sesgo: float = 0.0
        self.nombres_features: list[str] | None = None

    # --- entrenamiento ---

    def _estandarizar(self, X: np.ndarray, ajustar: bool) -> np.ndarray:
        if ajustar:
            self.media = X.mean(axis=0)
            self.escala = X.std(axis=0) + _EPS
        assert self.media is not None and self.escala is not None
        return (X - self.media) / self.escala

    def entrenar(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        pesos_muestra: np.ndarray | None = None,
        nombres_features: list[str] | None = None,
    ) -> "DetectorRecaptura":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        Z = self._estandarizar(X, ajustar=True)
        n, d = Z.shape

        if pesos_muestra is None:
            # Balanceo de clases: los positivos suelen ser escasos
            n_pos = max(float(y.sum()), 1.0)
            n_neg = max(float(n - y.sum()), 1.0)
            pesos_muestra = np.where(y == 1, n / (2 * n_pos), n / (2 * n_neg))
        w_m = np.asarray(pesos_muestra, dtype=np.float64).ravel()

        self.pesos = np.zeros(d, dtype=np.float64)
        self.sesgo = 0.0
        for _ in range(self.iteraciones):
            p = self._sigmoide(Z @ self.pesos + self.sesgo)
            err = (p - y) * w_m
            grad_w = Z.T @ err / n + self.l2 * self.pesos
            grad_b = float(err.mean())
            self.pesos -= self.lr * grad_w
            self.sesgo -= self.lr * grad_b

        self.nombres_features = nombres_features
        return self

    @staticmethod
    def _sigmoide(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))

    # --- inferencia ---

    def predecir_proba(self, X: np.ndarray) -> np.ndarray:
        if self.pesos is None:
            raise RuntimeError("El detector no está entrenado")
        Z = self._estandarizar(np.asarray(X, dtype=np.float64), ajustar=False)
        return self._sigmoide(Z @ self.pesos + self.sesgo)

    def score_foto(self, features_parches: np.ndarray, *, top_k: int = 5) -> float:
        return agregar_scores(self.predecir_proba(features_parches), top_k=top_k)

    def importancias(self) -> list[tuple[str, float]]:
        """Peso absoluto por feature (features estandarizadas → comparables)."""
        if self.pesos is None:
            return []
        nombres = self.nombres_features or [f"f{i}" for i in range(self.pesos.size)]
        pares = list(zip(nombres, self.pesos))
        return sorted(pares, key=lambda t: abs(t[1]), reverse=True)

    # --- persistencia ---

    def guardar(self, ruta: Path | str) -> None:
        if self.pesos is None or self.media is None or self.escala is None:
            raise RuntimeError("Nada que guardar: detector sin entrenar")
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        Path(ruta).write_text(
            json.dumps(
                {
                    "media": self.media.tolist(),
                    "escala": self.escala.tolist(),
                    "pesos": self.pesos.tolist(),
                    "sesgo": self.sesgo,
                    "nombres_features": self.nombres_features,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def cargar(cls, ruta: Path | str) -> "DetectorRecaptura":
        d = json.loads(Path(ruta).read_text(encoding="utf-8"))
        det = cls()
        det.media = np.asarray(d["media"], dtype=np.float64)
        det.escala = np.asarray(d["escala"], dtype=np.float64)
        det.pesos = np.asarray(d["pesos"], dtype=np.float64)
        det.sesgo = float(d["sesgo"])
        det.nombres_features = d.get("nombres_features")
        return det


# --- métricas ---


def auc_roc(y: np.ndarray, scores: np.ndarray) -> float:
    """AUC vía rangos (Mann-Whitney). Sin sklearn."""
    y = np.asarray(y).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    pos, neg = s[y == 1], s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    orden = np.argsort(s)
    rangos = np.empty_like(orden, dtype=np.float64)
    rangos[orden] = np.arange(1, s.size + 1, dtype=np.float64)
    # Promediar rangos empatados
    for val in np.unique(s):
        m = s == val
        if m.sum() > 1:
            rangos[m] = rangos[m].mean()
    suma_pos = rangos[y == 1].sum()
    return float((suma_pos - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def metricas_en_umbral(y: np.ndarray, scores: np.ndarray, umbral: float) -> dict:
    y = np.asarray(y).ravel()
    pred = (np.asarray(scores).ravel() >= umbral).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return {
        "umbral": umbral,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall": tp / (tp + fn) if (tp + fn) else float("nan"),
        "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
        "tasa_fp": fp / (fp + tn) if (fp + tn) else float("nan"),
        "accuracy": (tp + tn) / max(len(y), 1),
    }
