"""Índice FAISS para búsqueda por similitud coseno de embeddings CLIP."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import faiss
import numpy as np

from core.hasher import deserializar_embedding, serializar_embedding

Ruta = Union[str, Path]
DIM_DEFAULT = 512


class IndiceVectorial:
    """
    IndexFlatIP + IndexIDMap2: producto interno ≈ coseno si vectores L2-normalizados.
    """

    def __init__(self, dim: int = DIM_DEFAULT) -> None:
        self.dim = dim
        base = faiss.IndexFlatIP(dim)
        self._indice = faiss.IndexIDMap2(base)

    @property
    def ntotal(self) -> int:
        return int(self._indice.ntotal)

    def agregar(self, ids: list[int], embeddings: np.ndarray) -> None:
        """Agrega un batch. `ids` son los IDs de la tabla fotos."""
        if len(ids) == 0:
            return
        emb = np.asarray(embeddings, dtype=np.float32)
        if emb.ndim == 1:
            emb = emb.reshape(1, -1)
        if emb.shape[0] != len(ids):
            raise ValueError("Cantidad de ids y embeddings no coincide")
        if emb.shape[1] != self.dim:
            raise ValueError(f"Se esperaban {self.dim} dims, llegó {emb.shape[1]}")
        # Normalizar por seguridad
        normas = np.linalg.norm(emb, axis=1, keepdims=True)
        normas = np.maximum(normas, 1e-12)
        emb = emb / normas
        ids_arr = np.asarray(ids, dtype=np.int64)
        self._indice.add_with_ids(emb, ids_arr)

    def buscar(
        self, embedding_query: np.ndarray, top_k: int = 5
    ) -> list[tuple[int, float]]:
        """Retorna [(foto_id, similitud_coseno), ...] ordenado descendente."""
        if self.ntotal == 0:
            return []
        q = np.asarray(embedding_query, dtype=np.float32).reshape(1, -1)
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        k = min(top_k, self.ntotal)
        scores, indices = self._indice.search(q, k)
        resultados: list[tuple[int, float]] = []
        for foto_id, score in zip(indices[0], scores[0]):
            if foto_id < 0:
                continue
            resultados.append((int(foto_id), float(score)))
        return resultados

    def buscar_entre(
        self,
        embedding_query: np.ndarray,
        ids_candidatos: list[int],
        top_k: int = 5,
    ) -> list[tuple[int, float]]:
        """
        Búsqueda restringida a un subconjunto de IDs.
        Si el subconjunto es pequeño, usa producto punto directo.
        """
        if not ids_candidatos:
            return []
        q = np.asarray(embedding_query, dtype=np.float32).reshape(-1)
        q = q / max(float(np.linalg.norm(q)), 1e-12)

        # Reconstruir vectores por id (IndexIDMap2)
        scores: list[tuple[int, float]] = []
        for foto_id in ids_candidatos:
            try:
                vec = self._indice.reconstruct(int(foto_id))
            except RuntimeError:
                continue
            vec = np.asarray(vec, dtype=np.float32)
            sim = float(np.dot(q, vec))
            scores.append((int(foto_id), sim))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def eliminar(self, foto_id: int) -> None:
        selector = faiss.IDSelectorBatch(
            np.array([foto_id], dtype=np.int64)
        )
        self._indice.remove_ids(selector)

    def guardar(self, ruta: Ruta) -> None:
        path = Path(ruta)
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._indice, str(path))

    def cargar(self, ruta: Ruta) -> None:
        path = Path(ruta)
        if not path.exists():
            raise FileNotFoundError(f"No existe índice FAISS: {path}")
        self._indice = faiss.read_index(str(path))
        # Inferir dim del índice cargado
        if hasattr(self._indice, "d"):
            self.dim = int(self._indice.d)

    def reconstruir_desde_db(self, conexion_sqlite) -> None:
        """Lee todos los embeddings de la BD y reconstruye el índice."""
        cursor = conexion_sqlite.execute(
            "SELECT id, embedding_blob FROM fotos "
            "WHERE embedding_blob IS NOT NULL AND length(embedding_blob) > 0"
        )
        ids: list[int] = []
        vectores: list[np.ndarray] = []
        for fila in cursor:
            foto_id = int(fila[0] if not hasattr(fila, "keys") else fila["id"])
            blob = bytes(
                fila[1] if not hasattr(fila, "keys") else fila["embedding_blob"]
            )
            try:
                vec = deserializar_embedding(blob, dims=self.dim)
            except ValueError:
                continue
            ids.append(foto_id)
            vectores.append(vec)

        base = faiss.IndexFlatIP(self.dim)
        self._indice = faiss.IndexIDMap2(base)
        if ids:
            self.agregar(ids, np.stack(vectores, axis=0))


def sincronizar_indice_con_db(
    indice: IndiceVectorial,
    ruta_indice: Ruta,
    conexion_sqlite,
    contar_fotos_fn,
) -> IndiceVectorial:
    """
    Carga índice desde disco o lo reconstruye si está desactualizado.
    """
    ruta = Path(ruta_indice)
    total_db = contar_fotos_fn()
    if ruta.exists():
        try:
            indice.cargar(ruta)
            if indice.ntotal == total_db:
                return indice
        except Exception:
            pass
    indice.reconstruir_desde_db(conexion_sqlite)
    if indice.ntotal > 0:
        indice.guardar(ruta)
    return indice


# Re-export útil para indexación
__all__ = [
    "IndiceVectorial",
    "sincronizar_indice_con_db",
    "DIM_DEFAULT",
    "serializar_embedding",
]
