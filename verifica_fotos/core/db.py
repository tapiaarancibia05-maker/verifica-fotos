"""SQLite: schema, CRUD y configuración de Verifica Fotos."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from core.modelos import (
    CONFIG_DEFAULTS,
    Foto,
    ResultadoVerificacion,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS fotos (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    ruta_original     TEXT NOT NULL,
    nombre_archivo    TEXT NOT NULL,
    hash_perceptual   TEXT NOT NULL,
    hash_sha256       TEXT NOT NULL,
    embedding_blob    BLOB NOT NULL,
    embedding_modelo  TEXT NOT NULL,
    tamano_bytes      INTEGER,
    ancho             INTEGER,
    alto              INTEGER,
    fecha_agregado    TEXT NOT NULL,
    fecha_captura     TEXT,
    gps_lat           REAL,
    gps_lon           REAL,
    camara            TEXT,
    thumbnail_blob    BLOB,
    etiqueta          TEXT,
    UNIQUE(hash_sha256)
);

CREATE INDEX IF NOT EXISTS idx_hash_perceptual ON fotos(hash_perceptual);
CREATE INDEX IF NOT EXISTS idx_etiqueta ON fotos(etiqueta);

CREATE TABLE IF NOT EXISTS verificaciones (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    ruta_verificada       TEXT NOT NULL,
    hash_perceptual       TEXT NOT NULL,
    foto_match_id         INTEGER,
    distancia_phash       INTEGER,
    similitud_coseno      REAL,
    umbral_phash          INTEGER NOT NULL,
    umbral_coseno         REAL NOT NULL,
    fecha                 TEXT NOT NULL,
    resultado             TEXT NOT NULL,
    razon                 TEXT,
    FOREIGN KEY(foto_match_id) REFERENCES fotos(id)
);

CREATE TABLE IF NOT EXISTS configuracion (
    clave TEXT PRIMARY KEY,
    valor TEXT NOT NULL
);
"""

SCHEMA_VERSION = 1


class BaseDatos:
    """Acceso a la base SQLite de fotos y verificaciones."""

    def __init__(self, ruta: Path | str) -> None:
        self.ruta = Path(ruta)
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        self._conexion = sqlite3.connect(str(self.ruta), check_same_thread=False)
        self._conexion.row_factory = sqlite3.Row
        self._conexion.execute("PRAGMA foreign_keys = ON")
        self._inicializar_schema()

    def _inicializar_schema(self) -> None:
        self._conexion.executescript(SCHEMA_SQL)
        self._asegurar_config_defaults()
        self._conexion.commit()

    def _asegurar_config_defaults(self) -> None:
        for clave, valor in CONFIG_DEFAULTS.items():
            self._conexion.execute(
                "INSERT OR IGNORE INTO configuracion (clave, valor) VALUES (?, ?)",
                (clave, valor),
            )

    def cerrar(self) -> None:
        self._conexion.close()

    @property
    def conexion(self) -> sqlite3.Connection:
        return self._conexion

    # --- Configuración ---

    def obtener_config(self, clave: str, default: Optional[str] = None) -> Optional[str]:
        fila = self._conexion.execute(
            "SELECT valor FROM configuracion WHERE clave = ?", (clave,)
        ).fetchone()
        if fila is None:
            return default if default is not None else CONFIG_DEFAULTS.get(clave)
        return fila["valor"]

    def establecer_config(self, clave: str, valor: str) -> None:
        self._conexion.execute(
            "INSERT INTO configuracion (clave, valor) VALUES (?, ?) "
            "ON CONFLICT(clave) DO UPDATE SET valor = excluded.valor",
            (clave, valor),
        )
        self._conexion.commit()

    def obtener_toda_config(self) -> dict[str, str]:
        filas = self._conexion.execute("SELECT clave, valor FROM configuracion").fetchall()
        return {f["clave"]: f["valor"] for f in filas}

    # --- Fotos ---

    def insertar_foto(self, foto: Foto) -> int:
        cursor = self._conexion.execute(
            """
            INSERT INTO fotos (
                ruta_original, nombre_archivo, hash_perceptual, hash_sha256,
                embedding_blob, embedding_modelo, tamano_bytes, ancho, alto,
                fecha_agregado, fecha_captura, gps_lat, gps_lon, camara,
                thumbnail_blob, etiqueta
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                foto.ruta_original,
                foto.nombre_archivo,
                foto.hash_perceptual,
                foto.hash_sha256,
                foto.embedding_blob,
                foto.embedding_modelo,
                foto.tamano_bytes,
                foto.ancho,
                foto.alto,
                foto.fecha_agregado,
                foto.fecha_captura,
                foto.gps_lat,
                foto.gps_lon,
                foto.camara,
                foto.thumbnail_blob,
                foto.etiqueta,
            ),
        )
        self._conexion.commit()
        return int(cursor.lastrowid)

    def actualizar_foto(
        self,
        foto_id: int,
        *,
        etiqueta: Optional[str] = None,
        embedding_blob: Optional[bytes] = None,
        embedding_modelo: Optional[str] = None,
        hash_perceptual: Optional[str] = None,
        thumbnail_blob: Optional[bytes] = None,
    ) -> None:
        campos: list[str] = []
        valores: list[Any] = []
        if etiqueta is not None:
            campos.append("etiqueta = ?")
            valores.append(etiqueta)
        if embedding_blob is not None:
            campos.append("embedding_blob = ?")
            valores.append(embedding_blob)
        if embedding_modelo is not None:
            campos.append("embedding_modelo = ?")
            valores.append(embedding_modelo)
        if hash_perceptual is not None:
            campos.append("hash_perceptual = ?")
            valores.append(hash_perceptual)
        if thumbnail_blob is not None:
            campos.append("thumbnail_blob = ?")
            valores.append(thumbnail_blob)
        if not campos:
            return
        valores.append(foto_id)
        self._conexion.execute(
            f"UPDATE fotos SET {', '.join(campos)} WHERE id = ?",
            valores,
        )
        self._conexion.commit()

    def eliminar_foto(self, foto_id: int) -> None:
        self._conexion.execute("DELETE FROM fotos WHERE id = ?", (foto_id,))
        self._conexion.commit()

    def obtener_foto(self, foto_id: int) -> Optional[Foto]:
        fila = self._conexion.execute(
            "SELECT * FROM fotos WHERE id = ?", (foto_id,)
        ).fetchone()
        return self._fila_a_foto(fila) if fila else None

    def obtener_foto_por_sha256(self, hash_sha256: str) -> Optional[Foto]:
        fila = self._conexion.execute(
            "SELECT * FROM fotos WHERE hash_sha256 = ?", (hash_sha256,)
        ).fetchone()
        return self._fila_a_foto(fila) if fila else None

    def listar_fotos(
        self,
        filtro_texto: Optional[str] = None,
        solo_sin_embedding: bool = False,
        limite: Optional[int] = None,
        offset: int = 0,
    ) -> list[Foto]:
        condiciones: list[str] = []
        params: list[Any] = []
        if filtro_texto:
            condiciones.append(
                "(nombre_archivo LIKE ? OR etiqueta LIKE ? OR ruta_original LIKE ?)"
            )
            like = f"%{filtro_texto}%"
            params.extend([like, like, like])
        if solo_sin_embedding:
            condiciones.append("(embedding_blob IS NULL OR length(embedding_blob) = 0)")
        where = f"WHERE {' AND '.join(condiciones)}" if condiciones else ""
        sql = f"SELECT * FROM fotos {where} ORDER BY id DESC"
        if limite is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([limite, offset])
        filas = self._conexion.execute(sql, params).fetchall()
        return [self._fila_a_foto(f) for f in filas]

    def contar_fotos(self) -> int:
        fila = self._conexion.execute("SELECT COUNT(*) AS n FROM fotos").fetchone()
        return int(fila["n"])

    def contar_sin_embedding(self) -> int:
        fila = self._conexion.execute(
            "SELECT COUNT(*) AS n FROM fotos "
            "WHERE embedding_blob IS NULL OR length(embedding_blob) = 0"
        ).fetchone()
        return int(fila["n"])

    def candidatos_por_phash(
        self,
        hash_perceptual: str,
        umbral_hamming: int,
        top_k: Optional[int] = None,
    ) -> list[tuple[Foto, int]]:
        """
        Candidatos con distancia Hamming ≤ umbral.

        Nota: el filtro fino se hace en Python; para bases grandes se puede
        optimizar con buckets. Suficiente para decenas de miles de fotos.
        """
        filas = self._conexion.execute(
            "SELECT * FROM fotos"
        ).fetchall()
        resultados: list[tuple[Foto, int]] = []
        for fila in filas:
            dist = _distancia_hamming_hex(hash_perceptual, fila["hash_perceptual"])
            if dist <= umbral_hamming:
                resultados.append((self._fila_a_foto(fila), dist))
        resultados.sort(key=lambda x: x[1])
        if top_k is not None:
            resultados = resultados[:top_k]
        return resultados

    def obtener_embeddings(
        self, ids: Optional[list[int]] = None
    ) -> list[tuple[int, bytes]]:
        if ids is None:
            filas = self._conexion.execute(
                "SELECT id, embedding_blob FROM fotos "
                "WHERE embedding_blob IS NOT NULL AND length(embedding_blob) > 0"
            ).fetchall()
        else:
            if not ids:
                return []
            placeholders = ",".join("?" * len(ids))
            filas = self._conexion.execute(
                f"SELECT id, embedding_blob FROM fotos WHERE id IN ({placeholders})",
                ids,
            ).fetchall()
        return [(int(f["id"]), bytes(f["embedding_blob"])) for f in filas]

    def vaciar_fotos(self) -> None:
        self._conexion.execute("DELETE FROM fotos")
        self._conexion.commit()

    # --- Verificaciones ---

    def insertar_verificacion(self, resultado: ResultadoVerificacion) -> int:
        cursor = self._conexion.execute(
            """
            INSERT INTO verificaciones (
                ruta_verificada, hash_perceptual, foto_match_id,
                distancia_phash, similitud_coseno, umbral_phash, umbral_coseno,
                fecha, resultado, razon
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                resultado.ruta_verificada,
                resultado.hash_perceptual,
                resultado.foto_match_id,
                resultado.distancia_phash,
                resultado.similitud_coseno,
                resultado.umbral_phash,
                resultado.umbral_coseno,
                resultado.fecha,
                resultado.resultado,
                resultado.razon,
            ),
        )
        self._conexion.commit()
        return int(cursor.lastrowid)

    def listar_verificaciones(self, limite: int = 100) -> list[ResultadoVerificacion]:
        filas = self._conexion.execute(
            "SELECT * FROM verificaciones ORDER BY id DESC LIMIT ?",
            (limite,),
        ).fetchall()
        return [self._fila_a_verificacion(f) for f in filas]

    # --- Utilidades ---

    def verificar_integridad(self) -> dict[str, Any]:
        total = self.contar_fotos()
        sin_emb = self.contar_sin_embedding()
        sha_duplicados = self._conexion.execute(
            "SELECT hash_sha256, COUNT(*) AS n FROM fotos "
            "GROUP BY hash_sha256 HAVING n > 1"
        ).fetchall()
        return {
            "total_fotos": total,
            "sin_embedding": sin_emb,
            "con_embedding": total - sin_emb,
            "sha256_duplicados": len(sha_duplicados),
            "ok": sin_emb == 0 and len(sha_duplicados) == 0,
        }

    @staticmethod
    def _fila_a_foto(fila: sqlite3.Row) -> Foto:
        return Foto(
            id=fila["id"],
            ruta_original=fila["ruta_original"],
            nombre_archivo=fila["nombre_archivo"],
            hash_perceptual=fila["hash_perceptual"],
            hash_sha256=fila["hash_sha256"],
            embedding_blob=bytes(fila["embedding_blob"]) if fila["embedding_blob"] else b"",
            embedding_modelo=fila["embedding_modelo"],
            tamano_bytes=fila["tamano_bytes"],
            ancho=fila["ancho"],
            alto=fila["alto"],
            fecha_agregado=fila["fecha_agregado"],
            fecha_captura=fila["fecha_captura"],
            gps_lat=fila["gps_lat"],
            gps_lon=fila["gps_lon"],
            camara=fila["camara"],
            thumbnail_blob=bytes(fila["thumbnail_blob"]) if fila["thumbnail_blob"] else None,
            etiqueta=fila["etiqueta"],
        )

    @staticmethod
    def _fila_a_verificacion(fila: sqlite3.Row) -> ResultadoVerificacion:
        return ResultadoVerificacion(
            id=fila["id"],
            ruta_verificada=fila["ruta_verificada"],
            hash_perceptual=fila["hash_perceptual"],
            foto_match_id=fila["foto_match_id"],
            distancia_phash=fila["distancia_phash"],
            similitud_coseno=fila["similitud_coseno"],
            umbral_phash=fila["umbral_phash"],
            umbral_coseno=fila["umbral_coseno"],
            fecha=fila["fecha"],
            resultado=fila["resultado"],
            razon=fila["razon"] or "",
        )


def fecha_iso_ahora() -> str:
    """Timestamp ISO 8601 en UTC."""
    return datetime.now(timezone.utc).isoformat()


def _distancia_hamming_hex(a: str, b: str) -> int:
    """Distancia Hamming entre dos hashes hexadecimales del mismo largo."""
    if len(a) != len(b):
        return 64
    xa = int(a, 16)
    xb = int(b, 16)
    return (xa ^ xb).bit_count()
