"""Selección de la ventana móvil de meses a auditar.

La operación es incremental: cada mes se agrega una carpeta nueva y hay que
revisar el mes recién llegado **contra sí mismo y contra los dos anteriores**.

Los nombres de carpeta vienen del respaldo y no son uniformes
(`respaldos Fotograficos Mayo`, `respaldo fotograficos Junio`), así que el mes
se detecta como palabra dentro del nombre, sin distinguir mayúsculas ni tildes.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path

MESES: dict[str, int] = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4,
    "mayo": 5, "junio": 6, "julio": 7, "agosto": 8,
    "septiembre": 9, "setiembre": 9, "octubre": 10,
    "noviembre": 11, "diciembre": 12,
}
NOMBRE_MES = {v: k.capitalize() for k, v in MESES.items() if k != "setiembre"}

VENTANA_DEFECTO = 3


@dataclass(frozen=True)
class CarpetaMes:
    """Una carpeta de respaldo mensual, ya ubicada en el tiempo."""

    ruta: Path
    anio: int
    mes: int
    anio_explicito: bool   # False si se asumió; ver `seleccionar_ventana`

    @property
    def clave(self) -> tuple[int, int]:
        return (self.anio, self.mes)

    @property
    def etiqueta(self) -> str:
        return f"{NOMBRE_MES.get(self.mes, self.mes)} {self.anio}"

    def __str__(self) -> str:
        return self.etiqueta


def _sin_tildes(texto: str) -> str:
    normalizado = unicodedata.normalize("NFD", texto)
    return "".join(c for c in normalizado if unicodedata.category(c) != "Mn").lower()


def parsear_mes(nombre: str, anio_defecto: int | None = None) -> tuple[int, int, bool] | None:
    """
    Extrae (año, mes, año_explícito) del nombre de una carpeta.

    Reconoce el mes como palabra suelta y un año de 4 dígitos si aparece.
    Devuelve None si no hay mes reconocible.
    """
    plano = _sin_tildes(nombre)
    mes = None
    for palabra in re.findall(r"[a-z]+", plano):
        if palabra in MESES:
            mes = MESES[palabra]
            break
    if mes is None:
        return None

    m_anio = re.search(r"(?<!\d)(20\d{2})(?!\d)", nombre)
    if m_anio:
        return int(m_anio.group(1)), mes, True
    return (anio_defecto if anio_defecto is not None else date.today().year), mes, False


def descubrir_carpetas(raiz: Path, anio_defecto: int | None = None) -> list[CarpetaMes]:
    """Carpetas mensuales bajo `raiz`, ordenadas de más antigua a más reciente."""
    encontradas: list[CarpetaMes] = []
    for hijo in sorted(raiz.iterdir()):
        if not hijo.is_dir():
            continue
        parseado = parsear_mes(hijo.name, anio_defecto)
        if parseado is None:
            continue
        anio, mes, explicito = parseado
        encontradas.append(CarpetaMes(ruta=hijo, anio=anio, mes=mes, anio_explicito=explicito))
    return sorted(encontradas, key=lambda c: c.clave)


def hay_ambiguedad_de_anio(carpetas: list[CarpetaMes]) -> bool:
    """
    True si el orden podría estar mal por falta de año en los nombres.

    Con nombres solo de mes se asume un mismo año. Eso ordena bien dentro de un
    año, pero un salto diciembre→enero quedaría al revés. Se avisa en vez de
    adivinar: basta con renombrar a "Enero 2027" para resolverlo.
    """
    sin_anio = [c for c in carpetas if not c.anio_explicito]
    if not sin_anio:
        return False
    meses = {c.mes for c in sin_anio}
    return 12 in meses and 1 in meses


def seleccionar_ventana(
    raiz: Path,
    ventana: int = VENTANA_DEFECTO,
    anio_defecto: int | None = None,
) -> list[CarpetaMes]:
    """Los `ventana` meses más recientes, del más antiguo al más reciente."""
    carpetas = descubrir_carpetas(raiz, anio_defecto)
    if ventana > 0:
        carpetas = carpetas[-ventana:]
    return carpetas


def es_par_nuevo(mes_a: CarpetaMes, mes_b: CarpetaMes, mas_reciente: CarpetaMes) -> bool:
    """
    True si el par de meses involucra al mes recién incorporado.

    Sirve para no repetir trabajo: al agregar julio, las comparaciones
    junio×mayo ya se hicieron en la corrida anterior y su resultado no cambia.
    """
    return mas_reciente.clave in (mes_a.clave, mes_b.clave)
