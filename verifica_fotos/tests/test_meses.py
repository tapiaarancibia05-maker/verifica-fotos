"""Tests de la ventana móvil de meses."""

from __future__ import annotations

from pathlib import Path

import pytest

from recaptura.meses import (
    CarpetaMes,
    descubrir_carpetas,
    es_par_nuevo,
    hay_ambiguedad_de_anio,
    parsear_mes,
    seleccionar_ventana,
)


@pytest.mark.parametrize(
    "nombre, mes",
    [
        ("respaldos Fotograficos Mayo", 5),
        ("respaldo fotograficos Junio", 6),
        ("JULIO", 7),
        ("fotos de Diciembre", 12),
        ("Setiembre", 9),
        ("Septiembre", 9),
    ],
)
def test_reconoce_el_mes_en_nombres_variados(nombre, mes) -> None:
    parseado = parsear_mes(nombre, anio_defecto=2026)
    assert parseado is not None
    assert parseado[1] == mes


def test_reconoce_anio_explicito() -> None:
    anio, mes, explicito = parsear_mes("Enero 2027", anio_defecto=2026)
    assert (anio, mes, explicito) == (2027, 1, True)


def test_asume_anio_cuando_falta() -> None:
    anio, mes, explicito = parsear_mes("Marzo", anio_defecto=2026)
    assert (anio, mes, explicito) == (2026, 3, False)


def test_carpeta_sin_mes_se_ignora() -> None:
    assert parsear_mes("documentos varios", anio_defecto=2026) is None
    assert parsear_mes("BD2", anio_defecto=2026) is None


def _crear(raiz: Path, nombres: list[str]) -> Path:
    raiz.mkdir(parents=True, exist_ok=True)
    for n in nombres:
        (raiz / n).mkdir()
    (raiz / "notas.txt").write_text("no es carpeta de mes", encoding="utf-8")
    return raiz


def test_orden_cronologico_no_alfabetico(tmp_path: Path) -> None:
    """Alfabéticamente 'Junio' < 'Mayo'; cronológicamente es al revés."""
    raiz = _crear(tmp_path, ["respaldo Junio", "respaldos Mayo", "Abril"])
    orden = [c.mes for c in descubrir_carpetas(raiz, anio_defecto=2026)]
    assert orden == [4, 5, 6]


def test_ventana_toma_los_mas_recientes(tmp_path: Path) -> None:
    raiz = _crear(tmp_path, ["Marzo", "Abril", "Mayo", "Junio", "Julio"])
    ventana = seleccionar_ventana(raiz, ventana=3, anio_defecto=2026)
    assert [c.mes for c in ventana] == [5, 6, 7]


def test_ventana_mayor_que_lo_disponible(tmp_path: Path) -> None:
    raiz = _crear(tmp_path, ["Mayo", "Junio"])
    ventana = seleccionar_ventana(raiz, ventana=3, anio_defecto=2026)
    assert [c.mes for c in ventana] == [5, 6]


def test_anios_explicitos_ordenan_entre_anios(tmp_path: Path) -> None:
    raiz = _crear(tmp_path, ["Diciembre 2026", "Enero 2027", "Noviembre 2026"])
    ventana = seleccionar_ventana(raiz, ventana=3)
    assert [(c.anio, c.mes) for c in ventana] == [(2026, 11), (2026, 12), (2027, 1)]


def test_avisa_ambiguedad_en_salto_de_anio(tmp_path: Path) -> None:
    """Sin año en el nombre, diciembre→enero quedaría al revés: hay que avisar."""
    riesgo = descubrir_carpetas(
        _crear(tmp_path / "riesgo", ["Diciembre", "Enero"]), anio_defecto=2026
    )
    assert hay_ambiguedad_de_anio(riesgo) is True

    normal = descubrir_carpetas(
        _crear(tmp_path / "normal", ["Mayo", "Junio"]), anio_defecto=2026
    )
    assert hay_ambiguedad_de_anio(normal) is False


def test_anio_explicito_desactiva_el_aviso(tmp_path: Path) -> None:
    raiz = _crear(tmp_path, ["Diciembre 2026", "Enero 2027"])
    assert hay_ambiguedad_de_anio(descubrir_carpetas(raiz)) is False


def test_par_nuevo_identifica_lo_que_falta_calcular() -> None:
    mayo = CarpetaMes(Path("mayo"), 2026, 5, True)
    junio = CarpetaMes(Path("junio"), 2026, 6, True)
    julio = CarpetaMes(Path("julio"), 2026, 7, True)

    assert es_par_nuevo(julio, julio, julio) is True    # julio contra sí mismo
    assert es_par_nuevo(julio, junio, julio) is True
    assert es_par_nuevo(julio, mayo, julio) is True
    assert es_par_nuevo(junio, mayo, julio) is False    # ya se hizo el mes pasado


def test_etiqueta_legible() -> None:
    assert CarpetaMes(Path("x"), 2026, 7, True).etiqueta == "Julio 2026"
