"""Tests de la regla de negocio de la auditoría entre órdenes de trabajo.

Regla: repetir una foto **dentro** de la misma OT es normal (el técnico dispara
varias veces el mismo elemento). Lo que no corresponde es que la misma foto
aparezca en OTs **distintas**.
"""

from __future__ import annotations

from experimentos.exp_auditoria_ots import agrupar_reutilizacion


def _par(ot_a, foto_a, ot_b, foto_b, *, misma_foto=True, origen="mayo"):
    return {
        "origen_a": origen, "ot_a": ot_a, "foto_a": foto_a,
        "origen_b": origen, "ot_b": ot_b, "foto_b": foto_b,
        "inliers": 800, "ncc": 0.9, "residuo": 12.0,
        "cruza_ot": ot_a != ot_b,
        "cruza_origen": False,
        "misma_foto": misma_foto,
    }


def test_repeticion_dentro_de_la_misma_ot_no_forma_grupo() -> None:
    """Tres tomas seguidas del mismo poste en una OT: normal, no se reporta."""
    pares = [
        _par("OT1", "a.jpg", "OT1", "b.jpg"),
        _par("OT1", "b.jpg", "OT1", "c.jpg"),
        _par("OT1", "a.jpg", "OT1", "c.jpg"),
    ]
    assert agrupar_reutilizacion(pares) == {}


def test_misma_foto_en_ots_distintas_si_forma_grupo() -> None:
    grupos = agrupar_reutilizacion([_par("OT1", "a.jpg", "OT2", "z.jpg")])
    assert len(grupos) == 1
    miembros = next(iter(grupos.values()))
    assert {(o, f) for o, f, _ in miembros} == {("OT1", "a.jpg"), ("OT2", "z.jpg")}


def test_una_foto_solo_intra_ot_no_entra_por_arrastre() -> None:
    """
    El caso delicado: `b` es casi idéntica a `a` dentro de OT1, y `a` sí aparece
    en OT2. `b` no debe colarse al grupo por contagio — no fue reutilizada.
    """
    pares = [
        _par("OT1", "a.jpg", "OT1", "b.jpg"),   # intra-OT, legítimo
        _par("OT1", "a.jpg", "OT2", "z.jpg"),   # cruce real
    ]
    miembros = next(iter(agrupar_reutilizacion(pares).values()))
    nombres = {(o, f) for o, f, _ in miembros}
    assert nombres == {("OT1", "a.jpg"), ("OT2", "z.jpg")}
    assert ("OT1", "b.jpg") not in nombres


def test_pares_descartados_por_residuo_no_forman_grupo() -> None:
    """`misma_foto=False` es el mismo objeto fotografiado dos veces (el OTDR)."""
    pares = [_par("OT1", "19.jpg", "OT2", "19.jpg", misma_foto=False)]
    assert agrupar_reutilizacion(pares) == {}


def test_cadena_de_tres_ots_queda_en_un_solo_grupo() -> None:
    pares = [
        _par("OT1", "a.jpg", "OT2", "b.jpg"),
        _par("OT2", "b.jpg", "OT3", "c.jpg"),
    ]
    grupos = agrupar_reutilizacion(pares)
    assert len(grupos) == 1
    miembros = next(iter(grupos.values()))
    assert {o for o, _, _ in miembros} == {"OT1", "OT2", "OT3"}


def test_grupos_independientes_no_se_mezclan() -> None:
    pares = [
        _par("OT1", "a.jpg", "OT2", "b.jpg"),
        _par("OT3", "x.jpg", "OT4", "y.jpg"),
    ]
    grupos = agrupar_reutilizacion(pares)
    assert len(grupos) == 2
    assert sorted(len(m) for m in grupos.values()) == [2, 2]


def test_misma_ot_en_meses_distintos_no_es_cruce() -> None:
    """
    Si una OT aparece en dos respaldos mensuales, sigue siendo la misma OT.
    El criterio es el número de orden, no la carpeta de origen.
    """
    par = _par("OT1", "a.jpg", "OT1", "a.jpg")
    par["origen_b"] = "junio"
    par["cruza_origen"] = True
    assert agrupar_reutilizacion([par]) == {}
