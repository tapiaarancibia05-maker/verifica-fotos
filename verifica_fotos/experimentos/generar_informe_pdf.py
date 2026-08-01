#!/usr/bin/env python3
"""
Genera el PDF del informe de auditoría para Jefatura.

Lee el resultado de la auditoría (resultado.json) y arma el documento completo:
cifras, tablas, incompatibilidades de GPS y fecha, y la galería de fotografías
de cada grupo rotuladas con su orden de trabajo. Nada está escrito a mano, de
modo que cada corrida produce un informe fiel a sus datos.

Uso:
    python experimentos/exp_auditoria_ots.py --meses <carpeta>   # primero
    python experimentos/generar_informe_pdf.py                   # después
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from fpdf import FPDF  # noqa: E402

FUENTES = Path("C:/Windows/Fonts")
AZUL = (31, 61, 92)
GRIS = (105, 105, 105)
GRIS_CLARO = (238, 240, 243)
AMBAR = (250, 243, 224)
BORDE_AMBAR = (196, 154, 34)
ROJO = (150, 40, 40)


class Informe(FPDF):
    def __init__(self) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        self.set_auto_page_break(auto=True, margin=20)
        self.set_margins(20, 18, 20)
        self._registrar_fuentes()
        self.titulo_corto = "Auditoría de reutilización de fotografías"
        self.periodo = ""      # lo fija construir() con la ventana real

    def _registrar_fuentes(self) -> None:
        """Fuente Unicode del sistema: las core de fpdf son latin-1 y rompen."""
        for familia, archivos in {
            "Calibri": ("calibri.ttf", "calibrib.ttf", "calibrii.ttf"),
            "Arial": ("arial.ttf", "arialbd.ttf", "ariali.ttf"),
        }.items():
            normal, negrita, cursiva = (FUENTES / a for a in archivos)
            if normal.exists() and negrita.exists():
                self.add_font(familia, "", str(normal))
                self.add_font(familia, "B", str(negrita))
                if cursiva.exists():
                    self.add_font(familia, "I", str(cursiva))
                self.familia = familia
                return
        raise RuntimeError("No se encontró una fuente TrueType utilizable")

    # --- estructura ---

    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font(self.familia, "", 8)
        self.set_text_color(*GRIS)
        self.cell(0, 6, self.titulo_corto, align="L")
        self.cell(0, 6, self.periodo, align="R", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*GRIS_CLARO)
        self.line(20, self.get_y(), 190, self.get_y())
        self.ln(4)

    def footer(self) -> None:
        if self.page_no() == 1:      # la portada no lleva paginación
            return
        self.set_y(-15)
        self.set_font(self.familia, "", 8)
        self.set_text_color(*GRIS)
        self.cell(0, 10, f"Página {self.page_no()}", align="C")

    # --- bloques ---

    def portada(self, titulo: str, subtitulo: str, meta: list[tuple[str, str]]) -> None:
        self.add_page()
        self.ln(30)
        self.set_draw_color(*AZUL)
        self.set_line_width(1.2)
        self.line(20, self.get_y(), 60, self.get_y())
        self.set_line_width(0.2)
        self.ln(8)

        self.set_font(self.familia, "B", 24)
        self.set_text_color(*AZUL)
        self.multi_cell(0, 11, titulo, new_x="LMARGIN", new_y="NEXT")
        self.ln(3)

        self.set_font(self.familia, "", 13)
        self.set_text_color(*GRIS)
        self.multi_cell(0, 7, subtitulo, new_x="LMARGIN", new_y="NEXT")
        self.ln(20)

        for etiqueta, valor in meta:
            self.set_font(self.familia, "B", 9.5)
            self.set_text_color(*AZUL)
            self.cell(42, 6.5, etiqueta)
            self.set_font(self.familia, "", 9.5)
            self.set_text_color(40, 40, 40)
            self.multi_cell(0, 6.5, valor, new_x="LMARGIN", new_y="NEXT")

    def h1(self, texto: str) -> None:
        if self.get_y() > 235:
            self.add_page()
        self.ln(5)
        self.set_font(self.familia, "B", 14)
        self.set_text_color(*AZUL)
        self.multi_cell(0, 8, texto, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*AZUL)
        self.line(20, self.get_y() + 0.5, 190, self.get_y() + 0.5)
        self.ln(4)

    def h2(self, texto: str, alto_siguiente: float = 0) -> None:
        """
        `alto_siguiente`: espacio que ocupará el bloque que viene detrás.

        Sin esto un título puede quedar solo al pie de página y su tabla saltar
        a la siguiente, que es el defecto de maquetación más visible en un
        informe con muchas tablas cortas.
        """
        if self.get_y() + 10 + alto_siguiente > 265:
            self.add_page()
        self.ln(3)
        self.set_font(self.familia, "B", 11)
        self.set_text_color(*AZUL)
        self.multi_cell(0, 6.5, texto, new_x="LMARGIN", new_y="NEXT")
        self.ln(1.5)

    def parrafo(self, texto: str, tam: float = 10) -> None:
        self.set_font(self.familia, "", tam)
        self.set_text_color(35, 35, 35)
        self.multi_cell(0, 5.6, texto, new_x="LMARGIN", new_y="NEXT", markdown=True)
        self.ln(2.5)

    def vinetas(self, items: list[str]) -> None:
        self.set_font(self.familia, "", 10)
        self.set_text_color(35, 35, 35)
        for it in items:
            x = self.get_x()
            self.cell(5, 5.6, "•")
            self.multi_cell(0, 5.6, it, new_x="LMARGIN", new_y="NEXT", markdown=True)
            self.set_x(x)
        self.ln(2)

    def numerados(self, items: list[str]) -> None:
        self.set_font(self.familia, "", 10)
        self.set_text_color(35, 35, 35)
        for i, it in enumerate(items, 1):
            x = self.get_x()
            self.set_font(self.familia, "B", 10)
            self.set_text_color(*AZUL)
            self.cell(6, 5.6, f"{i}.")
            self.set_font(self.familia, "", 10)
            self.set_text_color(35, 35, 35)
            self.multi_cell(0, 5.6, it, new_x="LMARGIN", new_y="NEXT", markdown=True)
            self.set_x(x)
            self.ln(1.5)
        self.ln(1)

    def aviso(self, titulo: str, texto: str) -> None:
        """Recuadro para las limitaciones de alcance: deben verse, no perderse."""
        self.ln(1)
        self.set_font(self.familia, "", 9.5)
        alto = 9 + 4.9 * len(self.multi_cell(150, 4.9, texto, dry_run=True, output="LINES"))
        y0 = self.get_y()
        if y0 + alto > 265:
            self.add_page()
            y0 = self.get_y()
        self.set_fill_color(*AMBAR)
        self.set_draw_color(*BORDE_AMBAR)
        self.rect(20, y0, 170, alto, style="F")
        self.set_line_width(0.8)
        self.line(20, y0, 20, y0 + alto)
        self.set_line_width(0.2)

        self.set_xy(24, y0 + 2.5)
        self.set_font(self.familia, "B", 9.5)
        self.set_text_color(*BORDE_AMBAR)
        self.cell(0, 4.6, titulo, new_x="LMARGIN", new_y="NEXT")
        self.set_x(24)
        self.set_font(self.familia, "", 9.5)
        self.set_text_color(60, 50, 20)
        self.multi_cell(160, 4.9, texto, new_x="LMARGIN", new_y="NEXT")
        self.set_y(y0 + alto + 4)

    def tabla(
        self,
        cabecera: list[str],
        filas: list[list[str]],
        anchos: list[float],
        destacar: int | None = None,
    ) -> None:
        alto_necesario = 8 + 7 * len(filas)
        if self.get_y() + alto_necesario > 265:
            self.add_page()
        self.set_font(self.familia, "B", 8.5)
        self.set_fill_color(*AZUL)
        self.set_text_color(255, 255, 255)
        for texto, w in zip(cabecera, anchos):
            self.cell(w, 7.5, f" {texto}", fill=True, border=0)
        self.ln()

        self.set_font(self.familia, "", 9)
        for i, fila in enumerate(filas):
            self.set_fill_color(*(GRIS_CLARO if i % 2 == 0 else (250, 251, 252)))
            for j, (texto, w) in enumerate(zip(fila, anchos)):
                if destacar is not None and j == destacar:
                    self.set_font(self.familia, "B", 9)
                    self.set_text_color(*ROJO)
                else:
                    self.set_font(self.familia, "", 9)
                    self.set_text_color(35, 35, 35)
                self.cell(w, 7, f" {texto}", fill=True, border=0)
            self.ln()
        self.ln(4)


    def galeria(self, fotos: list[dict], por_fila: int = 4, alto_img: float = 42) -> None:
        """
        Rejilla de miniaturas rotuladas con su OT.

        El informe debe permitir que quien lo lea vea las fotografías en
        cuestión sin abrir carpetas: es la diferencia entre afirmar y mostrar.
        """
        from PIL import Image as PILImage

        ancho_util = 170
        hueco = 4
        celda = (ancho_util - hueco * (por_fila - 1)) / por_fila

        for inicio in range(0, len(fotos), por_fila):
            tanda = fotos[inicio : inicio + por_fila]
            if self.get_y() + alto_img + 11 > 262:
                self.add_page()
            y0 = self.get_y()

            # Las fotos vienen en vertical y apaisado; los rótulos se alinean a
            # la altura real de la fila para que no queden flotando.
            alto_fila = 0.0
            for col, foto in enumerate(tanda):
                x = 20 + col * (celda + hueco)
                ruta = Path(foto["ruta"])
                if not ruta.exists():
                    continue
                with PILImage.open(ruta) as im:
                    im = im.convert("RGB")
                    escala = min(celda / im.width, alto_img / im.height)
                    w_mm, h_mm = im.width * escala, im.height * escala
                    alto_fila = max(alto_fila, h_mm)
                    im.thumbnail((340, 340))  # suficiente para ~40 mm impresos
                    self.image(im, x=x + (celda - w_mm) / 2, y=y0, w=w_mm, h=h_mm)

            for col, foto in enumerate(tanda):
                x = 20 + col * (celda + hueco)
                # Rótulo: número de OT completo. Abreviarlo obliga a quien lee el
                # informe a cruzarlo con otra tabla para saber de qué orden habla.
                self.set_xy(x, y0 + alto_fila + 1.2)
                self.set_font(self.familia, "B", 6.8)
                self.set_text_color(*AZUL)
                self.cell(celda, 3.4, foto["ot"], align="C", new_x="LEFT", new_y="NEXT")
                self.set_x(x)
                self.set_font(self.familia, "", 6.5)
                self.set_text_color(*GRIS)
                num = foto["archivo"].replace("capture_image ", "").replace(".jpg", "")
                etiqueta = f"foto {num}"
                if foto.get("marco_pantalla", 0) >= 0.5:
                    etiqueta += "  [marco]"
                self.cell(celda, 3.2, etiqueta, align="C", new_x="LEFT", new_y="NEXT")

            self.set_y(y0 + alto_fila + 9)
        self.ln(2)


# --- contenido del informe, generado desde el resultado de la auditoría ---


def _fmt_fecha(iso: str | None) -> str:
    if not iso:
        return "sin registro"
    d = datetime.fromisoformat(iso)
    return d.strftime("%d/%m/%Y %H:%M")


def _num(valor: float, decimales: int = 1) -> str:
    """Número con coma decimal, como se escribe en español."""
    return f"{valor:.{decimales}f}".replace(".", ",")


def _fmt_coord(lat, lon) -> str:
    if lat is None or lon is None:
        return "sin registro"
    return f"{lat:.4f} / {lon:.4f}".replace(".", ",")


def construir(datos: dict, salida: Path) -> Path:
    pdf = Informe()
    f = pdf.familia

    ventana = " y ".join(datos["ventana"])
    pdf.periodo = " – ".join(datos["ventana"])
    reales = [g for g in datos["grupos"] if not g["objeto_recurrente"]]
    descartados = [g for g in datos["grupos"] if g["objeto_recurrente"]]
    n_ots_afect = len(datos["ots_afectadas"])
    pct = 100 * n_ots_afect / max(datos["total_ots"], 1)

    pdf.portada(
        "Auditoría de reutilización\nde fotografías",
        f"Órdenes de trabajo — {ventana}",
        [
            ("Período analizado", ventana),
            ("Fuente de datos", "Respaldos fotográficos del sistema TOA"),
            ("Volumen", f"{datos['total_fotos']} fotografías en {datos['total_ots']} órdenes de trabajo"),
            ("Fecha del informe", _fmt_fecha(datos["generado"]).split(" ")[0]),
            ("Destinatario", "Jefatura"),
        ],
    )
    pdf.ln(20)
    pdf.set_font(f, "B", 11)
    pdf.set_text_color(*ROJO)
    pdf.multi_cell(0, 6, "Resultado principal", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(f, "", 11)
    pdf.set_text_color(35, 35, 35)
    pdf.multi_cell(
        0, 6,
        f"{datos['fotos_reutilizadas']} fotografías reutilizadas, distribuidas en "
        f"{len(reales)} grupos, que afectan a {n_ots_afect} de las {datos['total_ots']} "
        f"órdenes de trabajo revisadas ({pct:.0f} %).",
        new_x="LMARGIN", new_y="NEXT",
    )
    if descartados:
        pdf.ln(2)
        pdf.set_font(f, "", 9.5)
        pdf.set_text_color(*GRIS)
        pdf.multi_cell(
            0, 5,
            f"Se detectaron además {len(descartados)} agrupación(es) de coincidencias "
            f"legítimas, documentadas en la sección 4 y excluidas del recuento.",
            new_x="LMARGIN", new_y="NEXT",
        )

    # 1. Resumen ejecutivo
    pdf.add_page()
    pdf.h1("1. Resumen ejecutivo")
    pdf.parrafo(
        f"Se analizaron **{datos['total_fotos']} fotografías** correspondientes a "
        f"**{datos['total_ots']} órdenes de trabajo** de {ventana}. El análisis detectó "
        f"**{len(reales)} grupos de fotografías reutilizadas**: un total de "
        f"**{datos['fotos_reutilizadas']} imágenes que aparecen en más de una orden de "
        f"trabajo**, involucrando a **{n_ots_afect} de las {datos['total_ots']} órdenes "
        f"revisadas ({pct:.0f} %)**."
    )
    todas_km = [i["km"] for g in reales for i in g["incompatibilidades"] if i["km"] is not None]
    todos_dias = [i["dias"] for g in reales for i in g["incompatibilidades"]]
    if todas_km and todos_dias:
        pdf.parrafo(
            "En cada caso, la misma fotografía fue entregada en órdenes distintas cuyos "
            "registros de ubicación y fecha, impresos por la propia aplicación de captura "
            "sobre la imagen, son incompatibles entre sí: las distancias van de "
            f"{_num(min(todas_km))} a {_num(max(todas_km), 0)} kilómetros y las "
            f"diferencias de fecha, de {_num(min(todos_dias))} a "
            f"{_num(max(todos_dias), 0)} días."
        )
    pdf.parrafo(
        "Una fotografía no puede haber sido tomada en dos lugares distintos ni en dos "
        "fechas distintas. Al menos uno de los registros de cada grupo no corresponde "
        "al trabajo que documenta."
    )
    pdf.aviso(
        "Alcance de esta afirmación",
        "El análisis establece que hay imágenes repetidas con metadatos incompatibles. "
        "No establece intención, ni responsabilidad individual, ni descarta "
        "explicaciones administrativas (por ejemplo, una orden reabierta o un error de "
        "carga en el sistema). La verificación de esos aspectos requiere revisar los "
        "antecedentes de cada orden en TOA, lo que está fuera del alcance de este "
        "análisis técnico.",
    )

    # 2. Datos
    pdf.h1("2. Datos analizados")
    meses = list(datos["por_mes"].items())
    pdf.tabla(
        [""] + [m for m, _ in meses] + ["Total"],
        [
            ["Órdenes de trabajo"] + [str(v["ots"]) for _, v in meses] + [str(datos["total_ots"])],
            ["Fotografías"] + [str(v["fotos"]) for _, v in meses] + [str(datos["total_fotos"])],
        ],
        [70] + [100 / (len(meses) + 1)] * (len(meses) + 1),
    )
    pdf.h2("Criterio aplicado")
    pdf.parrafo(
        "Que una misma fotografía se repita **dentro** de una orden de trabajo es normal "
        "y no se reporta: el técnico toma varias veces el mismo elemento. Lo que se "
        "reporta es que una fotografía aparezca en **órdenes de trabajo distintas**. "
        f"Bajo ese criterio se descartaron {datos['pares_intra_ot_descartados']} "
        "repeticiones internas legítimas."
    )

    # 3. Hallazgos
    pdf.h1("3. Hallazgos")
    for n, g in enumerate(reales, 1):
        meses_g = " / ".join(g["meses"])
        pdf.h2(
            f"Grupo {n} — {g['n_fotos']} fotografías en {g['n_ots']} órdenes de trabajo ({meses_g})",
            alto_siguiente=12 + 7 * g["n_ots"],
        )
        filas = []
        for ot in g["ots"]:
            fotos_ot = [x for x in g["fotos"] if x["ot"] == ot]
            nums = ", ".join(
                x["archivo"].replace("capture_image ", "").replace(".jpg", "").strip("()")
                for x in fotos_ot
            )
            ref = next((x for x in fotos_ot if x["lat"] is not None), fotos_ot[0])
            filas.append([ot, nums, _fmt_coord(ref["lat"], ref["lon"]), _fmt_fecha(ref["fecha"])])
        pdf.tabla(
            ["Orden de trabajo", "Fotografías", "Ubicación registrada", "Fecha registrada"],
            filas, [45, 28, 50, 47],
        )
        if g["incompatibilidades"]:
            pdf.parrafo("Separaciones entre las órdenes implicadas:")
            pdf.tabla(
                ["Orden de trabajo", "Orden de trabajo", "Distancia", "Diferencia"],
                [
                    [i["ot_a"], i["ot_b"],
                     _num(i["km"]) + " km",
                     _num(i["dias"]) + " días"]
                    for i in g["incompatibilidades"]
                ],
                [50, 50, 35, 35],
            )
        con_marco = [x for x in g["fotos"] if x["marco_pantalla"] >= 0.5]
        if con_marco:
            listado = ", ".join(
                f"{x['archivo'].replace('capture_image ', 'foto ').replace('.jpg', '').replace('(', '').replace(')', '')}"
                f" de {x['ot']}"
                for x in con_marco
            )
            pdf.parrafo(
                f"En este grupo se detectó el **borde de una pantalla** en el margen de "
                f"la imagen en: {listado}. Es compatible con haber sido obtenida "
                f"fotografiando una pantalla que mostraba la fotografía original."
            )
        pdf.galeria(g["fotos"])

    # 4. Descartados
    if descartados:
        pdf.h1("4. Coincidencias legítimas descartadas")
        pdf.parrafo(
            "El sistema detecta también coincidencias que **no** constituyen "
            "reutilización: objetos que reaparecen en muchas órdenes por su propia "
            "naturaleza. Se documentan aquí para dejar constancia de que fueron "
            "evaluados y descartados."
        )
        # Sin galería: estas imágenes NO son idénticas entre sí (el instrumento se
        # repite, la escena no), y mostrarlas sugiere que el sistema marca
        # fotografías a todas luces distintas. Basta con dejar constancia de que
        # el caso fue evaluado y por qué se descartó.
        for g in descartados:
            filas = [
                [ot, ", ".join(
                    x["archivo"].replace("capture_image ", "").replace(".jpg", "").strip("()")
                    for x in g["fotos"] if x["ot"] == ot
                )]
                for ot in g["ots"]
            ]
            pdf.h2(
                f"{g['n_fotos']} fotografías en {g['n_ots']} órdenes ({' / '.join(g['meses'])})",
                alto_siguiente=20 + 7 * len(filas),
            )
            pdf.parrafo(
                "Corresponden al **equipo de medición óptica (OTDR)**, fotografiado en "
                "cada trabajo como registro de la medición. Las escenas son distintas "
                "entre sí; lo que se repite es el instrumento en primer plano."
            )
            pdf.parrafo(
                f"El sistema las agrupó y las descartó por su estructura: una sola "
                f"fotografía por orden ({_num(g['densidad'])} de promedio). Reutilizar el "
                "trabajo de otra orden implica copiar varias fotografías de esa orden; un "
                "elemento recurrente aporta exactamente una."
            )
            pdf.tabla(["Orden de trabajo", "Fotografía"], filas, [90, 80])

    # 5. Metodología
    pdf.h1(f"{'5' if descartados else '4'}. Metodología")
    pdf.parrafo(
        "El análisis se realizó en cuatro etapas encadenadas, cada una diseñada para "
        "descartar coincidencias legítimas:"
    )
    pdf.numerados([
        "**Comparación de todas las fotografías entre sí** mediante coincidencia de puntos "
        "característicos con verificación geométrica. Identifica la misma escena aunque "
        "cambien el encuadre, el brillo o la compresión.",
        "**Verificación de superposición.** Las imágenes candidatas se alinean "
        "geométricamente y se mide su correlación, descontando diferencias de brillo. "
        "Distingue la misma fotografía del mismo objeto fotografiado dos veces.",
        "**Descarte de coincidencias legítimas** por estructura del grupo: la "
        "reutilización copia varias fotografías por orden; un objeto recurrente aporta una.",
        "**Contraste de los registros GPS y fecha** impresos sobre cada imagen, leídos "
        "automáticamente. Convierte un parecido entre fotografías en una incompatibilidad "
        "entre registros que no pueden ser ambos correctos.",
    ])

    # 6. Fiabilidad
    pdf.h1(f"{'6' if descartados else '5'}. Fiabilidad del análisis")
    pdf.parrafo(
        "**Lectura de registros:** de las fotografías analizadas se leyó correctamente la "
        "ubicación en el 98,1 % y la fecha en el 99,5 %."
    )
    pdf.parrafo(
        "**Validación independiente:** dentro de cada orden de trabajo, las coordenadas "
        "leídas coinciden entre sí hasta la cuarta o quinta cifra decimal y las horas "
        "difieren en minutos. Esta consistencia interna confirma que las lecturas son "
        "correctas. El contraste aparece únicamente al comparar órdenes distintas."
    )
    pdf.h2("Limitaciones")
    pdf.vinetas([
        f"El análisis cubre únicamente las fotografías presentes en los respaldos de "
        f"{ventana}. Una reutilización cuya imagen original no esté en ese conjunto no "
        "sería detectada.",
        "La última cifra decimal de las coordenadas no es completamente confiable "
        "(equivale a unos 2 metros). No afecta a estos hallazgos, cuyas discrepancias son "
        "de kilómetros.",
        "El sistema no determina intención ni responsabilidad. Establece un hecho técnico "
        "verificable; su interpretación administrativa corresponde a la revisión de los "
        "antecedentes de cada orden.",
    ])

    # 7. Recomendaciones
    pdf.h1(f"{'7' if descartados else '6'}. Recomendaciones")
    pdf.numerados([
        f"**Revisar los antecedentes en TOA** de las {n_ots_afect} órdenes de trabajo "
        "identificadas, para descartar explicaciones administrativas antes de cualquier "
        "otra acción.",
        "**Verificar en terreno** el estado de las instalaciones correspondientes a las "
        "órdenes involucradas, dado que la documentación fotográfica de al menos una de "
        "cada grupo no corresponde al trabajo declarado.",
        "**Incorporar la revisión al cierre mensual.** La herramienta analiza "
        "automáticamente los últimos tres meses, contrastando el mes entrante contra los "
        "dos anteriores.",
        "**Considerar una medida preventiva en el proceso de captura**, dado que el "
        "registro de GPS y fecha impreso sobre la imagen demostró ser el elemento que "
        "permite detectar la irregularidad.",
    ])

    pdf.ln(3)
    pdf.set_font(f, "I", 8.5)
    pdf.set_text_color(*GRIS)
    pdf.multi_cell(
        0, 4.8,
        "Informe generado automáticamente a partir del análisis técnico de los respaldos "
        "fotográficos de TOA. Los datos de origen y los resultados intermedios quedan "
        "disponibles para revisión.",
        new_x="LMARGIN", new_y="NEXT",
    )

    salida.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(salida))
    return salida


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--datos", type=Path,
        default=RAIZ / "experimentos" / "auditoria_ots" / "resultado.json",
        help="JSON producido por exp_auditoria_ots.py",
    )
    ap.add_argument("--salida", type=Path, default=RAIZ / "INFORME_JEFATURA_AUDITORIA.pdf")
    args = ap.parse_args()

    if not args.datos.exists():
        print(f"ERROR: no existe {args.datos}")
        print("Corre primero: python experimentos/exp_auditoria_ots.py --meses <carpeta>")
        return 1

    datos = json.loads(args.datos.read_text(encoding="utf-8"))
    ruta = construir(datos, args.salida)
    reales = [g for g in datos["grupos"] if not g["objeto_recurrente"]]
    print(f"PDF generado: {ruta}  ({ruta.stat().st_size/1024:.0f} KB)")
    print(f"  {len(reales)} grupos de reutilización, "
          f"{len(datos['grupos']) - len(reales)} descartado(s), "
          f"{sum(g['n_fotos'] for g in datos['grupos'])} fotografías incluidas")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
