"""Automatic PDF report generation.

Builds a report with the calculated eigenfrequency table and a 3D
pressure-map image for every computed mode, so the acoustic/room
designer can review all the pressure and velocity (anti-node/node)
zones to adapt absorber/diffuser placement.
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from datetime import date

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .solver import SolveResult
from .visualize import build_grid, render_mode_image


@dataclass
class ReportMetadata:
    title: str = "Reporte de modos propios de sala"
    author: str = ""
    company: str = ""
    report_date: date = field(default_factory=date.today)
    version: str = ""
    summary: str = ""


def generate_report(
    result: SolveResult,
    output_pdf_path: str,
    metadata: ReportMetadata | None = None,
    progress_callback=None,
) -> str:
    """Generate a PDF report with the frequency table and per-mode images.

    Args:
        result: a SolveResult from solver.solve_eigenmodes.
        output_pdf_path: destination .pdf path.
        metadata: optional report metadata (title/author/company/etc.).
        progress_callback: optional callable(done: int, total: int)
            invoked after each mode image is rendered, useful to drive a
            progress bar in a GUI.

    Returns:
        output_pdf_path
    """
    metadata = metadata or ReportMetadata()
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(
        output_pdf_path,
        pagesize=A4,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
    )

    story = []
    story.append(Paragraph(metadata.title, styles["Title"]))
    story.append(Spacer(1, 0.5 * cm))

    info_rows = [
        ["Autor", metadata.author or "-"],
        ["Empresa", metadata.company or "-"],
        ["Fecha", metadata.report_date.isoformat()],
        ["Version", metadata.version or "-"],
        ["Modelo", os.path.basename(result.mesh.source_path)],
        ["Velocidad del sonido", f"{result.speed_of_sound:.1f} m/s"],
        ["Modos calculados", str(len(result.modes))],
    ]
    info_table = Table(info_rows, colWidths=[5 * cm, 10 * cm])
    info_table.setStyle(
        TableStyle(
            [
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("TEXTCOLOR", (0, 0), (0, -1), colors.gray),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(info_table)
    story.append(Spacer(1, 0.3 * cm))

    if metadata.summary:
        story.append(Paragraph(metadata.summary, styles["BodyText"]))
        story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("Tabla de frecuencias propias", styles["Heading2"]))
    freq_rows = [["#", "Frecuencia (Hz)"]]
    for mode in result.modes:
        freq_rows.append([str(mode.index), f"{mode.frequency_hz:.2f}"])
    freq_table = Table(freq_rows, colWidths=[2 * cm, 4 * cm], repeatRows=1)
    freq_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2b5797")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.lightgrey),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ]
        )
    )
    story.append(freq_table)
    story.append(PageBreak())

    story.append(Paragraph("Mapas de presion por modo", styles["Heading2"]))
    story.append(Spacer(1, 0.2 * cm))

    grid = build_grid(result.mesh)
    total = len(result.modes)
    with tempfile.TemporaryDirectory() as tmp_dir:
        for i, mode in enumerate(result.modes):
            img_path = os.path.join(tmp_dir, f"mode_{mode.index}.png")
            render_mode_image(grid, mode, img_path)
            story.append(
                Paragraph(
                    f"Modo {mode.index} - {mode.frequency_hz:.2f} Hz",
                    styles["Heading3"],
                )
            )
            story.append(Image(img_path, width=15 * cm, height=12 * cm))
            story.append(Spacer(1, 0.3 * cm))
            if progress_callback:
                progress_callback(i + 1, total)

        doc.build(story)

    return output_pdf_path
