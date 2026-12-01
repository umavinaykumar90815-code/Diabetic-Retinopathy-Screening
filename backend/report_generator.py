from __future__ import annotations

import html
import io
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _safe(value: Any) -> str:
    return html.escape(str(value if value is not None else "Not provided"))


def generate_clinical_pdf(report_data: dict[str, Any]) -> io.BytesIO:
    """Create a one-page, locally generated referral summary (not an ABDM certification)."""
    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=32,
        leftMargin=32,
        topMargin=28,
        bottomMargin=28,
        title="Diabetic Retinopathy Screening Referral Summary",
        author="Rural PHC Screening Support",
    )
    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "ClinicalTitle",
        parent=styles["Title"],
        fontSize=13,
        leading=16,
        alignment=1,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=2,
    )
    subtitle = ParagraphStyle(
        "ClinicalSubtitle",
        parent=styles["Normal"],
        fontSize=8,
        leading=10,
        alignment=1,
        textColor=colors.HexColor("#475569"),
    )
    heading = ParagraphStyle(
        "ClinicalSection",
        parent=styles["Heading2"],
        fontSize=9,
        leading=11,
        textColor=colors.HexColor("#0F766E"),
        spaceBefore=5,
        spaceAfter=4,
    )
    body = ParagraphStyle(
        "ClinicalBody",
        parent=styles["Normal"],
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor("#1E293B"),
    )

    story: list[Any] = [
        Paragraph("DIABETIC RETINOPATHY SCREENING — REFERRAL SUMMARY", title),
        Paragraph(
            "Primary Health Centre decision support · For review and signature by a qualified clinician",
            subtitle,
        ),
        Spacer(1, 8),
    ]
    patient_rows = [
        [
            Paragraph(f"<b>Patient ID:</b> {_safe(report_data.get('patient_id'))}", body),
            Paragraph(f"<b>ABHA ID:</b> {_safe(report_data.get('abha_id'))}", body),
        ],
        [
            Paragraph(f"<b>Screening date:</b> {_safe(report_data.get('screening_date'))}", body),
            Paragraph("<b>Classification:</b> ICDR 5-stage", body),
        ],
    ]
    patient_table = Table(patient_rows, colWidths=[270, 270])
    patient_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend([patient_table, Paragraph("Screening result", heading)])

    details = report_data.get("details") or {}
    verdict_rows = [
        [
            Paragraph("<b>Grade</b>", body),
            Paragraph(_safe(details.get("grade_name")), body),
            Paragraph("<b>Model score</b>", body),
            Paragraph(f"{float(report_data.get('confidence', 0)) * 100:.1f}%", body),
        ],
        [
            Paragraph("<b>Urgency</b>", body),
            Paragraph(_safe(details.get("urgency")), body),
            Paragraph("<b>Suggested action</b>", body),
            Paragraph(_safe(details.get("action")), body),
        ],
    ]
    verdict = Table(verdict_rows, colWidths=[68, 146, 78, 248])
    verdict.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#F1F5F9")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.extend([verdict, Paragraph("Model-attributed concepts (not a clinical diagnosis)", heading)])

    biomarkers = report_data.get("biomarker_attribution") or []
    concept_rows = [["Concept", "Model output", "Score", "Dominant quadrant"]]
    for item in biomarkers[:5]:
        concept_rows.append(
            [
                _safe(item.get("biomarker")),
                "Above threshold" if item.get("detected") else "Below threshold",
                f"{float(item.get('confidence', 0)) * 100:.1f}%",
                _safe(item.get("quadrant")),
            ]
        )
    if len(concept_rows) == 1:
        concept_rows.append(["No trained concept output", "Not available", "N/A", "N/A"])
    concept_table = Table(concept_rows, colWidths=[190, 120, 70, 160], repeatRows=1)
    concept_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F766E")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.extend([concept_table, Paragraph("Image quality audit", heading)])

    quality = report_data.get("quality_metrics") or {}
    quality_rows = [
        [
            Paragraph(f"<b>Laplacian variance:</b> {_safe(quality.get('sharpness'))}", body),
            Paragraph(f"<b>Mean illumination:</b> {_safe(quality.get('mean_intensity'))}", body),
            Paragraph(f"<b>RMS contrast:</b> {_safe(quality.get('contrast'))}", body),
        ]
    ]
    quality_table = Table(quality_rows, colWidths=[180, 180, 180])
    quality_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend(
        [
            quality_table,
            Spacer(1, 8),
            Paragraph(
                "<b>Important:</b> This prototype output is not a diagnosis and has not been "
                "clinically validated or certified for ABDM/FHIR interoperability. A qualified "
                "ophthalmologist must interpret the image and make referral decisions.",
                body,
            ),
            Spacer(1, 15),
            Table(
                [[
                    Paragraph("<b>ASHA / health worker:</b> __________________________", body),
                    Paragraph("<b>Ophthalmologist:</b> ______________________________", body),
                ]],
                colWidths=[270, 270],
            ),
        ]
    )
    document.build(story)
    buffer.seek(0)
    return buffer
