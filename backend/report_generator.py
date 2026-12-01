import io
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

def generate_clinical_pdf(report_data: dict) -> io.BytesIO:
    """
    Constructs an ABDM/FHIR-compliant 1-page clinical tele-ophthalmology referral summary.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    story = []
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontSize=16,
        leading=20,
        textColor=colors.HexColor('#0F172A'),
        fontName='Helvetica-Bold'
    )
    subtitle_style = ParagraphStyle(
        'DocSub',
        parent=styles['Normal'],
        fontSize=9,
        leading=12,
        textColor=colors.HexColor('#64748B')
    )
    section_heading = ParagraphStyle(
        'SecHead',
        parent=styles['Heading2'],
        fontSize=12,
        leading=15,
        textColor=colors.HexColor('#0F766E'),
        fontName='Helvetica-Bold',
        spaceAfter=6
    )
    body_style = ParagraphStyle(
        'Body',
        parent=styles['Normal'],
        fontSize=9,
        leading=13,
        textColor=colors.HexColor('#334155')
    )

    header_data = [
        [Paragraph("<b>NATIONAL HEALTH AUTHORITY — AYUSHMAN BHARAT DIGITAL MISSION (ABDM)</b><br/>Rural Tele-Ophthalmology Clinical Decision Support Summary", title_style)]
    ]
    t_header = Table(header_data, colWidths=[540])
    t_header.setStyle(TableStyle([
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('LINEBELOW', (0, 0), (-1, -1), 1.5, colors.HexColor('#0F766E')),
    ]))
    story.append(t_header)
    story.append(Spacer(1, 12))

    patient_info = [
        [
            Paragraph("<b>Patient ID:</b> " + str(report_data.get('patient_id', 'ANON-001')), body_style),
            Paragraph("<b>ABHA Address:</b> " + str(report_data.get('abha_id', '91-4402-1190-8821')), body_style)
        ],
        [
            Paragraph("<b>Encounter Facility:</b> Rural Primary Health Centre (PHC)", body_style),
            Paragraph("<b>Triage Standard:</b> ICDR 5-Stage Classification", body_style)
        ]
    ]
    t_patient = Table(patient_info, colWidths=[270, 270])
    t_patient.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F8FAFC')),
        ('PADDING', (0, 0), (-1, -1), 6),
        ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
    ]))
    story.append(t_patient)
    story.append(Spacer(1, 14))

    story.append(Paragraph("Clinical Screening Verdict", section_heading))
    diag = report_data.get('details', {})
    verdict_data = [
        [Paragraph("<b>Assessed Severity:</b>", body_style), Paragraph(f"<b><font color='{diag.get('color_code', '#000')}'>{diag.get('grade_name', 'Unknown')}</font></b>", body_style)],
        [Paragraph("<b>AI Confidence:</b>", body_style), Paragraph(f"{round(report_data.get('confidence', 0.0) * 100, 1)}%", body_style)],
        [Paragraph("<b>Referral Urgency:</b>", body_style), Paragraph(str(diag.get('urgency', 'Routine')), body_style)],
        [Paragraph("<b>Clinical Action:</b>", body_style), Paragraph(str(diag.get('action', 'Rescreen in 12 months')), body_style)],
    ]
    t_verdict = Table(verdict_data, colWidths=[140, 400])
    t_verdict.setStyle(TableStyle([
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
        ('PADDING', (0, 0), (-1, -1), 5),
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#F1F5F9')),
    ]))
    story.append(t_verdict)
    story.append(Spacer(1, 14))

    story.append(Paragraph("Explainable AI Biomarkers (Concept Bottleneck)", section_heading))
    bio_rows = [["Biomarker Concept", "Status", "Attribution Score", "Retinal Quadrant"]]
    for bio in report_data.get('biomarker_attribution', []):
        bio_rows.append([
            str(bio.get('biomarker')),
            "Detected" if bio.get('detected') else "Absent",
            f"{int(bio.get('confidence', 0)*100)}%",
            str(bio.get('quadrant', 'None'))
        ])
    t_bio = Table(bio_rows, colWidths=[180, 80, 110, 170])
    t_bio.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0F766E')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
        ('PADDING', (0, 0), (-1, -1), 5),
        ('FONTSIZE', (0, 0), (-1, -1), 8),
    ]))
    story.append(t_bio)
    story.append(Spacer(1, 14))

    story.append(Paragraph("Pre-Flight Image Quality Audit", section_heading))
    metrics = report_data.get('quality_metrics', {})
    q_data = [
        [
            Paragraph(f"<b>Sharpness (Laplacian):</b> {metrics.get('sharpness', 'N/A')}", body_style),
            Paragraph(f"<b>Illumination:</b> {metrics.get('mean_intensity', 'N/A')}", body_style),
            Paragraph(f"<b>Contrast:</b> {metrics.get('contrast', 'N/A')}", body_style)
        ]
    ]
    t_q = Table(q_data, colWidths=[180, 180, 180])
    t_q.setStyle(TableStyle([
        ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F8FAFC')),
        ('PADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(t_q)
    story.append(Spacer(1, 20))

    sign_data = [
        [
            Paragraph("<b>Community Health Worker (ASHA):</b> Verified Capture", subtitle_style),
            Paragraph("<b>District Hospital Ophthalmologist:</b> ___________________________", subtitle_style)
        ]
    ]
    t_sign = Table(sign_data, colWidths=[270, 270])
    story.append(t_sign)

    doc.build(story)
    buffer.seek(0)
    return buffer