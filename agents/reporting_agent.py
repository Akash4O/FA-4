from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _write_pdf(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    styles = getSampleStyleSheet()
    story = [Paragraph(html.escape(title), styles["Title"]), Spacer(1, 0.15 * inch)]
    for heading, content in sections:
        story.append(Paragraph(html.escape(heading), styles["Heading2"]))
        story.append(Paragraph(content, styles["BodyText"]))
        story.append(Spacer(1, 0.08 * inch))
    SimpleDocTemplate(str(path), pagesize=letter).build(story)


def _pdf_table(rows: list[list[str]]) -> Table:
    table = Table(rows, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce6f1")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def write_reports(
    project_root: Path,
    patient_id: str,
    audit_report: dict[str, Any],
    summary: dict[str, Any],
    formats: list[str] | None = None,
) -> dict[str, str]:
    formats = {item.casefold() for item in (formats or ["json", "html", "pdf"])}
    unsupported = formats - {"json", "html", "pdf"}
    if unsupported:
        raise ValueError(f"Unsupported report format(s): {', '.join(sorted(unsupported))}")
    output_dir = project_root / "data" / "reports" / patient_id
    output_dir.mkdir(parents=True, exist_ok=True)
    for extension in {"json", "html", "pdf"} - formats:
        for stem in ("audit_report", "discharge_summary"):
            stale_output = output_dir / f"{stem}.{extension}"
            if stale_output.exists():
                stale_output.unlink()
    paths: dict[str, str] = {}
    if "json" in formats:
        audit_json = output_dir / "audit_report.json"
        audit_json.write_text(
            json.dumps(audit_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        paths["audit_json"] = str(audit_json)
    if "html" in formats:
        audit_html = output_dir / "audit_report.html"
        findings = "".join(
            f"<li>{html.escape(str(item.get('type')))}: "
            f"{html.escape(json.dumps(item, ensure_ascii=False))}</li>"
            for item in audit_report.get("discrepancies", [])
        ) or "<li>No discrepancies identified.</li>"
        audit_html.write_text(
            f"<!doctype html><html><meta charset='utf-8'><title>Audit {patient_id}</title>"
            f"<h1>Discharge audit — {html.escape(patient_id)}</h1>"
            f"<p>Risk: {html.escape(audit_report['risk_level'])} "
            f"(score {audit_report['risk_score']})</p>"
            f"<p>{html.escape(audit_report['recommendation'])}</p>"
            f"<p>Release: {html.escape(audit_report['release_status'])}</p>"
            f"<h2>Missing clinical information</h2>"
            f"<p>{html.escape(', '.join(audit_report['missing_clinical_information']) or 'None')}</p>"
            f"<h2>Discrepancies</h2><ul>{findings}</ul>"
            f"<p>Translation confidence: {audit_report['translation_confidence']}</p>"
            f"<p>Bill: {html.escape(str(audit_report['total_bill_amount']))} "
            f"({html.escape(str(audit_report['payment_status']))})</p></html>",
            encoding="utf-8",
        )
        paths["audit_html"] = str(audit_html)
    if "pdf" in formats:
        audit_pdf = output_dir / "audit_report.pdf"
        finding_text = "<br/>".join(
            html.escape(json.dumps(item, ensure_ascii=False))
            for item in audit_report.get("discrepancies", [])
        ) or "No discrepancies identified."
        _write_pdf(
            audit_pdf,
            f"Discharge Audit — {patient_id}",
            [
                ("Risk and release", html.escape(
                    f"{audit_report['risk_level']} ({audit_report['risk_score']}) — "
                    f"{audit_report['recommendation']}; {audit_report['release_status']}"
                )),
                ("Missing clinical information", html.escape(
                    ", ".join(audit_report.get("missing_clinical_information", [])) or "None"
                )),
                ("Discrepancies", finding_text),
                ("Translation and billing", html.escape(
                    f"Translation confidence: {audit_report['translation_confidence']}; "
                    f"Bill: {audit_report['total_bill_amount']} "
                    f"({audit_report['payment_status']})"
                )),
                ("Audit trail", html.escape(json.dumps(
                    audit_report.get("audit_trail", []), ensure_ascii=False
                ))),
            ],
        )
        paths["audit_pdf"] = str(audit_pdf)
    summary_approved = bool(
        audit_report.get("auto_approved") or audit_report.get("human_approved")
    )
    if not summary_approved:
        for extension in ("json", "html", "pdf"):
            stale_summary = output_dir / f"discharge_summary.{extension}"
            if stale_summary.exists():
                stale_summary.unlink()
        return paths

    patient = summary.get("patient", {})
    admission = summary.get("admission", {})
    doctors = summary.get("doctors", {})
    medications = "".join(
        "<tr>" + "".join(
            f"<td>{html.escape(str(med.get(field, '')))}</td>"
            for field in (
                "sl_no", "medicine_name", "strength", "dosage", "frequency",
                "route", "period", "remarks", "total_quantity",
            )
        ) + "</tr>"
        for med in summary.get("prescriptions", [])
    )
    diagnoses = html.escape(
        "; ".join(map(str, summary.get(
            "patient_friendly_diagnosis", summary.get("diagnosis", [])
        )))
    )
    bill = summary.get("bill", {})
    if "json" in formats:
        summary_json = output_dir / "discharge_summary.json"
        summary_json.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        paths["summary_json"] = str(summary_json)
    if "html" in formats:
        summary_html = output_dir / "discharge_summary.html"
        summary_html.write_text(
            "<!doctype html><html><meta charset='utf-8'><title>Discharge summary</title>"
            f"<h1>Patient-friendly discharge summary</h1><h2>{html.escape(str(patient.get('patient_name') or ''))}</h2>"
            f"<p>Patient ID: {html.escape(str(patient.get('patient_id') or ''))} | "
            f"Age: {html.escape(str(patient.get('age') or ''))} | "
            f"Gender: {html.escape(str(patient.get('gender') or ''))} | "
            f"Address: {html.escape(str(patient.get('address') or ''))}</p>"
            f"<h2>Admission</h2><p>{html.escape(json.dumps(admission, ensure_ascii=False))}</p>"
            f"<h2>Doctors</h2><p>{html.escape(json.dumps(doctors, ensure_ascii=False))}</p>"
            f"<h2>Diagnosis</h2><p>{diagnoses}</p>"
            f"<h2>Instructions</h2><p>{html.escape(str(summary.get('instructions') or ''))}</p>"
            f"<h2>Follow-up</h2><p>{html.escape(str(summary.get('follow_up_appointment') or ''))}</p>"
            "<h2>Prescriptions</h2><table border='1'><thead><tr>"
            "<th>No.</th><th>Medicine</th><th>Strength</th><th>Dosage</th>"
            "<th>Frequency</th><th>Route</th><th>Period</th><th>Remarks</th><th>Quantity</th>"
            f"</tr></thead><tbody>{medications}</tbody></table>"
            f"<h2>Lab report</h2><p>Vendor: {html.escape(str(summary.get('labs', {}).get('vendor') or ''))}</p>"
            f"<pre>{html.escape(str(summary.get('labs', {}).get('report') or ''))}</pre>"
            f"<h2>Bill details</h2><pre>{html.escape(json.dumps(bill, indent=2, ensure_ascii=False))}</pre>"
            f"<p>Risk: {html.escape(summary['risk_level'])} | "
            f"Release: {html.escape(summary['release_status'])}</p></html>",
            encoding="utf-8",
        )
        paths["summary_html"] = str(summary_html)
    if "pdf" in formats:
        summary_pdf = output_dir / "discharge_summary.pdf"
        prescription_rows = [[
            Paragraph(html.escape(title), getSampleStyleSheet()["BodyText"])
            for title in ("Medicine", "Strength", "Dosage", "Frequency", "Route", "Period")
        ]]
        for medication in summary.get("prescriptions", []):
            prescription_rows.append([
                Paragraph(html.escape(str(medication.get(field, ""))), getSampleStyleSheet()["BodyText"])
                for field in ("medicine_name", "strength", "dosage", "frequency", "route", "period")
            ])
        story: list[Any] = [
            Paragraph("Patient-friendly discharge summary", getSampleStyleSheet()["Title"]),
            Spacer(1, 0.15 * inch),
            Paragraph(html.escape(str(patient.get("patient_name") or "")), getSampleStyleSheet()["Heading2"]),
        ]
        summary_sections = (
            ("Patient details", " | ".join(
                f"{label}: {patient.get(field) or ''}"
                for label, field in (
                    ("ID", "patient_id"),
                    ("Age", "age"),
                    ("Gender", "gender"),
                    ("Address", "address"),
                )
            )),
            ("Admission", json.dumps(admission, ensure_ascii=False)),
            ("Diagnosis", "; ".join(map(str, summary.get(
                "patient_friendly_diagnosis", summary.get("diagnosis", [])
            )))),
            ("Instructions", str(summary.get("instructions") or "")),
            ("Follow-up", str(summary.get("follow_up_appointment") or "")),
            ("Laboratory report", str(summary.get("labs", {}).get("report") or "")),
            ("Bill details", json.dumps(bill, ensure_ascii=False)),
            ("Risk and release", (
                f"{summary['risk_level']} — {summary['release_status']}"
            )),
        )
        for heading, content in summary_sections:
            story.extend([
                Paragraph(html.escape(heading), getSampleStyleSheet()["Heading2"]),
                Paragraph(html.escape(content) or "Not provided", getSampleStyleSheet()["BodyText"]),
                Spacer(1, 0.08 * inch),
            ])
        story.extend([
            Paragraph("Prescriptions", getSampleStyleSheet()["Heading2"]),
            _pdf_table(prescription_rows),
        ])
        SimpleDocTemplate(str(summary_pdf), pagesize=letter).build(story)
        paths["summary_pdf"] = str(summary_pdf)
    return paths
