from __future__ import annotations

import json
import re
import shutil
import subprocess
import base64
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agents.model_factory import get_model
from agents.personas import system_prompt
from agents.schemas import BillRecord, DischargeRecord


def _read_ocr_sidecar(path: Path) -> str | None:
    candidates = [
        path.with_name(path.name + ".ocr.txt"),
        path.with_suffix(".ocr.txt"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8", errors="replace")
    return None


def extract_document(path: Path) -> tuple[str, dict[str, Any] | None]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        raw_text = data.pop("raw_text", "")
        return raw_text or json.dumps(data, ensure_ascii=False, indent=2), data
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="replace"), None
    if suffix == ".pdf":
        import pdfplumber

        with pdfplumber.open(path) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages).strip()
        if not text:
            text = _read_ocr_sidecar(path) or ""
        if not text:
            raise ValueError(f"No readable text or OCR sidecar found for {path.name}")
        return text, None
    if suffix == ".docx":
        from docx import Document

        document = Document(path)
        parts = [paragraph.text for paragraph in document.paragraphs]
        for table in document.tables:
            parts.extend(" | ".join(cell.text for cell in row.cells) for row in table.rows)
        return "\n".join(parts), None
    if suffix in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
        text = _read_ocr_sidecar(path)
        if text:
            return text, None
        if shutil.which("tesseract"):
            result = subprocess.run(
                ["tesseract", str(path), "stdout"],
                check=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            return result.stdout, None
        try:
            model = get_model("vision")
        except RuntimeError as error:
            raise RuntimeError(
                f"OCR sidecar is missing for {path.name}; install Tesseract OCR "
                "or configure OPENAI_BASE_URL and OPENAI_API_KEY in .env for image extraction."
            ) from error
        mime_type = "image/png" if suffix == ".png" else f"image/{suffix.lstrip('.')}"
        image_data = base64.b64encode(path.read_bytes()).decode("ascii")
        response = model.invoke(
            [
                SystemMessage(
                    content=(
                        system_prompt("clinical_extractor")
                    )
                ),
                HumanMessage(
                    content=[
                        {"type": "text", "text": "Transcribe this clinical document."},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime_type};base64,{image_data}"
                            },
                        },
                    ]
                ),
            ]
        )
        return str(response.content), None
    raise ValueError(f"Unsupported clinical document format: {path.suffix}")


def _label(text: str, *labels: str) -> str | None:
    label_pattern = "|".join(re.escape(label) for label in labels)
    match = re.search(
        rf"^\s*(?:{label_pattern})\s*:\s*(.*?)\s*$",
        text,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    return match.group(1).strip() if match else None


def _section(text: str, *titles: str) -> str:
    text = "\n".join(
        line for line in text.splitlines()
        if not re.fullmatch(r"\s*[-=]{3,}\s*", line)
    )
    title_pattern = "|".join(re.escape(title) for title in titles)
    match = re.search(
        rf"^\s*(?i:{title_pattern})\s*$([\s\S]*?)(?=^\s*(?:[-=]{{3,}}|[A-Z][A-Z &/()'-]{{4,}})\s*$|\Z)",
        text,
        flags=re.MULTILINE,
    )
    return match.group(1).strip() if match else ""


def _prescriptions(text: str) -> list[dict[str, str]]:
    medications: list[dict[str, str]] = []
    seen: set[tuple[str, ...]] = set()
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) < 9 or not cells[0].isdigit():
            continue
        row = tuple(cells[:9])
        key = tuple(value.casefold() for value in row[1:])
        if key in seen:
            continue
        seen.add(key)
        medications.append(
            {
                "sl_no": row[0],
                "medicine_name": row[1],
                "strength": row[2],
                "dosage": row[3],
                "frequency": row[4],
                "route": row[5],
                "period": row[6],
                "remarks": row[7],
                "total_quantity": row[8],
            }
        )
    return medications


def _medication_lines(text: str) -> list[dict[str, str]]:
    section = _section(text, "DISCHARGE MEDICATIONS", "DISCHARGE PRESCRIPTIONS")
    medications = []
    frequency_pattern = re.compile(
        r"\b(?:q\d+\s*h(?:\s*PRN)?|BID|TID|QID|QD|QHS)(?:\s*x\s*\d+\s*days?)?\b",
        re.IGNORECASE,
    )
    for line in section.splitlines():
        match = re.match(r"^\s*(\d+)[.)]\s*(.+?)\s*$", line)
        if not match:
            continue
        sl_no, details = match.groups()
        frequency = frequency_pattern.search(details)
        before_frequency = details[:frequency.start()].strip() if frequency else details
        frequency_text = frequency.group(0) if frequency else ""
        strength_match = re.search(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|iu)\b", before_frequency, re.I)
        strength = strength_match.group(0) if strength_match else ""
        if strength_match:
            before_frequency = before_frequency[:strength_match.start()] + before_frequency[strength_match.end():]
        dosage_match = re.search(
            r"\b\d+\s*(?:tablet|tablets|tab|tabs|puff|puffs|capsule|capsules)\b",
            before_frequency,
            re.I,
        )
        dosage = dosage_match.group(0) if dosage_match else ""
        if dosage_match:
            before_frequency = before_frequency[:dosage_match.start()] + before_frequency[dosage_match.end():]
        medicine_name = re.sub(r"\s+", " ", before_frequency).strip(" ,-")
        medications.append(
            {
                "sl_no": sl_no,
                "medicine_name": medicine_name,
                "strength": strength,
                "dosage": dosage,
                "frequency": frequency_text,
                "route": "",
                "period": "",
                "remarks": "",
                "total_quantity": "",
            }
        )
    return medications


def parse_discharge(text: str, structured: dict[str, Any] | None) -> dict[str, Any]:
    data = dict(structured or {})
    diagnoses_section = _section(
        text, "DISCHARGE DIAGNOSIS", "DISCHARGE DIAGNOSES", "DIAGNOSIS"
    )
    diagnosis = data.get("discharge_diagnosis")
    if not diagnosis:
        diagnosis = [
            re.sub(r"^\s*\d+[.)]\s*", "", line).strip(" -*")
            for line in diagnoses_section.splitlines()
            if line.strip() and not re.fullmatch(r"[-= ]+", line.strip())
        ]

    allergies_section = _section(text, "ALLERGIES", "ALLERGY")
    allergies = data.get("allergies")
    allergies_present = allergies is not None or bool(allergies_section)
    if allergies is None and allergies_section:
        allergies = [
            item.strip(" -*")
            for item in allergies_section.splitlines()
            if item.strip() and item.strip(" -*").casefold() not in {
                "none", "n/a", "no known drug allergies", "nkda"
            }
        ]

    medications = data.get("medications") or _prescriptions(text) or _medication_lines(text)
    if isinstance(medications, list):
        medications = [
            {
                "sl_no": str(med.get("sl_no", index)),
                "medicine_name": str(med.get("medicine_name", med.get("name", ""))),
                "strength": str(med.get("strength", "")),
                "dosage": str(med.get("dosage", "")),
                "frequency": str(med.get("frequency", "")),
                "route": str(med.get("route", "")),
                "period": str(med.get("period", "")),
                "remarks": str(med.get("remarks", "")),
                "total_quantity": str(med.get("total_quantity", "")),
            }
            for index, med in enumerate(medications, start=1)
            if isinstance(med, dict)
        ]

    consulting = data.get("consulting_doctors")
    if isinstance(consulting, str):
        consulting = [name.strip() for name in re.split(r"[;,]", consulting) if name.strip()]

    fields = {
        "patient_id": data.get("patient_id") or _label(text, "Patient ID"),
        "patient_name": data.get("patient_name") or _label(text, "Patient Name"),
        "age": data.get("age") or _label(text, "Age"),
        "gender": data.get("gender") or _label(text, "Gender", "Sex"),
        "address": data.get("address") or _label(text, "Address"),
        "admission_date": data.get("admission_date") or _label(text, "Admission Date"),
        "discharge_date": data.get("discharge_date") or _label(text, "Discharge Date"),
        "ward": data.get("ward") or _label(text, "Ward"),
        "bed_no": data.get("bed_no") or _label(text, "Bed No.", "Bed No"),
        "attending_physician": data.get("attending_physician")
        or _label(text, "Attending Physician"),
        "consulting_doctors": consulting or _label(text, "Consulting Doctors") or [],
        "discharge_diagnosis": diagnosis or [],
        "medications": medications or [],
        "allergies": allergies or [],
        "allergies_present": allergies_present,
        "follow_up_appointment": data.get("follow_up_appointment")
        or _label(text, "Follow-up Appointment", "Follow Up Appointment", "Follow Up")
        or _section(text, "FOLLOW-UP APPOINTMENT", "FOLLOW UP APPOINTMENT", "FOLLOW UP"),
        "discharge_instructions": data.get("discharge_instructions")
        or _section(text, "DISCHARGE INSTRUCTIONS", "INSTRUCTIONS"),
        "service_line": data.get("service_line") or _label(text, "Service Line"),
        "language": data.get("language")
        or _label(
            text,
            "Language of Record",
            "Report Language",
            "Idioma del Registro",
            "Sprache der Akte",
            "Langue du dossier",
            "रिकॉर्ड की भाषा",
        )
        or ("hi" if re.search(r"[\u0900-\u097f]", text) else None)
        or "en",
        "discharge_ok": data.get("discharge_ok"),
        "raw_text": text,
    }

    if fields["discharge_ok"] is None:
        value = _label(text, "Discharge OK", "Discharge Approved")
        fields["discharge_ok"] = value.casefold() in {"yes", "true", "1"} if value else False
    if isinstance(fields["discharge_diagnosis"], str):
        fields["discharge_diagnosis"] = [fields["discharge_diagnosis"]]
    if isinstance(fields["allergies"], str):
        fields["allergies"] = [fields["allergies"]]
    if isinstance(fields["consulting_doctors"], str):
        fields["consulting_doctors"] = [
            name.strip() for name in re.split(r"[;,]", fields["consulting_doctors"]) if name.strip()
        ]
    return DischargeRecord.model_validate(fields).model_dump()


def read_bill(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    text, structured = extract_document(path)
    if structured is not None:
        structured.setdefault("source_file", path.name)
        return BillRecord.model_validate(structured).model_dump()
    result: dict[str, Any] = {"raw_text": text, "source_file": path.name}
    for key, labels in {
        "bill_id": ("Bill ID", "ID de Factura", "बिल आईडी"),
        "patient_id": ("Patient ID", "ID del Paciente", "रोगी आईडी"),
        "payment_status": ("Payment Status", "Estado de Pago", "भुगतान स्थिति"),
        "total_amount": (
            "Total Amount", "Total Due", "Total", "TOTAL A PAGAR", "कुल देय"
        ),
        "vendor_name": ("Vendor", "Hospital", "Proveedor"),
        "currency": ("Currency", "Moneda", "मुद्रा"),
        "due_date": ("Due Date", "Fecha de Vencimiento", "देय तिथि"),
    }.items():
        result[key] = _label(text, *labels)
    result["language"] = _label(
        text,
        "Language of Record",
        "Report Language",
        "Language",
        "Idioma",
        "भाषा",
    ) or ("hi" if re.search(r"[\u0900-\u097f]", text) else "en")
    return BillRecord.model_validate(result).model_dump()
