from __future__ import annotations

from typing import Any


def find_required_gaps(discharge: dict[str, Any], rules: dict[str, Any]) -> list[str]:
    gaps = []
    for field in rules.get("mandatory_clinical_fields", []):
        value = discharge.get(field)
        if field == "allergies":
            missing = not discharge.get("allergies_present", False)
        elif field == "medications":
            missing = not value
        elif field == "consulting_doctors":
            missing = not value
        else:
            missing = value is None or value == "" or value == []
        if missing:
            gaps.append(field)
    for index, medication in enumerate(discharge.get("medications", []), start=1):
        missing_fields = [
            field
            for field in rules.get("mandatory_prescription_fields", [])
            if not str(medication.get(field, "")).strip()
            or str(medication.get(field, "")).strip() == "-"
        ]
        if missing_fields:
            gaps.append(f"prescription {index}: {', '.join(missing_fields)}")
    return gaps
