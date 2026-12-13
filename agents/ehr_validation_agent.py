from __future__ import annotations

import os
import re
from typing import Any
import unicodedata
from datetime import datetime, timedelta

import requests

from agents.model_factory import load_environment


def fetch_ehr_record(patient_id: str) -> dict[str, Any]:
    load_environment()
    base_url = os.environ.get("MOCK_EHR_BASE_URL", "http://127.0.0.1:8001").rstrip("/")
    paths = {
        "patient": f"/ehr/patient/{patient_id}",
        "med_orders": f"/ehr/med_orders/{patient_id}",
        "labs": f"/ehr/labs/{patient_id}",
        "careplan": f"/ehr/careplan/{patient_id}",
        "allergies": f"/ehr/allergies/{patient_id}",
    }
    results: dict[str, Any] = {}
    for name, path in paths.items():
        response = requests.get(f"{base_url}{path}", timeout=10)
        response.raise_for_status()
        results[name] = response.json()
    patient = results["patient"]
    results["guidelines"] = {}
    for code in patient.get("primary_dx", []):
        response = requests.get(f"{base_url}/guidelines/pathway/{code}", timeout=10)
        if response.status_code == 404:
            continue
        response.raise_for_status()
        results["guidelines"][code] = response.json()
    return results


def canonical_medication(name: str) -> str:
    aliases = {
        "metformina": "metformin",
        "furosemida": "furosemide",
        "atorvastatina": "atorvastatin",
        "aspirina": "aspirin",
        "paracetamol": "acetaminophen",
        "amoxicilline": "amoxicillin",
        "amoxicillin clavulanate": "amoxicillin clavulanate",
    }
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    normalized = re.sub(r"[^a-z0-9]+", " ", plain.casefold()).strip()
    return aliases.get(normalized, normalized)


def _normalized_detail(value: Any, field: str) -> str:
    text = str(value or "").casefold().strip()
    if field == "frequency":
        compact = re.sub(r"[^a-z0-9]+", "", text)
        frequency_aliases = {
            "qd": "once daily",
            "od": "once daily",
            "daily": "once daily",
            "onceaday": "once daily",
            "bid": "twice daily",
            "twicedaily": "twice daily",
            "tid": "three times daily",
            "threetimesdaily": "three times daily",
            "qid": "four times daily",
            "fourtimesdaily": "four times daily",
            "qhs": "at bedtime",
        }
        text = frequency_aliases.get(compact, text)
        text = re.sub(r"\bprn\b", "as needed", text)
        text = re.sub(r"\bevery\s*(\d+)\s*hours?\b", r"q\1h", text)
        text = re.sub(r"\bq\s*(\d+)\s*h(?:ours?)?\b", r"q\1h", text)
    return re.sub(r"[^a-z0-9.]+", "", text)


def compare_medication_orders(
    discharge_meds: list[dict[str, Any]],
    ehr_orders: list[dict[str, Any]],
    rules: dict[str, Any],
) -> list[dict[str, Any]]:
    weights = rules.get("risk_scoring_matrix", {}).get("weights", {})
    discharge_by_name: dict[str, list[dict[str, Any]]] = {}
    ehr_by_name: dict[str, list[dict[str, Any]]] = {}
    for medication in discharge_meds:
        name = canonical_medication(str(medication.get("medicine_name", "")))
        if name:
            discharge_by_name.setdefault(name, []).append(medication)
    for order in ehr_orders:
        name = canonical_medication(str(order.get("name", "")))
        if name:
            ehr_by_name.setdefault(name, []).append(order)

    findings: list[dict[str, Any]] = []
    for name in sorted(ehr_by_name.keys() - discharge_by_name.keys()):
        findings.append(
            {
                "type": "medication_omission",
                "medication": name,
                "weight": weights.get("medication_omission", 3),
            }
        )
    for name in sorted(discharge_by_name.keys() - ehr_by_name.keys()):
        findings.append(
            {
                "type": "medication_added",
                "medication": name,
                "weight": weights.get("medication_added", 4),
            }
        )

    for name in sorted(discharge_by_name.keys() & ehr_by_name.keys()):
        for medication, order in zip(discharge_by_name[name], ehr_by_name[name]):
            comparisons = (
                ("strength", medication.get("strength"), order.get("strength") or order.get("dose")),
                ("dosage", medication.get("dosage"), order.get("dosage")),
                ("frequency", medication.get("frequency"), order.get("frequency")),
                ("route", medication.get("route"), order.get("route")),
                ("period", medication.get("period"), order.get("period") or order.get("duration")),
            )
            for field, discharge_value, ehr_value in comparisons:
                if (
                    discharge_value
                    and ehr_value
                    and _normalized_detail(discharge_value, field)
                    != _normalized_detail(ehr_value, field)
                ):
                    findings.append(
                        {
                            "type": "medication_detail_conflict",
                            "medication": name,
                            "field": field,
                            "discharge_value": str(discharge_value),
                            "ehr_value": str(ehr_value),
                            "weight": weights.get("medication_detail_conflict", 4),
                        }
                    )
    return findings


def validate_guidelines(
    discharge: dict[str, Any],
    ehr: dict[str, Any],
    rules: dict[str, Any],
) -> list[dict[str, Any]]:
    weights = rules.get("risk_scoring_matrix", {}).get("weights", {})
    medication_classes = {
        str(key).casefold(): [canonical_medication(str(item)) for item in values]
        for key, values in rules.get("guideline_medication_classes", {}).items()
    }
    prescribed_names = [
        canonical_medication(str(item.get("medicine_name", "")))
        for item in discharge.get("medications", [])
        if item.get("medicine_name")
    ]
    findings: list[dict[str, Any]] = []
    for code, guideline in ehr.get("guidelines", {}).items():
        for essential in guideline.get("essential_meds", []):
            requirement = str(essential)
            normalized = canonical_medication(requirement)
            accepted = medication_classes.get(requirement.casefold(), [normalized])
            if not any(
                prescribed == candidate or candidate in prescribed
                for prescribed in prescribed_names
                for candidate in accepted
            ):
                findings.append(
                    {
                        "type": "guideline_medication_missing",
                        "diagnosis_code": code,
                        "medication": requirement,
                        "weight": weights.get("guideline_medication_missing", 4),
                    }
                )

        appointment = str(discharge.get("follow_up_appointment") or "")
        required_followup = str(guideline.get("required_followup") or "")
        if not appointment or not required_followup:
            continue
        parts = re.match(r"(.+?)\s+within\s+(\d+)\s+days?", required_followup, re.I)
        if not parts:
            continue
        specialty, window = parts.group(1).strip().casefold(), int(parts.group(2))
        appointment_lower = appointment.casefold()
        specialty_aliases = {
            "pcp": ("pcp", "primary care", "family doctor", "general practitioner"),
            "surgery": ("surgery", "surgeon"),
            "cardiology": ("cardiology", "cardiologist"),
            "endocrinology": ("endocrinology", "endocrinologist"),
            "pulmonology": ("pulmonology", "pulmonologist", "pulmonary"),
        }
        accepted_terms = specialty_aliases.get(specialty, (specialty,))
        if not any(term in appointment_lower for term in accepted_terms):
            findings.append(
                {
                    "type": "guideline_followup_mismatch",
                    "diagnosis_code": code,
                    "required_followup": required_followup,
                    "appointment": appointment,
                    "reason": "required specialty is not documented",
                    "weight": weights.get("guideline_followup_mismatch", 2),
                }
            )
            continue

        appointment_date = re.search(r"\b\d{4}-\d{2}-\d{2}\b", appointment)
        discharge_date = discharge.get("discharge_date")
        if appointment_date and discharge_date:
            try:
                appointment_day = datetime.strptime(appointment_date.group(), "%Y-%m-%d").date()
                discharge_day = datetime.strptime(str(discharge_date)[:10], "%Y-%m-%d").date()
            except ValueError:
                appointment_day = None
                discharge_day = None
            if (
                appointment_day is None
                or discharge_day is None
                or appointment_day <= discharge_day
                or appointment_day > discharge_day + timedelta(days=window)
            ):
                findings.append(
                    {
                        "type": "guideline_followup_mismatch",
                        "diagnosis_code": code,
                        "required_followup": required_followup,
                        "appointment": appointment,
                        "reason": "appointment date is invalid or outside the required time window",
                        "weight": weights.get("guideline_followup_mismatch", 2),
                    }
                )
        else:
            relative_days = re.search(
                r"\b(?:within|in)\s+(\d+)\s+days?\b", appointment_lower
            )
            reason = None
            if relative_days and int(relative_days.group(1)) > window:
                reason = "documented follow-up is outside the required time window"
            elif not relative_days:
                reason = "required follow-up time window is not documented"
            if reason:
                findings.append(
                    {
                        "type": "guideline_followup_mismatch",
                        "diagnosis_code": code,
                        "required_followup": required_followup,
                        "appointment": appointment,
                        "reason": reason,
                        "weight": weights.get("guideline_followup_mismatch", 2),
                    }
                )
    return findings
