from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class MedicationRecord(BaseModel):
    model_config = ConfigDict(extra="allow")

    sl_no: str = ""
    medicine_name: str = ""
    strength: str = ""
    dosage: str = ""
    frequency: str = ""
    route: str = ""
    period: str = ""
    remarks: str = ""
    total_quantity: str = ""


class DischargeRecord(BaseModel):
    model_config = ConfigDict(extra="allow")

    patient_id: str | None = None
    patient_name: str | None = None
    age: int | str | None = None
    gender: str | None = None
    address: str | None = None
    admission_date: str | None = None
    discharge_date: str | None = None
    ward: str | None = None
    bed_no: str | None = None
    attending_physician: str | None = None
    consulting_doctors: list[str] = Field(default_factory=list)
    discharge_diagnosis: list[str] = Field(default_factory=list)
    medications: list[MedicationRecord] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)
    allergies_present: bool = False
    follow_up_appointment: str | None = None
    discharge_instructions: str | None = None
    service_line: str | None = None
    language: str = "en"
    discharge_ok: bool = False
    raw_text: str = ""


class LabReportRecord(BaseModel):
    model_config = ConfigDict(extra="allow")

    raw_text: str = ""
    language: str = "en"
    source_file: str | None = None


class BillRecord(BaseModel):
    model_config = ConfigDict(extra="allow")

    bill_id: str | None = None
    patient_id: str | None = None
    payment_status: str | None = None
    total_amount: str | int | float | None = None
    vendor_name: str | None = None
    currency: str | None = None
    language: str = "en"
    raw_text: str = ""
    source_file: str | None = None


class AuditFinding(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str
    weight: int = 0


class AuditReport(BaseModel):
    model_config = ConfigDict(extra="allow")

    patient_id: str
    generated_at: str
    trace_id: str
    rules_version: str
    risk_score: int
    risk_level: Literal["Low", "Medium", "High"]
    recommendation: str
    release_status: str
    auto_approved: bool
    human_approved: bool = False
    human_approval_eligible: bool = False
    human_approval_blockers: list[str] = Field(default_factory=list)
    human_review: dict[str, Any] | None = None
    missing_clinical_information: list[str] = Field(default_factory=list)
    discrepancies: list[AuditFinding] = Field(default_factory=list)
    translation_confidence: float
    translation_error: str | None = None
    translated_discharge_text: str = ""
    translated_lab_text: str = ""
    translated_bill_text: str = ""
    total_bill_amount: str | int | float | None = None
    payment_status: str = "UNKNOWN"
    audit_trail: list[dict[str, Any]] = Field(default_factory=list)
