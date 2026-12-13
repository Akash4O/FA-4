from __future__ import annotations

import hashlib
import json
import logging
import operator
import re
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Annotated, Any, TypedDict

import yaml
from langgraph.graph import END, StateGraph
from logging.handlers import RotatingFileHandler

from agents.completeness_agent import find_required_gaps
from agents.ehr_validation_agent import (
    canonical_medication,
    compare_medication_orders,
    fetch_ehr_record,
    validate_guidelines,
)
from agents.extractor_agent import (
    extract_document,
    parse_discharge,
    read_bill,
)
from agents.monitor_agent import find_patient_document, patient_ids
from agents.model_factory import load_environment
from agents.reporting_agent import write_reports
from agents.schemas import AuditReport, LabReportRecord
from agents.translation_normalization_agent import (
    language_code,
    translate_and_normalize,
    translate_text,
)

_LOGGER_CONFIG_LOCK = Lock()


class WorkflowState(TypedDict, total=False):
    patient_id: str
    project_root: Path
    corrections: dict[str, Any]
    rules: dict[str, Any]
    discharge: dict[str, Any]
    lab_report: dict[str, Any]
    bill: dict[str, Any]
    ehr: dict[str, Any]
    translation_confidence: float
    translation_error: str
    translation_text: str
    source_structured: bool
    completeness_gaps: list[str]
    audit_report: dict[str, Any]
    summary: dict[str, Any]
    output_paths: dict[str, str]
    human_review: dict[str, Any]
    tool_calls: Annotated[list[dict[str, Any]], operator.add]


def load_rules(project_root: Path) -> dict[str, Any]:
    rules_path = project_root / "configs" / "rules.yaml"
    with rules_path.open(encoding="utf-8") as file:
        rules = yaml.safe_load(file)
    if not isinstance(rules, dict):
        raise ValueError(f"Invalid rules configuration: {rules_path}")
    return rules


def _diagnosis_codes(discharge: dict[str, Any], rules: dict[str, Any]) -> set[str]:
    code_map = rules.get("normalization_standards", {}).get("icd10_map", {})
    codes = set()
    for diagnosis in discharge.get("discharge_diagnosis", []):
        text = str(diagnosis)
        codes.update(re.findall(r"\b[A-Z]\d{2}(?:\.\d{1,2})?\b", text.upper()))
        for name, code in code_map.items():
            if name.casefold() in text.casefold():
                codes.add(code.upper())
    return codes


def _validation_findings(state: WorkflowState) -> tuple[list[dict[str, Any]], list[str]]:
    discharge = state["discharge"]
    rules = state["rules"]
    ehr = state["ehr"]
    policy = rules.get("clinical_validation_policies", {})
    weights = rules.get("risk_scoring_matrix", {}).get("weights", {})
    findings: list[dict[str, Any]] = []
    gaps = find_required_gaps(discharge, rules)

    for gap in gaps:
        if gap.startswith("prescription ") or gap in {"address", "gender"}:
            continue
        findings.append(
            {"type": "missing_mandatory_field", "field": gap, "weight": weights.get("missing_mandatory_field", 3)}
        )
    if "address" in gaps:
        findings.append({"type": "missing_address", "weight": weights.get("missing_address", 1)})
    if "gender" in gaps:
        findings.append({"type": "missing_gender", "weight": weights.get("missing_gender", 1)})
    if any(gap.startswith("prescription ") for gap in gaps):
        findings.append(
            {
                "type": "incomplete_prescription_fields",
                "field": "medications",
                "weight": weights.get("incomplete_prescription_fields", 4),
            }
        )

    ehr_orders = ehr["med_orders"].get("med_orders", [])
    findings.extend(
        compare_medication_orders(discharge.get("medications", []), ehr_orders, rules)
    )
    findings.extend(validate_guidelines(discharge, ehr, rules))
    ehr_names = {
        canonical_medication(order.get("name", ""))
        for order in ehr_orders
        if order.get("name")
    }

    high_risk = {name.casefold() for name in policy.get("high_risk_meds_need_counseling", [])}
    allergies = [str(value).casefold() for value in discharge.get("allergies", [])]
    allergies.extend(
        str(value).casefold()
        for value in ehr.get("allergies", {}).get("allergies", [])
    )
    for medication in discharge.get("medications", []):
        name = canonical_medication(medication.get("medicine_name", ""))
        if policy.get("allergy_must_not_match_prescription", True) and any(
            ("penicillin" in allergy and "amoxicillin" in name)
            or allergy.replace(" drugs", "") in name
            for allergy in allergies
        ):
            findings.append(
                {
                    "type": "allergy_contradiction",
                    "medication": medication.get("medicine_name"),
                    "allergies": sorted(set(allergies)),
                    "weight": weights.get("allergy_contradiction", 8),
                }
            )
        if name in high_risk and name not in ehr_names:
            findings.append(
                {
                    "type": "high_risk_med_missing_in_ehr",
                    "medication": medication.get("medicine_name"),
                    "weight": weights.get("high_risk_med_missing_in_ehr", 9),
                }
            )
        if name in high_risk and not re.search(
            r"counsel|advised|education|teach", discharge.get("raw_text", ""), re.I
        ):
            findings.append(
                {
                    "type": "high_risk_med_no_counseling",
                    "medication": medication.get("medicine_name"),
                    "weight": weights.get("high_risk_med_no_counseling", 4),
                }
            )

    diagnosis_codes = _diagnosis_codes(discharge, rules)
    ehr_codes = {str(code).upper() for code in ehr["patient"].get("primary_dx", [])}
    if diagnosis_codes and not diagnosis_codes.intersection(ehr_codes):
        findings.append({"type": "diagnosis_mismatch", "weight": weights.get("diagnosis_mismatch", 4)})
    care_plan = ehr["careplan"].get("care_plan", {})
    if care_plan.get("followup_required") and not discharge.get("follow_up_appointment"):
        findings.append({"type": "followup_missing", "weight": weights.get("followup_missing", 2)})

    service_line = " ".join(
        str(value or "")
        for value in (discharge.get("service_line"), ehr["patient"].get("service_line"))
    ).casefold()
    for marker, finding_type, enabled in (
        ("pediatr", "service_line_pediatric", policy.get("pediatric_always_hitl")),
        ("obstetric", "service_line_obstetric", policy.get("obstetric_always_hitl")),
        ("obstetricia", "service_line_obstetric", policy.get("obstetric_always_hitl")),
        ("oncolog", "service_line_oncology", policy.get("oncology_always_hitl")),
    ):
        if enabled and marker in service_line and not any(
            item["type"] == finding_type for item in findings
        ):
            findings.append({"type": finding_type, "weight": 0})

    lab_text = state.get("lab_report", {}).get("raw_text", "").casefold()
    discharge_text = discharge.get("raw_text", "").casefold()
    for lab in ehr["labs"].get("labs", []):
        action = str(lab.get("action_in_ehr", "")).casefold()
        test = str(lab.get("test", "")).casefold()
        if lab.get("abnormal") and action and not (
            action in lab_text or test in lab_text or action in discharge_text or test in discharge_text
        ):
            findings.append(
                {
                    "type": "abnormal_lab_unresolved",
                    "test": lab.get("test"),
                    "weight": weights.get("abnormal_lab_unresolved", 3),
                }
            )
    if state.get("translation_confidence", 1.0) < rules.get("quality_thresholds", {}).get(
        "translation_confidence_min", 0.70
    ):
        findings.append(
            {
                "type": "low_translation_confidence",
                "guardrail": "translation_confidence_below_threshold",
                "weight": weights.get("low_translation_confidence", 3),
            }
        )
    bill_status = str(state.get("bill", {}).get("payment_status", "")).upper()
    if (
        rules.get("business_rules", {}).get("bill_must_be_paid_before_release", True)
        and bill_status not in {"PAID", "SETTLED"}
        and discharge.get("discharge_ok")
    ):
        findings.append(
            {
                "type": "bill_unpaid_with_discharge_ok",
                "weight": weights.get("bill_unpaid_with_discharge_ok", 5),
                "payment_status": bill_status or "UNKNOWN",
            }
        )
    if not discharge.get("discharge_ok"):
        findings.append({"type": "doctor_discharge_not_approved", "weight": 9})
    return findings, gaps


def _build_summary(state: WorkflowState, risk_level: str, release_status: str) -> dict[str, Any]:
    discharge = state["discharge"]
    diagnoses = discharge.get("discharge_diagnosis", [])
    patient_friendly_terms = state["rules"].get("patient_friendly_terms", {})
    friendly_diagnoses = []
    for diagnosis in diagnoses:
        friendly = str(diagnosis)
        for term, explanation in sorted(
            patient_friendly_terms.items(), key=lambda item: len(item[0]), reverse=True
        ):
            friendly = re.sub(
                re.escape(str(term)),
                lambda match: f"{match.group(0)} ({explanation})",
                friendly,
                count=1,
                flags=re.IGNORECASE,
            )
        friendly_diagnoses.append(friendly)
    return {
        "patient": {key: discharge.get(key) for key in (
            "patient_id", "patient_name", "age", "gender", "address"
        )},
        "admission": {key: discharge.get(key) for key in (
            "admission_date", "discharge_date", "ward", "bed_no", "service_line"
        )},
        "doctors": {
            "attending_physician": discharge.get("attending_physician"),
            "consulting_doctors": discharge.get("consulting_doctors"),
        },
        "diagnosis": diagnoses,
        "patient_friendly_diagnosis": friendly_diagnoses,
        "instructions": discharge.get("discharge_instructions"),
        "follow_up_appointment": discharge.get("follow_up_appointment"),
        "prescriptions": discharge.get("medications", []),
        "labs": {
            "vendor": state.get("lab_report", {}).get("vendor_name"),
            "report": state.get("lab_report", {}).get("raw_text", ""),
        },
        "bill": state.get("bill", {}),
        "risk_level": risk_level,
        "release_status": release_status,
    }


def _extract_node(state: WorkflowState) -> dict[str, Any]:
    inbox = state["project_root"] / "data" / "incoming"
    doctor_path = find_patient_document(inbox / "doctor_reports", state["patient_id"])
    if doctor_path is None:
        raise FileNotFoundError(f"No doctor report found for {state['patient_id']}")
    doctor_text, structured = extract_document(doctor_path)
    discharge = parse_discharge(doctor_text, structured)
    discharge["source_file"] = doctor_path.name

    lab_path = find_patient_document(inbox / "lab_reports", state["patient_id"])
    if lab_path:
        lab_text, lab_data = extract_document(lab_path)
        lab_report = dict(lab_data or {})
        lab_report.update({"raw_text": lab_text, "source_file": lab_path.name})
        vendor_match = re.search(r"^\s*(?:Performing Lab|Laboratory|Lab Vendor)\s*:\s*(.+)$", lab_text, re.I | re.M)
        if vendor_match:
            lab_report["vendor_name"] = vendor_match.group(1).strip()
        language_match = re.search(
            r"^\s*(?:Report Language|Language of Record|Idioma del Registro|"
            r"Sprache der Akte|Langue du dossier)\s*:\s*(.+)$",
            lab_text,
            re.I | re.M,
        )
        lab_report.setdefault(
            "language", language_match.group(1).strip() if language_match else "en"
        )
    else:
        lab_report = {}
    lab_report = LabReportRecord.model_validate(lab_report).model_dump()

    bill_path = find_patient_document(inbox / "bills", state["patient_id"])
    bill = read_bill(bill_path)
    return {
        "discharge": discharge,
        "lab_report": lab_report,
        "bill": bill,
        "source_structured": structured is not None,
        "tool_calls": [
            {"tool": "clinical_watcher", "result": "found doctor, lab, and bill records"},
            {"tool": "clinical_data_harvester", "doctor_file": doctor_path.name},
        ],
    }


def _translation_node(state: WorkflowState) -> dict[str, Any]:
    discharge = state["discharge"]
    normalized, translated_text, confidence, error = translate_and_normalize(
        discharge, state["rules"]
    )
    if not state.get("source_structured") and confidence > 0 and language_code(
        discharge.get("language")
    ) not in {"en", "eng"}:
        translated_record = parse_discharge(translated_text, None)
        for field in (
            "patient_id",
            "patient_name",
            "age",
            "gender",
            "address",
            "admission_date",
            "discharge_date",
            "ward",
            "bed_no",
            "attending_physician",
            "consulting_doctors",
            "discharge_diagnosis",
            "medications",
            "allergies",
            "allergies_present",
            "follow_up_appointment",
            "discharge_instructions",
            "service_line",
            "discharge_ok",
        ):
            value = translated_record.get(field)
            if value not in (None, "", []):
                normalized[field] = value
        normalized["raw_text"] = discharge.get("raw_text", "")

    lab_report = dict(state.get("lab_report", {}))
    lab_confidence = 1.0
    lab_error = None
    lab_text = str(lab_report.get("raw_text", ""))
    if lab_text:
        lab_language = language_code(str(lab_report.get("language") or "en"))
        translated_lab, lab_confidence, _, lab_error = translate_text(
            lab_text,
            lab_language,
            state["rules"].get("normalization_standards", {}),
        )
        lab_report["source_text"] = lab_text
        if lab_confidence > 0:
            lab_report["raw_text"] = translated_lab

    bill = dict(state.get("bill", {}))
    bill_confidence = 1.0
    bill_error = None
    bill_text = str(bill.get("raw_text", ""))
    bill_language = language_code(str(bill.get("language") or "en"))
    bill_fields = {
        key: value
        for key, value in bill.items()
        if key not in {"raw_text", "source_file"}
    }
    if bill_text or (bill_fields and bill_language not in {"en", "eng"}):
        translated_bill, bill_confidence, translated_bill_fields, bill_error = translate_text(
            bill_text,
            bill_language,
            state["rules"].get("normalization_standards", {}),
            bill_fields,
        )
        if bill_confidence > 0:
            if bill_text:
                bill["source_text"] = bill_text
                bill["raw_text"] = translated_bill
            if translated_bill_fields:
                bill.update(translated_bill_fields)

    translation_errors = [
        f"{label}: {message}"
        for label, message in (
            ("discharge", error),
            ("lab", lab_error),
            ("bill", bill_error),
        )
        if message
    ]
    return {
        "discharge": normalized,
        "lab_report": lab_report,
        "bill": bill,
        "translation_text": translated_text,
        "translation_confidence": min(confidence, lab_confidence, bill_confidence),
        "translation_error": "; ".join(translation_errors) or None,
        "tool_calls": [
            {
                "tool": "medical_lang_bridge",
                "discharge_confidence": confidence,
                "lab_confidence": lab_confidence,
                "bill_confidence": bill_confidence,
            }
        ],
    }


def _completeness_node(state: WorkflowState) -> dict[str, Any]:
    discharge = dict(state["discharge"])
    corrections = state.get("corrections", {})
    for field in ("discharge_diagnosis", "follow_up_appointment", "medications"):
        if field in corrections:
            discharge[field] = corrections[field]
    return {
        "discharge": discharge,
        "completeness_gaps": find_required_gaps(discharge, state["rules"]),
        "tool_calls": [
            {"tool": "clinical_rules_engine", "result": "completeness rules loaded from rules.yaml"}
        ],
    }


def _ehr_node(state: WorkflowState) -> dict[str, Any]:
    ehr = fetch_ehr_record(state["patient_id"])
    return {
        "ehr": ehr,
        "tool_calls": [
            {"tool": "ehr_validation", "endpoints_checked": [
                "/ehr/patient/{patient_id}",
                "/ehr/med_orders/{patient_id}",
                "/ehr/labs/{patient_id}",
                "/ehr/careplan/{patient_id}",
                "/ehr/allergies/{patient_id}",
                "/guidelines/pathway/{diagnosis_code}",
            ]}
        ],
    }


def _report_node(state: WorkflowState) -> dict[str, Any]:
    findings, missing_fields = _validation_findings(state)
    for finding in findings:
        evidence = [state["discharge"].get("source_file")]
        ehr_endpoints = []
        finding_type = finding.get("type")
        if finding_type in {
            "medication_omission",
            "medication_added",
            "medication_detail_conflict",
        }:
            ehr_endpoints.append(f"/ehr/med_orders/{state['patient_id']}")
        elif finding_type == "allergy_contradiction":
            ehr_endpoints.append(f"/ehr/allergies/{state['patient_id']}")
        elif finding_type == "diagnosis_mismatch":
            ehr_endpoints.append(f"/ehr/patient/{state['patient_id']}")
        elif finding_type == "followup_missing":
            ehr_endpoints.append(f"/ehr/careplan/{state['patient_id']}")
        elif finding_type in {
            "guideline_medication_missing",
            "guideline_followup_mismatch",
        }:
            diagnosis_code = finding.get("diagnosis_code")
            if diagnosis_code:
                ehr_endpoints.append(f"/guidelines/pathway/{diagnosis_code}")
        elif finding_type == "abnormal_lab_unresolved":
            ehr_endpoints.append(f"/ehr/labs/{state['patient_id']}")
        if finding.get("type") == "abnormal_lab_unresolved":
            evidence.append(state.get("lab_report", {}).get("source_file"))
        if finding.get("type") == "bill_unpaid_with_discharge_ok":
            evidence.append(state.get("bill", {}).get("source_file"))
        finding["evidence_references"] = {
            "files": [value for value in evidence if value],
            "ehr_endpoints": ehr_endpoints,
        }
    score = sum(int(item.get("weight", 0)) for item in findings)
    thresholds = state["rules"].get("risk_scoring_matrix", {}).get("thresholds", {})
    risk_level = "Low" if score <= thresholds.get("low_max", 2) else (
        "Medium" if score <= thresholds.get("medium_max", 8) else "High"
    )
    recommendation = state["rules"].get("reporting", {}).get("recommendations", {}).get(
        risk_level.lower(), "Needs Review"
    )
    hard_guards = set(
        state["rules"].get("risk_scoring_matrix", {}).get("hitl_hard_guardrails", [])
    )
    guarded = any(
        item["type"] in hard_guards or item.get("guardrail") in hard_guards
        for item in findings
    )
    if guarded and risk_level == "Low":
        recommendation = state["rules"].get("reporting", {}).get(
            "recommendations", {}
        ).get("medium", "Needs Review")
    required_gaps = find_required_gaps(state["discharge"], state["rules"])
    business_rules = state["rules"].get("business_rules", {})
    paid = str(state.get("bill", {}).get("payment_status", "")).upper() in {
        "PAID",
        "SETTLED",
    }
    discharge_ok = bool(state["discharge"].get("discharge_ok"))
    require_paid = business_rules.get("bill_must_be_paid_before_release", True)
    auto_approved = (
        risk_level == "Low"
        and not guarded
        and not required_gaps
        and (not require_paid or paid)
        and discharge_ok
    )
    human_approval_blockers = []
    if risk_level != "Medium":
        human_approval_blockers.append("Manual approval is limited to Medium-risk cases.")
    if guarded:
        human_approval_blockers.append("One or more hard guardrails remain unresolved.")
    if required_gaps:
        human_approval_blockers.append("Required clinical or prescription fields are incomplete.")
    if require_paid and not paid:
        human_approval_blockers.append("The bill is not marked paid or settled.")
    if not discharge_ok:
        human_approval_blockers.append("The discharge has not been approved by the treating clinician.")
    human_approval_eligible = not human_approval_blockers
    review_input = state.get("human_review")
    human_review_record = None
    human_approved = False
    if review_input is not None:
        decision = str(review_input.get("decision", "")).casefold()
        reviewer = str(review_input.get("reviewer", "")).strip()
        notes = str(review_input.get("notes", "")).strip()
        if decision not in {"approve", "request_changes", "escalate"}:
            raise ValueError("HITL decision must be approve, request_changes, or escalate.")
        if not reviewer or not notes:
            raise ValueError("HITL review requires a reviewer name and review notes.")
        if decision == "approve":
            human_approved = human_approval_eligible
            review_status = "approved" if human_approved else "approval_blocked"
        elif decision == "request_changes":
            auto_approved = False
            review_status = "changes_requested"
        else:
            auto_approved = False
            review_status = "escalated"
        human_review_record = {
            "decision": decision,
            "reviewer": reviewer,
            "notes": notes,
            "status": review_status,
            "approval_blockers": human_approval_blockers,
        }
    if human_approved:
        recommendation = "Approved by clinician following HITL review."
        release_status = "Approved by clinician (HITL)"
    else:
        release_status = (
            "Approved for auto-release"
            if auto_approved
            else "Blocked — HITL review required"
        )
    rules_path = state["project_root"] / "configs" / "rules.yaml"
    rules_version = hashlib.sha256(rules_path.read_bytes()).hexdigest()
    audit_report = {
        "patient_id": state["patient_id"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "trace_id": str(uuid.uuid4()),
        "rules_version": rules_version,
        "risk_score": score,
        "risk_level": risk_level,
        "recommendation": recommendation,
        "release_status": release_status,
        "auto_approved": bool(auto_approved),
        "human_approved": human_approved,
        "human_approval_eligible": human_approval_eligible,
        "human_approval_blockers": human_approval_blockers,
        "human_review": human_review_record,
        "missing_clinical_information": missing_fields,
        "discrepancies": findings,
        "translation_confidence": state.get("translation_confidence", 0.0),
        "translation_error": state.get("translation_error"),
        "translated_discharge_text": state.get("translation_text", ""),
        "translated_lab_text": state.get("lab_report", {}).get("raw_text", ""),
        "translated_bill_text": state.get("bill", {}).get("raw_text", ""),
        "total_bill_amount": state.get("bill", {}).get("total_amount"),
        "payment_status": state.get("bill", {}).get("payment_status", "UNKNOWN"),
        "audit_trail": state.get("tool_calls", []) + (
            [{
                "agent": "human_review",
                **human_review_record,
            }]
            if human_review_record
            else []
        ) + [
            {
                "agent": "discharge_summary_generation",
                "tool": "clinical_insight_reporter",
                "decision": recommendation,
                "risk_level": risk_level,
                "release_status": release_status,
            }
        ],
    }
    audit_report = AuditReport.model_validate(audit_report).model_dump()
    summary = _build_summary(state, risk_level, release_status)
    output_paths = write_reports(
        state["project_root"],
        state["patient_id"],
        audit_report,
        summary,
        formats=state["rules"].get("reporting", {}).get("formats"),
    )
    return {"audit_report": audit_report, "summary": summary, "output_paths": output_paths}


def build_workflow():
    workflow_path = Path(__file__).with_name("clinical_auditor_workflow.yaml")
    with workflow_path.open(encoding="utf-8") as file:
        definition = yaml.safe_load(file)
    if not isinstance(definition, dict):
        raise ValueError(f"Invalid workflow configuration: {workflow_path}")
    node_functions = {
        "extract": _extract_node,
        "normalize": _translation_node,
        "validate_completeness": _completeness_node,
        "validate_ehr": _ehr_node,
        "report": _report_node,
    }
    graph = StateGraph(WorkflowState)
    nodes = definition.get("nodes")
    edges = definition.get("edges")
    entry_point = definition.get("entry_point")
    if (
        not isinstance(nodes, list)
        or not nodes
        or any(name not in node_functions for name in nodes)
        or not isinstance(edges, list)
        or entry_point not in nodes
    ):
        raise ValueError(f"Invalid workflow definition: {workflow_path}")
    for name in nodes:
        graph.add_node(name, node_functions[name])
    graph.set_entry_point(entry_point)
    for edge in edges:
        if not isinstance(edge, list) or len(edge) != 2:
            raise ValueError(f"Invalid edge in workflow definition: {workflow_path}")
        source, target = edge
        if source not in nodes or (target != "END" and target not in nodes):
            raise ValueError(f"Unknown node in workflow definition: {edge}")
        graph.add_edge(source, END if target == "END" else target)
    return graph.compile()


def process_patient(
    project_root: Path,
    patient_id: str,
    corrections: dict[str, Any] | None = None,
    human_review: dict[str, Any] | None = None,
) -> dict[str, Any]:
    load_environment()
    rules = load_rules(project_root)
    logger = _configure_pipeline_logger(project_root, rules)
    logger.info("workflow_started patient_id=%s", patient_id)
    try:
        result = build_workflow().invoke(
            {
                "project_root": project_root,
                "patient_id": patient_id,
                "rules": rules,
                "corrections": corrections or {},
                "human_review": human_review,
                "tool_calls": [],
            }
        )
    except Exception:
        logger.exception("workflow_failed patient_id=%s", patient_id)
        raise
    logger.info(
        "workflow_completed patient_id=%s risk_level=%s risk_score=%s",
        patient_id,
        result["audit_report"]["risk_level"],
        result["audit_report"]["risk_score"],
    )
    if rules.get("logging", {}).get("log_tool_calls", True):
        for tool_call in result.get("tool_calls", []):
            logger.info(
                "tool_call patient_id=%s details=%s",
                patient_id,
                json.dumps(tool_call, sort_keys=True, ensure_ascii=False, default=str),
            )
    return result


def _configure_pipeline_logger(
    project_root: Path, rules: dict[str, Any]
) -> logging.Logger:
    config = rules.get("logging", {})
    logger = logging.getLogger("discharge_pipeline")
    level = getattr(logging, str(config.get("level", "INFO")).upper(), None)
    if not isinstance(level, int):
        raise ValueError(f"Invalid pipeline logging level: {config.get('level')}")
    logger.setLevel(level)
    if config.get("audit_trail", True):
        with _LOGGER_CONFIG_LOCK:
            log_path = project_root / str(
                config.get("log_file", "data/reports/pipeline.log")
            )
            log_path.parent.mkdir(parents=True, exist_ok=True)
            resolved_path = str(log_path.resolve())
            has_handler = any(
                isinstance(handler, RotatingFileHandler)
                and handler.baseFilename == resolved_path
                for handler in logger.handlers
            )
            if not has_handler:
                handler = RotatingFileHandler(
                    log_path,
                    maxBytes=int(config.get("max_bytes", 5_242_880)),
                    backupCount=int(config.get("backup_count", 3)),
                    encoding="utf-8",
                )
                handler.setFormatter(
                    logging.Formatter("%(asctime)s %(levelname)s %(message)s")
                )
                logger.addHandler(handler)
    logger.propagate = False
    return logger


def process_batch(
    project_root: Path,
    patient_id_list: list[str] | None = None,
    max_workers: int | None = None,
) -> list[dict[str, Any]]:
    rules = load_rules(project_root)
    if patient_id_list is None:
        patient_id_list = patient_ids(project_root / "data" / "incoming")
    if not patient_id_list:
        raise ValueError("No patient records found for batch processing.")
    configured_workers = int(rules.get("performance", {}).get("batch_workers", 4))
    worker_count = max_workers if max_workers is not None else configured_workers
    if worker_count < 1:
        raise ValueError("Batch worker count must be at least one.")
    results: dict[str, dict[str, Any]] = {}
    errors: dict[str, BaseException] = {}
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = {
            executor.submit(process_patient, project_root, patient_id): patient_id
            for patient_id in patient_id_list
        }
        for future in as_completed(futures):
            patient_id = futures[future]
            error = future.exception()
            if error is not None:
                errors[patient_id] = error
            else:
                results[patient_id] = future.result()
    if errors:
        details = "; ".join(
            f"{patient_id}: {error}" for patient_id, error in sorted(errors.items())
        )
        raise RuntimeError(f"Batch processing failed for {details}") from next(
            iter(errors.values())
        )
    return [results[patient_id] for patient_id in patient_id_list]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the clinical discharge audit batch.")
    parser.add_argument(
        "--patient-id",
        action="append",
        dest="patient_ids",
        help="Patient ID to process (repeat the option for multiple patients).",
    )
    parser.add_argument("--workers", type=int, help="Override configured batch workers.")
    arguments = parser.parse_args()
    batch_results = process_batch(
        Path(__file__).resolve().parents[1],
        patient_id_list=arguments.patient_ids,
        max_workers=arguments.workers,
    )
    for batch_result in batch_results:
        report = batch_result["audit_report"]
        print(
            f"{report['patient_id']}: {report['risk_level']} "
            f"(score {report['risk_score']}) — {report['release_status']}"
        )
