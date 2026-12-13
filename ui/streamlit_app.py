from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from agents.monitor_agent import patient_ids
from agents.rag_agents.qa import answer_question
from langgraph_workflows.clinical_auditor_workflow import process_patient


FEEDBACK_PATH = ROOT / "data" / "reports" / "feedback.json"

st.set_page_config(page_title="Clinical Discharge Review", layout="wide")
st.title("Agentic AI Discharge Summary Review")
st.caption("Simulated clinical-file inbox with mock EHR validation and human review.")

patients = patient_ids(ROOT / "data" / "incoming")
if not patients:
    st.error("No patient reports were found in data/incoming/doctor_reports.")
    st.stop()

patient_id = st.selectbox("Patient ID", patients)
left, right = st.columns(2)
if left.button("Run / re-run validation", type="primary"):
    try:
        with st.spinner(f"Validating {patient_id} against the mock EHR..."):
            st.session_state["workflow_result"] = process_patient(ROOT, patient_id)
        st.session_state["workflow_patient"] = patient_id
    except Exception as error:
        st.error(f"Workflow failed: {error}")

result = st.session_state.get("workflow_result")
if result and st.session_state.get("workflow_patient") == patient_id:
    report = result["audit_report"]
    summary = result["summary"]
    st.subheader("Risk and release status")
    st.metric("Risk", f"{report['risk_level']} ({report['risk_score']})")
    st.write(f"**Recommendation:** {report['recommendation']}")
    st.write(f"**Release status:** {report['release_status']}")
    st.write(f"**Translation confidence:** {report['translation_confidence']:.2f}")
    if report.get("translation_error"):
        st.warning(f"Translation needs review: {report['translation_error']}")
    st.subheader("Extracted discharge structure")
    st.json(result["discharge"])
    st.subheader("Validation report")
    st.json(report)
    st.write("**Generated files:**", result.get("output_paths", {}))

    st.subheader("Human review and corrections")
    current_diagnosis = "; ".join(map(str, summary.get("diagnosis", [])))
    diagnosis = st.text_input("Discharge diagnosis", value=current_diagnosis, key=f"dx-{patient_id}")
    followup = st.text_area(
        "Follow-up appointment",
        value=str(summary.get("follow_up_appointment") or ""),
        key=f"followup-{patient_id}",
    )
    medication_json = st.text_area(
        "Prescription corrections (JSON array)",
        value=json.dumps(summary.get("prescriptions", []), indent=2, ensure_ascii=False),
        height=180,
        key=f"meds-{patient_id}",
    )
    risk_label = st.selectbox("Clinician-approved risk label", ["Low", "Medium", "High"])
    note = st.text_area("Review notes")
    save_column, rerun_column = st.columns(2)
    if save_column.button("Save feedback"):
        try:
            medications = json.loads(medication_json)
            if not isinstance(medications, list) or any(
                not isinstance(medication, dict) for medication in medications
            ):
                raise ValueError("Prescription corrections must be a JSON array of objects.")
            corrections: dict[str, Any] = {
                "discharge_diagnosis": [value.strip() for value in diagnosis.split(";") if value.strip()],
                "follow_up_appointment": followup.strip(),
                "medications": medications,
            }
            with st.spinner(f"Saving and validating corrections for {patient_id}..."):
                updated = process_patient(ROOT, patient_id, corrections=corrections)
            resolved_gaps = sorted(
                set(report["missing_clinical_information"])
                - set(updated["audit_report"]["missing_clinical_information"])
            )
            entry = {
                "patient_id": patient_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "corrected_fields": corrections,
                "approved_risk_label": risk_label,
                "notes": note,
                "resolved_gaps": resolved_gaps,
                "unresolved_gaps": updated["audit_report"]["missing_clinical_information"],
            }
            FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
            existing = json.loads(FEEDBACK_PATH.read_text(encoding="utf-8")) if FEEDBACK_PATH.exists() else []
            existing.append(entry)
            FEEDBACK_PATH.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
            st.session_state["workflow_result"] = updated
            st.success(f"Feedback saved to {FEEDBACK_PATH}")
        except (json.JSONDecodeError, ValueError) as error:
            st.error(f"Could not save feedback: {error}")
        except Exception as error:
            st.error(f"Feedback validation failed: {error}")
    if rerun_column.button("Apply corrections and re-run"):
        try:
            medications = json.loads(medication_json)
            if not isinstance(medications, list) or any(
                not isinstance(medication, dict) for medication in medications
            ):
                raise ValueError("Prescription corrections must be a JSON array of objects.")
            corrections: dict[str, Any] = {
                "discharge_diagnosis": [value.strip() for value in diagnosis.split(";") if value.strip()],
                "follow_up_appointment": followup.strip(),
                "medications": medications,
            }
            with st.spinner(f"Applying corrections and validating {patient_id}..."):
                updated = process_patient(ROOT, patient_id, corrections=corrections)
            st.session_state["workflow_result"] = updated
            st.session_state["workflow_patient"] = patient_id
            old_gaps = set(report["missing_clinical_information"])
            new_gaps = set(updated["audit_report"]["missing_clinical_information"])
            st.success(
                f"Validation rerun. Resolved gaps: {sorted(old_gaps - new_gaps) or 'none'}; "
                f"unresolved gaps: {sorted(new_gaps) or 'none'}."
            )
            st.rerun()
        except (json.JSONDecodeError, ValueError) as error:
            st.error(f"Invalid correction: {error}")
        except Exception as error:
            st.error(f"Validation rerun failed: {error}")

    if report["auto_approved"]:
        st.subheader("Patient-friendly discharge summary")
        st.components.v1.html(
            Path(result["output_paths"]["summary_html"]).read_text(encoding="utf-8"),
            height=500,
            scrolling=True,
        )
    else:
        st.info("Summary release is blocked until required gaps and review items are resolved.")

    if FEEDBACK_PATH.exists():
        try:
            feedback_records = json.loads(FEEDBACK_PATH.read_text(encoding="utf-8"))
            patient_feedback = [
                item for item in feedback_records if item.get("patient_id") == patient_id
            ]
            if patient_feedback:
                latest = patient_feedback[-1]
                st.subheader("Previously reviewed gaps")
                st.write("**Resolved:**", latest.get("resolved_gaps", []))
                st.write("**Unresolved:**", latest.get("unresolved_gaps", []))
        except (json.JSONDecodeError, OSError) as error:
            st.error(f"Could not load saved review feedback: {error}")

st.divider()
st.subheader("Clinical records Q&A")
question = st.text_input("Ask about this patient's records", key=f"qa-{patient_id}")
if st.button("Ask"):
    try:
        response = answer_question(ROOT, patient_id, question)
        st.write(response["answer"])
        if response.get("sources"):
            st.caption("Sources: " + ", ".join(response["sources"]))
        if response.get("reflection"):
            st.caption(f"RAG reflection: {response['reflection']}")
    except Exception as error:
        st.error(f"Question answering failed: {error}")

st.caption("Use only for the supplied simulated records; clinical decisions require clinician review.")
