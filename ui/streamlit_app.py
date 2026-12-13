from __future__ import annotations

import html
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
RISK_STYLES = {
    "low": ("#137a55", "#e7f5ee"),
    "medium": ("#a66500", "#fff4df"),
    "high": ("#b42318", "#fff0ef"),
}
REPORT_DOWNLOADS = (
    ("audit_pdf", "Audit report PDF", "application/pdf"),
    ("audit_json", "Audit report JSON", "application/json"),
    ("summary_pdf", "Discharge summary PDF", "application/pdf"),
    ("summary_json", "Discharge summary JSON", "application/json"),
)


st.set_page_config(
    page_title="Clinical Discharge Review",
    page_icon="C",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --brand-navy: #123b5d;
        --brand-blue: #007cc3;
        --brand-cyan: #10a6d6;
        --ink: #19364d;
        --muted: #62788a;
        --line: #dce6ee;
        --canvas: #f3f7fa;
        --surface: #ffffff;
    }
    .stApp { background: var(--canvas); color: var(--ink); }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMainBlockContainer"] {
        max-width: 1440px;
        padding-top: 1.6rem;
        padding-bottom: 2rem;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #123b5d 0%, #0c2d49 100%);
        border-right: 1px solid #244e6c;
    }
    [data-testid="stSidebar"] * { color: #f5f9fc; }
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: #ffffff;
        border-color: #b9d1e1;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] * { color: #19364d; }
    .app-header {
        display: flex;
        align-items: center;
        gap: 1rem;
        padding: 1.3rem 1.5rem;
        margin-bottom: 1.1rem;
        background: linear-gradient(105deg, #ffffff 0%, #f7fbfe 100%);
        border: 1px solid var(--line);
        border-radius: 14px;
        box-shadow: 0 5px 18px rgba(25, 54, 77, 0.05);
    }
    .brand-mark {
        display: grid;
        place-items: center;
        width: 52px;
        height: 52px;
        flex: 0 0 52px;
        border-radius: 14px;
        color: #ffffff;
        background: linear-gradient(145deg, var(--brand-blue), var(--brand-cyan));
        font-size: 1.45rem;
        font-weight: 800;
        letter-spacing: -0.05em;
    }
    .header-copy { flex: 1; min-width: 0; }
    .eyebrow {
        margin: 0 0 0.25rem 0;
        color: var(--brand-blue);
        font-size: 0.7rem;
        font-weight: 800;
        letter-spacing: 0.13em;
        text-transform: uppercase;
    }
    .app-header h1 {
        margin: 0;
        color: var(--brand-navy);
        font-size: 1.7rem;
        font-weight: 750;
        line-height: 1.2;
    }
    .app-header p {
        margin: 0.35rem 0 0 0;
        color: var(--muted);
        font-size: 0.92rem;
    }
    .environment-tag {
        padding: 0.45rem 0.7rem;
        border: 1px solid #b8d9ea;
        border-radius: 999px;
        color: #075a87;
        background: #eaf6fc;
        font-size: 0.68rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        white-space: nowrap;
    }
    .sidebar-brand {
        padding: 0.55rem 0.3rem 1.1rem;
        border-bottom: 1px solid rgba(255,255,255,0.18);
        margin-bottom: 1rem;
    }
    .sidebar-brand strong { font-size: 1.05rem; }
    .sidebar-brand small {
        display: block;
        margin-top: 0.3rem;
        color: #bfd3e1;
        font-size: 0.76rem;
    }
    .sidebar-section {
        margin: 1rem 0 0.45rem;
        color: #a7d8ed;
        font-size: 0.68rem;
        font-weight: 800;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }
    [data-testid="stMetric"] {
        min-height: 118px;
        padding: 1rem 1.1rem;
        border: 1px solid var(--line);
        border-radius: 12px;
        background: var(--surface);
        box-shadow: 0 3px 12px rgba(25, 54, 77, 0.035);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { color: var(--brand-navy); }
    .decision-banner {
        padding: 1rem 1.2rem;
        margin: 0.4rem 0 1.2rem;
        border: 1px solid var(--decision-border);
        border-left: 5px solid var(--decision-color);
        border-radius: 10px;
        background: var(--decision-bg);
        color: var(--ink);
    }
    .decision-banner strong { color: var(--decision-color); }
    .finding-card {
        padding: 0.85rem 1rem;
        margin: 0.55rem 0;
        border: 1px solid var(--line);
        border-radius: 10px;
        background: #ffffff;
    }
    .finding-card strong { color: var(--brand-navy); }
    .finding-meta { color: var(--muted); font-size: 0.82rem; }
    .quiet-card {
        padding: 1.1rem 1.2rem;
        border: 1px solid var(--line);
        border-radius: 12px;
        background: #ffffff;
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 8px;
        font-weight: 650;
        transition: all 120ms ease-in-out;
    }
    .stButton > button[data-testid="stBaseButton-primary"],
    .stFormSubmitButton > button[data-testid="stBaseButton-primary"] {
        color: #ffffff !important;
        background: var(--brand-blue) !important;
        border: 1px solid var(--brand-blue) !important;
    }
    .stButton > button[data-testid="stBaseButton-primary"]:hover,
    .stFormSubmitButton > button[data-testid="stBaseButton-primary"]:hover {
        color: #ffffff !important;
        background: #00639b !important;
        border-color: #00639b !important;
        box-shadow: 0 3px 10px rgba(0, 124, 195, 0.22);
    }
    .stDownloadButton > button {
        color: var(--brand-blue);
        border-color: #9dcce2;
        background: #ffffff;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 0.45rem; }
    .stTabs [data-baseweb="tab"] {
        height: 46px;
        padding: 0 1rem;
        color: var(--muted);
        font-weight: 650;
    }
    .stTabs [aria-selected="true"] {
        color: var(--brand-blue) !important;
        border-bottom-color: var(--brand-blue) !important;
    }
    .app-footer {
        padding: 1rem 0 0.25rem;
        margin-top: 1.5rem;
        border-top: 1px solid var(--line);
        color: var(--muted);
        font-size: 0.78rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="app-header">
      <div class="brand-mark" aria-hidden="true">C</div>
      <div class="header-copy">
        <div class="eyebrow">Clinical operations · discharge management</div>
        <h1>Discharge audit workspace</h1>
        <p>Evidence-led review, clear release decisions, and clinician oversight.</p>
      </div>
      <div class="environment-tag">SIMULATED ENVIRONMENT</div>
    </div>
    """,
    unsafe_allow_html=True,
)

inbox = ROOT / "data" / "incoming"
doctor_reports = inbox / "doctor_reports"
if not doctor_reports.exists():
    st.error(f"Patient inbox is unavailable: {doctor_reports}")
    st.stop()
patients = patient_ids(inbox)
if not patients:
    st.error("No patient reports were found in data/incoming/doctor_reports.")
    st.stop()

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
          <strong>CareOps Review</strong>
          <small>AI-assisted clinical workflow</small>
        </div>
        <div class="sidebar-section">Workspace</div>
        """,
        unsafe_allow_html=True,
    )
    patient_id = st.selectbox("Patient record", patients, label_visibility="visible")
    st.caption(f"{len(patients)} simulated records available")
    st.markdown('<div class="sidebar-section">Workflow</div>', unsafe_allow_html=True)
    st.markdown("1. Select a record\n2. Run the audit\n3. Review findings\n4. Approve corrections")
    st.markdown('<div class="sidebar-section">System</div>', unsafe_allow_html=True)
    st.markdown("Local inbox · Mock EHR · Human review")

current_result = st.session_state.get("workflow_result")
current_patient = st.session_state.get("workflow_patient")
if current_patient != patient_id:
    current_result = None

action_col, info_col = st.columns([1.6, 5.4], vertical_alignment="center")
with action_col:
    run_clicked = st.button(
        "Run validation",
        type="primary",
        use_container_width=True,
        key=f"run-validation-{patient_id}",
    )
with info_col:
    if current_result:
        st.caption(
            f"Last run: {current_result['audit_report'].get('generated_at', 'Available')} "
            f"· Record {patient_id}"
        )
    else:
        st.caption("Start a validation to review the clinical record and mock EHR evidence.")

if run_clicked:
    try:
        with st.spinner(f"Validating {patient_id} against the mock EHR..."):
            current_result = process_patient(ROOT, patient_id)
        st.session_state["workflow_result"] = current_result
        st.session_state["workflow_patient"] = patient_id
        st.rerun()
    except Exception as error:
        st.error(f"Validation could not be completed: {error}")


def _render_downloads(output_paths: dict[str, str], patient: str) -> None:
    available = [
        (key, label, mime)
        for key, label, mime in REPORT_DOWNLOADS
        if output_paths.get(key) and Path(output_paths[key]).is_file()
    ]
    if not available:
        st.caption("Run validation to generate downloadable reports.")
        return
    columns = st.columns(min(len(available), 4))
    for index, (key, label, mime) in enumerate(available):
        path = Path(output_paths[key])
        with columns[index % len(columns)]:
            st.download_button(
                label,
                data=path.read_bytes(),
                file_name=f"{patient}_{path.name}",
                mime=mime,
                key=f"download-{patient}-{key}",
                use_container_width=True,
            )


def _build_corrections(
    diagnosis_text: str,
    followup_text: str,
    medication_text: str,
) -> dict[str, Any]:
    medications = json.loads(medication_text)
    if not isinstance(medications, list) or any(
        not isinstance(medication, dict) for medication in medications
    ):
        raise ValueError("Prescription corrections must be a JSON array of objects.")
    return {
        "discharge_diagnosis": [
            value.strip() for value in diagnosis_text.split(";") if value.strip()
        ],
        "follow_up_appointment": followup_text.strip(),
        "medications": medications,
    }


def _load_feedback_records() -> list[dict[str, Any]]:
    if not FEEDBACK_PATH.exists():
        return []
    records = json.loads(FEEDBACK_PATH.read_text(encoding="utf-8"))
    if not isinstance(records, list) or any(
        not isinstance(record, dict) for record in records
    ):
        raise ValueError("Saved feedback file must contain a JSON array of objects.")
    return records


def _append_feedback(entry: dict[str, Any]) -> None:
    records = _load_feedback_records()
    records.append(entry)
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    FEEDBACK_PATH.write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
    )


has_result = isinstance(current_result, dict)
report = current_result.get("audit_report", {}) if has_result else {}
summary = current_result.get("summary", {}) if has_result else {}
output_paths = current_result.get("output_paths", {}) if has_result else {}
risk_level = str(report.get("risk_level", "Medium"))
risk_color, risk_background = RISK_STYLES.get(
    risk_level.casefold(), RISK_STYLES["medium"]
)
discrepancies = report.get("discrepancies", [])

if has_result:
    st.markdown(
        f"""
        <div class="decision-banner" style="--decision-color:{risk_color};
             --decision-bg:{risk_background}; --decision-border:{risk_color}55;">
          <strong>{html.escape(risk_level.upper())} RISK</strong>
          &nbsp;·&nbsp; {html.escape(str(report.get('recommendation', 'Review required')))}
          <br><span>{html.escape(str(report.get('release_status', 'Review required')))}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    metric_cols = st.columns(4)
    metric_cols[0].metric("Risk score", report.get("risk_score", "—"))
    metric_cols[1].metric("Open findings", len(discrepancies))
    metric_cols[2].metric(
        "Translation confidence",
        f"{float(report.get('translation_confidence', 0)):.0%}",
    )
    release_label = (
        "HITL approved"
        if report.get("human_approved")
        else "Auto-approved"
        if report.get("auto_approved")
        else "HITL review"
    )
    metric_cols[3].metric("Release decision", release_label)

for notice_key in ("review_notice", "feedback_notice"):
    if notice_key in st.session_state:
        st.success(st.session_state[notice_key])
        del st.session_state[notice_key]

tabs = st.tabs(
    [
        "Overview",
        "HITL review",
        "Feedback",
        "Audit trail",
        "Patient summary",
        "Clinical Q&A",
    ]
)

with tabs[0]:
    if not has_result:
        st.markdown(
            """
            <div class="quiet-card">
              <strong>Ready for review</strong><br>
              Select a patient and run validation to compare the discharge
              documentation with the simulated EHR and clinical pathways.
              HITL review, Feedback, Audit, Summary, and Clinical Q&A each have
              their own section.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        patient = summary.get("patient", {})
        admission = summary.get("admission", {})
        st.subheader(str(patient.get("patient_name") or "Patient record"))
        st.caption(f"Patient ID: {patient_id}")
        details_col, admission_col = st.columns(2)
        with details_col:
            st.markdown("#### Patient")
            st.write(
                f"**Age:** {patient.get('age') or 'Not recorded'}  \n"
                f"**Gender:** {patient.get('gender') or 'Not recorded'}  \n"
                f"**Address:** {patient.get('address') or 'Not recorded'}"
            )
        with admission_col:
            st.markdown("#### Admission")
            st.write(
                f"**Dates:** {admission.get('admission_date') or '—'} to "
                f"{admission.get('discharge_date') or '—'}  \n"
                f"**Ward / bed:** {admission.get('ward') or '—'} / "
                f"{admission.get('bed_no') or '—'}  \n"
                f"**Service line:** {admission.get('service_line') or '—'}"
            )

        st.markdown("#### Findings requiring attention")
        if discrepancies:
            for item in discrepancies:
                finding_type = html.escape(
                    str(item.get("type", "Finding")).replace("_", " ").title()
                )
                description = html.escape(
                    json.dumps(item, ensure_ascii=False, default=str)
                )
                st.markdown(
                    f"""
                    <div class="finding-card">
                      <strong>{finding_type}</strong>
                      <div class="finding-meta">Weight: {html.escape(str(item.get('weight', 0)))}</div>
                      <div>{description}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.success("No discrepancies were identified by the configured checks.")

        if report.get("translation_error"):
            st.warning(f"Translation needs review: {report['translation_error']}")

        with st.expander("View extracted discharge structure"):
            st.json(current_result.get("discharge", {}))

with tabs[1]:
    st.subheader("Human-in-the-loop review")
    st.caption(
        "Reviewer decisions and rationale are audited. Manual release is limited to eligible "
        "Medium-risk cases; hard guardrails and required release checks cannot be bypassed."
    )
    if not has_result:
        st.info("Run validation for this patient before submitting an HITL review.")
    else:
        if report.get("auto_approved"):
            st.info(
                "Automated release criteria are met. You may still request corrections or escalate."
            )
        elif report.get("human_approved"):
            st.success("This Medium-risk case was approved by a clinician through HITL review.")
        elif report.get("human_approval_eligible"):
            st.info("This Medium-risk case is eligible for clinician approval.")
        else:
            st.warning("This case is not currently eligible for HITL release.")
            for blocker in report.get("human_approval_blockers", []):
                st.write(f"- {blocker}")

        previous_review = report.get("human_review")
        if previous_review:
            st.markdown("#### Latest recorded review")
            st.write(
                f"**Reviewer:** {previous_review.get('reviewer', '—')}  \n"
                f"**Decision:** {previous_review.get('decision', '—')}  \n"
                f"**Status:** {previous_review.get('status', '—')}"
            )

        decision_options = ["Request corrections", "Escalate"]
        if report.get("human_approval_eligible"):
            decision_options.insert(0, "Approve for release")
        with st.form(key=f"hitl-review-form-{patient_id}"):
            reviewer = st.text_input(
                "Reviewer name or staff ID",
                key=f"hitl-reviewer-{patient_id}",
            )
            review_notes = st.text_area(
                "Review rationale (required for audit)",
                height=100,
                key=f"hitl-notes-{patient_id}",
            )
            st.markdown("#### Corrections to validate")
            diagnosis_text = st.text_area(
                "Discharge diagnosis (separate multiple entries with semicolons)",
                value="; ".join(map(str, summary.get("diagnosis", []))),
                height=80,
                key=f"hitl-diagnosis-{patient_id}",
            )
            followup_text = st.text_area(
                "Follow-up appointment",
                value=str(summary.get("follow_up_appointment") or ""),
                height=80,
                key=f"hitl-followup-{patient_id}",
            )
            medication_text = st.text_area(
                "Prescription corrections (JSON array)",
                value=json.dumps(
                    summary.get("prescriptions", []), indent=2, ensure_ascii=False
                ),
                height=220,
                key=f"hitl-medications-{patient_id}",
            )
            decision_label = st.selectbox(
                "Review disposition",
                decision_options,
                key=f"hitl-decision-{patient_id}",
            )
            submit_review = st.form_submit_button(
                "Submit HITL review", type="primary"
            )

    if has_result and submit_review:
        try:
            if not reviewer.strip():
                raise ValueError("Enter a reviewer name or staff ID.")
            if not review_notes.strip():
                raise ValueError("Enter a review rationale for the audit trail.")
            corrections = _build_corrections(
                diagnosis_text, followup_text, medication_text
            )
            decision_codes = {
                "Approve for release": "approve",
                "Request corrections": "request_changes",
                "Escalate": "escalate",
            }
            human_review = {
                "decision": decision_codes[decision_label],
                "reviewer": reviewer.strip(),
                "notes": review_notes.strip(),
            }
            with st.spinner(f"Validating HITL review for {patient_id}..."):
                updated = process_patient(
                    ROOT,
                    patient_id,
                    corrections=corrections,
                    human_review=human_review,
                )
            updated_report = updated["audit_report"]
            st.session_state["workflow_result"] = updated
            st.session_state["workflow_patient"] = patient_id
            old_gaps = set(report.get("missing_clinical_information", []))
            new_gaps = set(updated_report.get("missing_clinical_information", []))
            _append_feedback({
                "record_type": "hitl_review",
                "patient_id": patient_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "trace_id": updated_report.get("trace_id"),
                "reviewer": human_review["reviewer"],
                "decision": human_review["decision"],
                "decision_label": decision_label,
                "notes": human_review["notes"],
                "risk_level": updated_report.get("risk_level"),
                "release_status": updated_report.get("release_status"),
                "human_approved": updated_report.get("human_approved", False),
                "approval_blockers": updated_report.get(
                    "human_approval_blockers", []
                ),
                "corrected_fields": corrections,
                "resolved_gaps": sorted(old_gaps - new_gaps),
                "unresolved_gaps": sorted(new_gaps),
            })
            st.session_state["review_notice"] = (
                f"HITL decision recorded: {updated_report['release_status']}."
            )
            st.rerun()
        except (json.JSONDecodeError, OSError, ValueError) as error:
            st.error(f"HITL review could not be saved: {error}")
        except Exception as error:
            st.error(f"HITL review could not be completed: {error}")

with tabs[2]:
    st.subheader("Feedback")
    st.caption(
        "Share product and validation feedback separately from the clinical release decision."
    )
    with st.form(key=f"product-feedback-form-{patient_id}"):
        feedback_category = st.selectbox(
            "Feedback category",
            [
                "Workflow usability",
                "Potential false positive",
                "Missed validation rule",
                "Other",
            ],
            key=f"feedback-category-{patient_id}",
        )
        rating = st.selectbox(
            "Rating",
            [5, 4, 3, 2, 1],
            format_func=lambda value: {
                5: "5 — Excellent",
                4: "4 — Good",
                3: "3 — Fair",
                2: "2 — Poor",
                1: "1 — Very poor",
            }[value],
            key=f"feedback-rating-{patient_id}",
        )
        feedback_comments = st.text_area(
            "Comments or suggested improvements",
            height=120,
            key=f"feedback-comments-{patient_id}",
        )
        submit_feedback = st.form_submit_button(
            "Submit feedback", type="primary"
        )
    if submit_feedback:
        try:
            _append_feedback({
                "record_type": "product_feedback",
                "patient_id": patient_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "trace_id": report.get("trace_id") if has_result else None,
                "category": feedback_category,
                "rating": rating,
                "comments": feedback_comments.strip(),
            })
            st.session_state["feedback_notice"] = "Feedback submitted."
            st.rerun()
        except (json.JSONDecodeError, OSError, ValueError) as error:
            st.error(f"Feedback could not be saved: {error}")

    try:
        feedback_records = _load_feedback_records()
        patient_records = [
            record
            for record in feedback_records
            if record.get("patient_id") == patient_id
        ]
        product_entries = [
            record
            for record in patient_records
            if record.get("record_type") == "product_feedback"
        ]
        review_entries = [
            record
            for record in patient_records
            if record.get("record_type") == "hitl_review"
            or not record.get("record_type")
        ]
        st.markdown("#### Previous feedback")
        if product_entries:
            st.dataframe(
                [
                    {
                        "Date": record.get("created_at"),
                        "Category": record.get("category", "Legacy feedback"),
                        "Rating": record.get("rating", "—"),
                        "Comments": record.get("comments", ""),
                    }
                    for record in reversed(product_entries[-10:])
                ],
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.caption("No product feedback has been submitted for this patient.")

        st.markdown("#### HITL decision history")
        if review_entries:
            for record in reversed(review_entries[-10:]):
                title = (
                    f"{record.get('created_at', 'Review')} · "
                    f"{record.get('decision_label', record.get('decision', 'Legacy review'))} · "
                    f"{record.get('release_status', 'Recorded')}"
                )
                with st.expander(title):
                    st.write(
                        f"**Reviewer:** {record.get('reviewer', 'Not recorded')}  \n"
                        f"**Notes:** {record.get('notes', record.get('review_notes', '—'))}  \n"
                        f"**Risk label:** {record.get('risk_label', record.get('risk_level', '—'))}"
                    )
                    if record.get("resolved_gaps") or record.get("unresolved_gaps"):
                        st.write("**Resolved gaps:**", record.get("resolved_gaps", []))
                        st.write("**Unresolved gaps:**", record.get("unresolved_gaps", []))
                    st.json(record.get("corrected_fields", {}))
        else:
            st.caption("No HITL review decisions have been recorded for this patient.")
    except (json.JSONDecodeError, OSError, ValueError) as error:
        st.error(f"Feedback history could not be loaded: {error}")

with tabs[3]:
    st.subheader("Audit evidence")
    st.write(
        f"**Trace ID:** `{report.get('trace_id', '—')}`  \n"
        f"**Rules version:** `{str(report.get('rules_version', '—'))[:16]}`  \n"
        f"**Generated:** {report.get('generated_at', '—')}"
    )
    st.markdown("#### Report downloads")
    _render_downloads(output_paths, patient_id)
    with st.expander("Full audit report"):
        st.json(report)
    with st.expander("Workflow tool trace"):
        st.json(report.get("audit_trail", []))

with tabs[4]:
    st.subheader("Patient-friendly discharge summary")
    if (
        report.get("auto_approved") or report.get("human_approved")
    ) and output_paths.get("summary_html"):
        summary_path = Path(output_paths["summary_html"])
        if summary_path.is_file():
            st.components.v1.html(
                summary_path.read_text(encoding="utf-8"),
                height=620,
                scrolling=True,
            )
            _render_downloads(output_paths, patient_id)
        else:
            st.error("The approved summary file is missing from the report output.")
    else:
        st.warning(
            "Summary release is blocked. Complete required corrections and clinician review before release."
        )
        st.caption("Audit reports remain available in the Audit trail tab.")

with tabs[5]:
    st.subheader("Clinical records Q&A")
    st.caption(
        "Answers use this patient's indexed records, cite source files, and may decline when evidence is insufficient."
    )
    with st.form(key=f"qa-form-{patient_id}"):
        question = st.text_input(
            "Ask a question about this patient's records",
            placeholder="For example: What follow-up was documented?",
        )
        ask_clicked = st.form_submit_button("Ask records assistant", type="primary")
    if ask_clicked:
        if not question.strip():
            st.warning("Enter a question to search the patient's records.")
        else:
            try:
                with st.spinner("Searching the patient's records..."):
                    response = answer_question(ROOT, patient_id, question)
                st.session_state[f"qa-result-{patient_id}"] = response
            except Exception as error:
                st.error(f"Question answering failed: {error}")
    qa_response = st.session_state.get(f"qa-result-{patient_id}")
    if qa_response:
        st.markdown("#### Answer")
        st.markdown(
            f'<div class="quiet-card">{html.escape(str(qa_response["answer"]))}</div>',
            unsafe_allow_html=True,
        )
        if qa_response.get("sources"):
            st.caption("Sources: " + ", ".join(qa_response["sources"]))
        if qa_response.get("reflection"):
            with st.expander("Answer quality review"):
                st.json(qa_response["reflection"])

st.markdown(
    '<div class="app-footer">Simulated clinical data · Local demonstration only · '
    "Clinical decisions and discharge release require authorized clinician review.</div>",
    unsafe_allow_html=True,
)
