# Agentic AI Discharge Summary Demo

A local demo for the supplied simulated discharge records. It uses LangGraph for the workflow, the FastAPI mock EHR, a Streamlit human-review screen, persistent Chroma retrieval, and an OpenAI-compatible model gateway.

The project follows the DOCX layout: records and mock EHR JSON live under `data/`, application roles under `agents/`, configuration under `configs/`, the Streamlit UI under `ui/`, and the LangGraph workflow implementation and YAML topology under `langgraph_workflows/`.

## Setup

Use Python 3.11 or newer. From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Fill in `OPENAI_BASE_URL` and `OPENAI_API_KEY` in the root `.env` file. Keep the key private; `.env` is ignored by Git. The gateway must expose `global.anthropic.claude-haiku-5-5`, `gpt-5.4-mini`, and `text-embedding-3-small`. Model aliases can be changed through the `LLM_*_MODEL` settings in `.env`.

The supplied records are simulated. RAG sends document chunks to the configured embedding gateway; use only data approved for that gateway.

## Run

In the first terminal, from the project root:

```powershell
uvicorn mock_ehr.app:app --reload --port 8001
```

In a second terminal:

```powershell
python -m streamlit run ui/streamlit_app.py
```

Open the local Streamlit URL shown in the terminal. The mock EHR URL can be changed with `MOCK_EHR_BASE_URL`.

To run a batch from the project root (with the mock EHR server running):

```powershell
python -m langgraph_workflows.clinical_auditor_workflow
```

Optionally select patients and worker count:

```powershell
python -m langgraph_workflows.clinical_auditor_workflow --patient-id P1001 --patient-id P1012 --workers 2
```

Run the local tests without calling the model gateway:

```powershell
python -m unittest discover -s tests -v
```

## Included workflow

- Treats `data/incoming/` as the simulated mailbox; patient files are grouped under `doctor_reports/`, `lab_reports/`, and `bills/`.
- Presents the Streamlit review flow in an Infosys-inspired blue enterprise theme, with separate HITL Review, Feedback, Audit trail, Patient summary, and Clinical Q&A sections.
- Reads text, JSON, PDF, DOCX, and image OCR sidecars. Images without sidecars use local Tesseract when installed, otherwise the configured GPT-5.4-mini gateway vision endpoint.
- Normalizes configured abbreviations, translates non-English documents through the gateway, and flags unavailable/low-confidence translation for review. Translation requests time out after 30 seconds without automatic retries so an unreachable gateway does not stall the review workflow.
- Validates required clinical fields, prescription details, pathway medicines, and follow-up requirements against `configs/rules.yaml` and the mock EHR.
- Writes configured JSON, HTML, and PDF audit reports and patient summaries under `data/reports/<patient_id>/`. Summaries are released only after automated approval or an eligible Medium-risk HITL approval.
- Restricts manual approval to eligible Medium-risk cases with no hard guardrails or required gaps, settled bills when payment is required, and clinician discharge approval. HITL approval cannot override any release check; reviewer identity, rationale, decision, blockers, and corrections are audited in `data/reports/feedback.json`.
- Keeps product feedback separate from clinical release decisions in the Feedback section while preserving existing feedback records.
- Persists patient-specific vector collections in local Chroma, reranks retrieved chunks, and cites record filenames. The RAG assistant returns “I don't know” when relevance, groundedness, or safety is inadequate.
- Rotates the workflow log at `data/reports/pipeline.log`; batch worker count and rotation settings are in `configs/rules.yaml`.
- Includes the requested five-slide overview at `Discharge_Summary_Demo.pptx`.

The workflow requires the mock EHR server for validation. Translation, vision OCR fallback, and RAG require gateway configuration. If translation configuration is unavailable, the workflow reports low confidence and requires HITL review; it does not auto-release the summary. This is a demonstration system, not a substitute for clinical judgment.
