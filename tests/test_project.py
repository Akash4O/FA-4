from __future__ import annotations

import gc
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml
from chromadb.api.client import SharedSystemClient

from agents.extractor_agent import extract_document, parse_discharge, read_bill
from agents.ehr_validation_agent import compare_medication_orders, validate_guidelines
from agents.model_factory import get_embeddings, get_model
from agents.personas import system_prompt
from agents.reporting_agent import write_reports
from agents.rag_agents.augmentation_agent import augment_with_relevant_context
from agents.rag_agents.indexing_agent import index_patient_records
from agents.rag_agents.qa import _build_qa_graph
from agents.rag_agents.retrieval_agent import retrieve_relevant_records
from agents.translation_normalization_agent import (
    language_code,
    translate_and_normalize,
    translate_text,
)
from langgraph_workflows.clinical_auditor_workflow import (
    _translation_node,
    build_workflow,
    load_rules,
    process_batch,
)


ROOT = Path(__file__).resolve().parents[1]


class DocumentParsingTests(unittest.TestCase):
    def test_reads_follow_up_and_deduplicates_repeated_prescription_tables(self):
        source = ROOT / "data" / "incoming" / "doctor_reports" / "P1001_alice_johnson.txt"
        text, structured = extract_document(source)

        record = parse_discharge(text, structured)

        self.assertIn("Endocrinology clinic", record["follow_up_appointment"])
        self.assertEqual(len(record["medications"]), 4)
        self.assertTrue(record["allergies_present"])

    def test_detects_hindi_record_language_and_yaml_persona_prompts(self):
        source = ROOT / "data" / "incoming" / "doctor_reports" / "P1009_amir_khan.txt"
        text, structured = extract_document(source)
        record = parse_discharge(text, structured)

        self.assertEqual(record["language"], "हिंदी")
        self.assertIn("Medical Document Parser", system_prompt("clinical_extractor"))

    def test_extracts_hindi_bill_fields_for_translation(self):
        bill = read_bill(ROOT / "data" / "incoming" / "bills" / "P1015_bill.txt")

        self.assertEqual(bill["language"], "hi")
        self.assertEqual(bill["bill_id"], "BILL-2026-1015")
        self.assertEqual(bill["patient_id"], "P1015")
        self.assertEqual(bill["payment_status"], "भुगतान किया")
        self.assertEqual(bill["total_amount"], "2137.59 USD")

    def test_extracts_medication_names_from_ocr_lines(self):
        record = parse_discharge(
            "DISCHARGE MEDICATIONS\n"
            "1. Albuterol HFA 2 puffs q4h PRN\n"
            "2. Fluticasone HFA 110 mcg 2 puffs BID\n",
            None,
        )

        self.assertEqual(record["medications"][0]["medicine_name"], "Albuterol HFA")
        self.assertEqual(record["medications"][0]["frequency"], "q4h PRN")
        self.assertEqual(record["medications"][1]["strength"], "110 mcg")
        self.assertEqual(record["medications"][1]["dosage"], "2 puffs")

    def test_expands_prescription_frequency_and_patient_instructions(self):
        with (ROOT / "configs" / "rules.yaml").open(encoding="utf-8") as file:
            rules = yaml.safe_load(file)
        discharge = {
            "language": "en",
            "raw_text": "Take medicine BID. Check BP.",
            "discharge_diagnosis": ["HTN"],
            "allergies": [],
            "follow_up_appointment": "QD review",
            "discharge_instructions": "Check BP.",
            "medications": [
                {
                    "sl_no": "1",
                    "medicine_name": "Example",
                    "frequency": "BID",
                    "remarks": "QHS",
                }
            ],
        }

        normalized, _, confidence, error = translate_and_normalize(discharge, rules)

        self.assertEqual(normalized["medications"][0]["frequency"], "twice daily")
        self.assertEqual(normalized["medications"][0]["remarks"], "at bedtime")
        self.assertIn("Blood Pressure", normalized["discharge_instructions"])
        self.assertEqual(confidence, 1.0)
        self.assertIsNone(error)

    def test_non_english_translation_requires_gateway_and_is_low_confidence_without_it(self):
        with patch.dict("os.environ", {"OPENAI_BASE_URL": "", "OPENAI_API_KEY": ""}):
            translated, confidence, _, error = translate_text(
                "Informe clínico", "Español", {}, None
            )

        self.assertEqual(language_code("Español"), "es")
        self.assertEqual(translated, "Informe clínico")
        self.assertEqual(confidence, 0.0)
        self.assertIn("OPENAI_BASE_URL", error)


class ReportTests(unittest.TestCase):
    def test_blocked_patient_does_not_get_a_discharge_summary(self):
        report = {
            "patient_id": "PTEST",
            "risk_level": "High",
            "risk_score": 9,
            "recommendation": "Urgent Attention",
            "release_status": "Blocked",
            "auto_approved": False,
            "missing_clinical_information": [],
            "discrepancies": [],
            "translation_confidence": 1.0,
            "total_bill_amount": 10,
            "payment_status": "PAID",
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "data" / "reports" / "PTEST"
            output.mkdir(parents=True)
            (output / "discharge_summary.json").write_text("stale", encoding="utf-8")
            (output / "discharge_summary.html").write_text("stale", encoding="utf-8")
            (output / "discharge_summary.pdf").write_text("stale", encoding="utf-8")

            paths = write_reports(root, "PTEST", report, {})

            self.assertIn("audit_json", paths)
            self.assertTrue(Path(paths["audit_pdf"]).is_file())
            self.assertNotIn("summary_json", paths)
            self.assertFalse((output / "discharge_summary.json").exists())
            self.assertFalse((output / "discharge_summary.html").exists())
            self.assertFalse((output / "discharge_summary.pdf").exists())

    def test_approved_summary_writes_pdf_with_patient_friendly_diagnosis(self):
        report = {
            "risk_level": "Low",
            "risk_score": 0,
            "recommendation": "Approve",
            "release_status": "Approved",
            "auto_approved": True,
            "missing_clinical_information": [],
            "discrepancies": [],
            "translation_confidence": 1.0,
            "total_bill_amount": 10,
            "payment_status": "PAID",
        }
        summary = {
            "patient": {"patient_name": "Test Patient", "patient_id": "PTEST"},
            "admission": {},
            "diagnosis": ["Hypertension"],
            "patient_friendly_diagnosis": ["Hypertension (high blood pressure)"],
            "prescriptions": [],
            "risk_level": "Low",
            "release_status": "Approved",
        }
        with tempfile.TemporaryDirectory() as temporary:
            paths = write_reports(Path(temporary), "PTEST", report, summary)

            self.assertTrue(Path(paths["summary_pdf"]).is_file())
            self.assertIn(
                "high blood pressure",
                Path(paths["summary_html"]).read_text(encoding="utf-8"),
            )
            import pdfplumber

            with pdfplumber.open(paths["summary_pdf"]) as document:
                self.assertIn(
                    "high blood pressure",
                    document.pages[0].extract_text(),
                )

    def test_human_approved_case_gets_discharge_summary(self):
        report = {
            "risk_level": "Medium",
            "risk_score": 4,
            "recommendation": "Approved by clinician following HITL review.",
            "release_status": "Approved by clinician (HITL)",
            "auto_approved": False,
            "human_approved": True,
            "missing_clinical_information": [],
            "discrepancies": [],
            "translation_confidence": 1.0,
            "total_bill_amount": 10,
            "payment_status": "PAID",
        }
        summary = {
            "patient": {"patient_name": "Test Patient"},
            "admission": {},
            "diagnosis": [],
            "prescriptions": [],
            "risk_level": "Medium",
            "release_status": "Approved by clinician (HITL)",
        }
        with tempfile.TemporaryDirectory() as temporary:
            paths = write_reports(Path(temporary), "PTEST", report, summary)

            self.assertIn("summary_json", paths)
            self.assertTrue(Path(paths["summary_html"]).is_file())
            self.assertTrue(Path(paths["summary_pdf"]).is_file())


class BatchTests(unittest.TestCase):
    def test_batch_uses_configured_workers_and_keeps_requested_order(self):
        with (
            patch(
                "langgraph_workflows.clinical_auditor_workflow.load_rules",
                return_value={"performance": {"batch_workers": 2}},
            ),
            patch(
                "langgraph_workflows.clinical_auditor_workflow.process_patient",
                side_effect=lambda root, patient_id: {"patient_id": patient_id},
            ),
        ):
            results = process_batch(Path("."), ["P1002", "P1001"])

        self.assertEqual([item["patient_id"] for item in results], ["P1002", "P1001"])


class ClinicalValidationTests(unittest.TestCase):
    def test_compares_medication_strength_and_frequency(self):
        findings = compare_medication_orders(
            [{
                "medicine_name": "Metformin",
                "strength": "500 mg",
                "frequency": "twice daily",
            }],
            [{"name": "Metformin", "dose": "250 mg", "frequency": "BID"}],
            {"risk_scoring_matrix": {"weights": {"medication_detail_conflict": 4}}},
        )

        self.assertEqual(
            [(item["type"], item["field"]) for item in findings],
            [("medication_detail_conflict", "strength")],
        )

    def test_validates_essential_medicine_and_followup_specialty(self):
        findings = validate_guidelines(
            {
                "medications": [{"medicine_name": "Metformin"}],
                "follow_up_appointment": "Cardiology appointment 2025-02-01",
                "discharge_date": "2025-01-01",
            },
            {
                "guidelines": {
                    "I50.9": {
                        "essential_meds": ["diuretic"],
                        "required_followup": "Primary Care within 14 days",
                    }
                }
            },
            {"guideline_medication_classes": {"diuretic": ["furosemide"]}},
        )

        self.assertEqual(
            {item["type"] for item in findings},
            {"guideline_medication_missing", "guideline_followup_mismatch"},
        )


class BillingTranslationTests(unittest.TestCase):
    def test_structured_translation_preserves_bill_ids_and_numbers(self):
        source_fields = {
            "bill_id": "INV-2026-1002",
            "patient_id": "P1002",
            "currency": "USD",
            "total_amount": 7088.58,
            "payment_status": "PAGADO",
            "line_items": [
                {
                    "item_code": "ROOM-CCU-001",
                    "description": "Cama UCC (3 noches)",
                    "qty": 3,
                }
            ],
        }
        translated_fields = {
            **source_fields,
            "payment_status": "PAID",
            "line_items": [
                {
                    "item_code": "ROOM-CCU-001",
                    "description": "CCU bed (3 nights)",
                    "qty": 3,
                }
            ],
        }
        response = SimpleNamespace(
            content=json.dumps({
                "translation": "Invoice total 7088.58",
                "confidence": 0.96,
                "clinical_fields": translated_fields,
            })
        )
        with patch("agents.translation_normalization_agent.get_model") as get_model:
            get_model.return_value.invoke.return_value = response
            translated_text, confidence, translated, error = translate_text(
                "Factura total 7088.58",
                "es",
                {},
                source_fields,
            )

        self.assertEqual(translated_text, "Invoice total 7088.58")
        self.assertEqual(confidence, 0.96)
        self.assertIsNone(error)
        self.assertEqual(translated["bill_id"], source_fields["bill_id"])
        self.assertEqual(translated["patient_id"], source_fields["patient_id"])
        self.assertEqual(translated["total_amount"], source_fields["total_amount"])
        self.assertEqual(translated["payment_status"], "PAID")
        self.assertEqual(
            translated["line_items"][0]["description"], "CCU bed (3 nights)"
        )

    def test_translation_rejects_changed_numeric_values(self):
        response = SimpleNamespace(
            content=json.dumps({
                "translation": "Invoice total 13.50",
                "confidence": 0.99,
            })
        )
        with patch("agents.translation_normalization_agent.get_model") as get_model:
            get_model.return_value.invoke.return_value = response
            translated, confidence, _, error = translate_text(
                "Factura total 12.50", "es", {}
            )

        self.assertEqual(translated, "Factura total 12.50")
        self.assertEqual(confidence, 0.0)
        self.assertIn("numeric values", error)

    def test_workflow_translates_non_english_structured_bill_fields(self):
        bill = {
            "bill_id": "INV-2026-1002",
            "patient_id": "P1002",
            "language": "es",
            "payment_status": "PAGADO",
            "total_amount": 7088.58,
            "line_items": [{"item_code": "ROOM-001", "description": "Cama", "qty": 3}],
        }
        translated_fields = {
            **bill,
            "payment_status": "PAID",
            "line_items": [
                {"item_code": "ROOM-001", "description": "Bed", "qty": 3}
            ],
        }
        with (
            patch(
                "langgraph_workflows.clinical_auditor_workflow.translate_and_normalize",
                return_value=({}, "", 1.0, None),
            ),
            patch(
                "langgraph_workflows.clinical_auditor_workflow.translate_text",
                return_value=("Invoice", 0.95, translated_fields, None),
            ) as translation,
        ):
            result = _translation_node({
                "discharge": {},
                "rules": {"normalization_standards": {}},
                "lab_report": {},
                "bill": bill,
            })

        self.assertEqual(translation.call_args.args[3]["bill_id"], "INV-2026-1002")
        self.assertEqual(result["bill"]["payment_status"], "PAID")
        self.assertEqual(result["bill"]["total_amount"], 7088.58)
        self.assertEqual(result["bill"]["line_items"][0]["description"], "Bed")


class WorkflowIntegrationTests(unittest.TestCase):
    def test_complete_workflow_releases_clean_record_and_writes_all_reports(self):
        discharge = {
            "patient_id": "P9999",
            "patient_name": "Test Patient",
            "age": 50,
            "gender": "Female",
            "address": "1 Test Street",
            "admission_date": "2025-01-01",
            "discharge_date": "2025-01-05",
            "ward": "Medical",
            "bed_no": "12",
            "attending_physician": "Dr. Test",
            "consulting_doctors": ["Dr. Specialist"],
            "discharge_diagnosis": ["Type 2 Diabetes Mellitus"],
            "medications": [{
                "sl_no": "1",
                "medicine_name": "Metformin",
                "strength": "500 mg",
                "dosage": "1 tablet",
                "frequency": "twice daily",
                "route": "oral",
                "period": "30 days",
                "remarks": "Take with food",
                "total_quantity": "60",
            }],
            "allergies": [],
            "allergies_present": True,
            "follow_up_appointment": "Endocrinology visit on 2025-01-10",
            "discharge_instructions": "Take medications as prescribed.",
            "language": "en",
            "discharge_ok": True,
        }
        bill = {
            "bill_id": "INV-9999",
            "patient_id": "P9999",
            "payment_status": "PAID",
            "total_amount": 100.0,
            "language": "en",
        }
        ehr = {
            "patient": {"primary_dx": ["E11.9"], "service_line": "Endocrinology"},
            "med_orders": {
                "med_orders": [{
                    "name": "Metformin",
                    "dose": "500 mg",
                    "frequency": "twice daily",
                }]
            },
            "labs": {"labs": []},
            "careplan": {"care_plan": {"followup_required": True}},
            "allergies": {"allergies": []},
            "guidelines": {
                "E11.9": {
                    "essential_meds": ["Metformin"],
                    "required_followup": "Endocrinology within 30 days",
                }
            },
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "configs").mkdir()
            (root / "configs" / "rules.yaml").write_bytes(
                (ROOT / "configs" / "rules.yaml").read_bytes()
            )
            doctor_dir = root / "data" / "incoming" / "doctor_reports"
            bill_dir = root / "data" / "incoming" / "bills"
            doctor_dir.mkdir(parents=True)
            bill_dir.mkdir(parents=True)
            (doctor_dir / "P9999_discharge.json").write_text(
                json.dumps(discharge), encoding="utf-8"
            )
            (bill_dir / "P9999_bill.json").write_text(
                json.dumps(bill), encoding="utf-8"
            )

            def invoke_workflow(
                corrections=None,
                human_review=None,
            ):
                return build_workflow().invoke({
                    "project_root": root,
                    "patient_id": "P9999",
                    "rules": load_rules(root),
                    "corrections": corrections or {},
                    "human_review": human_review,
                    "tool_calls": [],
                })

            with patch(
                "langgraph_workflows.clinical_auditor_workflow.fetch_ehr_record",
                return_value=ehr,
            ):
                result = invoke_workflow()
                self.assertTrue(result["audit_report"]["auto_approved"])
                self.assertEqual(
                    result["summary"]["patient_friendly_diagnosis"],
                    ["Type 2 Diabetes Mellitus (type 2 diabetes (high blood sugar))"],
                )
                for output_path in result["output_paths"].values():
                    self.assertTrue(Path(output_path).is_file())

                medium_approved = invoke_workflow(
                    corrections={"discharge_diagnosis": ["Hypertension"]},
                    human_review={
                        "decision": "approve",
                        "reviewer": "Dr. Test",
                        "notes": "Reviewed medium-risk diagnosis mismatch.",
                    },
                )
                self.assertEqual(medium_approved["audit_report"]["risk_level"], "Medium")
                self.assertTrue(
                    medium_approved["audit_report"]["human_approval_eligible"]
                )
                self.assertTrue(medium_approved["audit_report"]["human_approved"])
                self.assertFalse(medium_approved["audit_report"]["auto_approved"])
                self.assertIn("summary_json", medium_approved["output_paths"])

                guarded_approval = invoke_workflow(
                    corrections={
                        "medications": [{
                            **discharge["medications"][0],
                            "strength": "250 mg",
                        }]
                    },
                    human_review={
                        "decision": "approve",
                        "reviewer": "Dr. Test",
                        "notes": "Attempt to approve with an unresolved guardrail.",
                    },
                )
                self.assertFalse(
                    guarded_approval["audit_report"]["human_approval_eligible"]
                )
                self.assertFalse(guarded_approval["audit_report"]["human_approved"])
                self.assertNotIn("summary_json", guarded_approval["output_paths"])


class RagTests(unittest.TestCase):
    def test_out_of_context_question_returns_idk_without_generation(self):
        with (
            patch("agents.rag_agents.qa.index_patient_records", return_value={"chunks": [], "vectors": []}),
            patch("agents.rag_agents.qa.retrieve_relevant_records", return_value={"ranked_context": []}),
            patch("agents.rag_agents.qa.generate_grounded_answer", side_effect=AssertionError("must not generate")),
        ):
            result = _build_qa_graph().invoke({"question": "unrelated question"})

        self.assertEqual(result["answer"], "I don't know.")
        self.assertEqual(result["reflection"]["relevance"], 0.0)

    def test_augmentation_reranks_by_lexical_relevance(self):
        result = augment_with_relevant_context({
            "question": "What is the follow up plan?",
            "ranked_context": [
                {"source": "a", "text": "Discharge medications listed.", "similarity": 0.9},
                {"source": "b", "text": "Follow up with cardiology next week.", "similarity": 0.7},
            ],
        })

        self.assertEqual(result["ranked_context"][0]["source"], "b")

    def test_chroma_index_persists_and_retrieves_patient_documents(self):
        class FakeEmbeddings:
            model = "local-test-embedding"

            def embed_documents(self, texts):
                return [[float(len(text)), 1.0] for text in texts]

            def embed_query(self, text):
                return [float(len(text)), 1.0]

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            doctor_dir = root / "data" / "incoming" / "doctor_reports"
            doctor_dir.mkdir(parents=True)
            (doctor_dir / "PTEST_demo.txt").write_text(
                "Follow up with cardiology in two weeks.", encoding="utf-8"
            )
            state = {
                "project_root": root,
                "patient_id": "PTEST",
                "question": "cardiology follow up",
            }
            try:
                with (
                    patch.dict(
                        "os.environ",
                        {
                            "OPENAI_BASE_URL": "https://gateway.example/v1",
                            "OPENAI_API_KEY": "test-key",
                        },
                    ),
                    patch("agents.rag_agents.indexing_agent.get_embeddings", return_value=FakeEmbeddings()),
                    patch("agents.rag_agents.retrieval_agent.get_embeddings", return_value=FakeEmbeddings()),
                ):
                    index = index_patient_records(state)
                    retrieved = retrieve_relevant_records(state)
            finally:
                for system in list(SharedSystemClient._identifier_to_system.values()):
                    system.stop()
                SharedSystemClient.clear_system_cache()
                gc.collect()

        self.assertGreater(index["chunk_count"], 0)
        self.assertEqual(retrieved["ranked_context"][0]["source"], "PTEST_demo.txt")
        self.assertIn("cardiology", retrieved["ranked_context"][0]["text"].lower())


class ModelFactoryTests(unittest.TestCase):
    def test_chat_model_factory_uses_env_gateway_settings(self):
        with (
            patch.dict(
                "os.environ",
                {
                    "OPENAI_BASE_URL": "https://gateway.example/v1",
                    "OPENAI_API_KEY": "test-key",
                    "LLM_QA_MODEL": "gpt-5.4-mini",
                },
            ),
            patch("agents.model_factory.ChatOpenAI") as chat_model,
        ):
            get_model("qa", temperature=0)

        chat_model.assert_called_once_with(
            model="gpt-5.4-mini",
            base_url="https://gateway.example/v1",
            api_key="test-key",
            temperature=0,
        )

    def test_translation_model_has_bounded_timeout_without_retries(self):
        with (
            patch.dict(
                "os.environ",
                {
                    "OPENAI_BASE_URL": "https://gateway.example/v1",
                    "OPENAI_API_KEY": "test-key",
                },
            ),
            patch("agents.model_factory.ChatOpenAI") as chat_model,
        ):
            get_model("translation", temperature=0)

        chat_model.assert_called_once_with(
            model="global.anthropic.claude-haiku-5-5",
            base_url="https://gateway.example/v1",
            api_key="test-key",
            temperature=0,
            request_timeout=30,
            max_retries=0,
        )

    def test_embedding_factory_uses_env_model_and_gateway(self):
        with (
            patch.dict(
                "os.environ",
                {
                    "OPENAI_BASE_URL": "https://gateway.example/v1",
                    "OPENAI_API_KEY": "test-key",
                    "LLM_EMBEDDING_MODEL": "text-embedding-3-small",
                },
            ),
            patch("agents.model_factory.OpenAIEmbeddings") as embeddings,
        ):
            get_embeddings()

        embeddings.assert_called_once_with(
            model="text-embedding-3-small",
            base_url="https://gateway.example/v1",
            api_key="test-key",
        )


if __name__ == "__main__":
    unittest.main()
