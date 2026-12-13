from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings

from agents.extractor_agent import extract_document
from agents.model_factory import gateway_settings, get_embeddings
from agents.monitor_agent import find_patient_document
from agents.rag_agents.state import QAState


def _chunks_for_patient(project_root: Path, patient_id: str) -> list[dict[str, str]]:
    inbox = project_root / "data" / "incoming"
    chunks = []
    for category in ("doctor_reports", "lab_reports", "bills"):
        path = find_patient_document(inbox / category, patient_id)
        if path is None:
            continue
        text, _ = extract_document(path)
        parts = [part.strip() for part in text.splitlines() if part.strip()]
        for start in range(0, len(parts), 8):
            chunks.append({"source": path.name, "text": "\n".join(parts[start:start + 8])})
    report_path = project_root / "data" / "reports" / patient_id / "audit_report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        chunks.append({"source": report_path.name, "text": json.dumps(report, ensure_ascii=False)})
        for field in (
            "translated_discharge_text",
            "translated_lab_text",
            "translated_bill_text",
        ):
            if report.get(field):
                chunks.append({"source": field, "text": report[field]})
    if not chunks:
        raise FileNotFoundError(f"No documents found for {patient_id}")
    return chunks


def _client(path: Path):
    return chromadb.PersistentClient(
        path=str(path),
        settings=Settings(anonymized_telemetry=False),
    )


def _collection_name(patient_id: str) -> str:
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", patient_id).lower()
    return f"patient_{safe_id}"


def index_patient_records(state: QAState) -> dict[str, Any]:
    project_root = state["project_root"]
    patient_id = state["patient_id"]
    chunks = _chunks_for_patient(project_root, patient_id)
    base_url, _ = gateway_settings()
    content_hash = hashlib.sha256(
        json.dumps(chunks, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    endpoint_hash = hashlib.sha256(base_url.encode("utf-8")).hexdigest()
    index_path = project_root / "data" / "reports" / patient_id / "chroma"
    index_path.mkdir(parents=True, exist_ok=True)
    manifest_path = index_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    collection = _client(index_path).get_or_create_collection(
        name=_collection_name(patient_id),
        metadata={"hnsw:space": "cosine"},
    )
    embeddings = get_embeddings()
    if (
        manifest.get("content_hash") != content_hash
        or manifest.get("endpoint_hash") != endpoint_hash
        or manifest.get("embedding_model") != embeddings.model
        or collection.count() != len(chunks)
    ):
        existing_ids = collection.get(include=[])["ids"]
        if existing_ids:
            collection.delete(ids=existing_ids)
        vectors = embeddings.embed_documents([chunk["text"] for chunk in chunks])
        ids = [
            hashlib.sha256(
                f"{index}:{chunk['source']}:{chunk['text']}".encode("utf-8")
            ).hexdigest()
            for index, chunk in enumerate(chunks)
        ]
        collection.upsert(
            ids=ids,
            documents=[chunk["text"] for chunk in chunks],
            embeddings=vectors,
            metadatas=[{"source": chunk["source"]} for chunk in chunks],
        )
        manifest_path.write_text(
            json.dumps(
                {
                    "content_hash": content_hash,
                    "endpoint_hash": endpoint_hash,
                    "embedding_model": embeddings.model,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return {
        "index_path": str(index_path),
        "collection_name": collection.name,
        "chunk_count": len(chunks),
    }
