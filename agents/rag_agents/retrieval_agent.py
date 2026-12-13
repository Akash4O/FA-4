from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings

from agents.model_factory import get_embeddings
from agents.rag_agents.indexing_agent import _collection_name
from agents.rag_agents.state import QAState


def retrieve_relevant_records(state: QAState) -> dict[str, Any]:
    index_path = (
        state["project_root"]
        / "data"
        / "reports"
        / state["patient_id"]
        / "chroma"
    )
    if not index_path.exists():
        return {"ranked_context": []}
    client = chromadb.PersistentClient(
        path=str(index_path),
        settings=Settings(anonymized_telemetry=False),
    )
    collection_name = _collection_name(state["patient_id"])
    if collection_name not in {
        getattr(collection, "name", collection)
        for collection in client.list_collections()
    }:
        return {"ranked_context": []}
    collection = client.get_collection(name=collection_name)
    count = collection.count()
    if not count:
        return {"ranked_context": []}
    query_vector = get_embeddings().embed_query(state["question"])
    result = collection.query(
        query_embeddings=[query_vector],
        n_results=min(5, count),
        include=["documents", "metadatas", "distances"],
    )
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    ranked = []
    for document, metadata, distance in zip(documents, metadatas, distances):
        ranked.append(
            {
                "text": document,
                "source": (metadata or {}).get("source", "unknown"),
                "similarity": 1.0 - float(distance),
            }
        )
    return {"ranked_context": ranked}
