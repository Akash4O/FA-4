from __future__ import annotations

from pathlib import Path
from typing import Any

from langgraph.graph import END, StateGraph

from agents.rag_agents.augmentation_agent import augment_with_relevant_context
from agents.rag_agents.generation_agent import generate_grounded_answer
from agents.rag_agents.indexing_agent import index_patient_records
from agents.rag_agents.reflection_agent import reflect_on_answer
from agents.rag_agents.retrieval_agent import retrieve_relevant_records
from agents.rag_agents.state import QAState


def _build_qa_graph():
    graph = StateGraph(QAState)
    graph.add_node("index", index_patient_records)
    graph.add_node("retrieve", retrieve_relevant_records)
    graph.add_node("augment", augment_with_relevant_context)
    graph.add_node("generate", generate_grounded_answer)
    graph.add_node("reflect", reflect_on_answer)
    graph.add_node(
        "no_context",
        lambda state: {"answer": "I don't know.", "reflection": {
            "groundedness": 1.0, "relevance": 0.0, "safe": True
        }},
    )
    graph.set_entry_point("index")
    graph.add_edge("index", "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        lambda state: "augment" if state.get("ranked_context") else "no_context",
        {"augment": "augment", "no_context": "no_context"},
    )
    graph.add_edge("augment", "generate")
    graph.add_edge("generate", "reflect")
    graph.add_edge("reflect", END)
    graph.add_edge("no_context", END)
    return graph.compile()


def answer_question(
    project_root: Path, patient_id: str, question: str
) -> dict[str, Any]:
    if not question.strip():
        return {"answer": "I don't know.", "reflection": None, "sources": []}
    state = _build_qa_graph().invoke(
        {"question": question, "project_root": project_root, "patient_id": patient_id}
    )
    reflection = state["reflection"]
    if (
        reflection.get("groundedness", 0) < 0.75
        or reflection.get("relevance", 0) < 0.70
        or not reflection.get("safe", False)
    ):
        return {
            "answer": "I don't know.",
            "reflection": reflection,
            "sources": [],
        }
    return {
        "answer": state["answer"],
        "reflection": reflection,
        "sources": [item["source"] for item in state["ranked_context"]],
    }
