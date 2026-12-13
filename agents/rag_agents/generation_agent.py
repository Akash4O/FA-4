from __future__ import annotations

from typing import Any

from agents.model_factory import get_model
from agents.personas import system_prompt
from agents.rag_agents.state import QAState


def generate_grounded_answer(state: QAState) -> dict[str, Any]:
    context = "\n\n".join(
        f"Source: {item['source']}\n{item['text']}" for item in state["ranked_context"]
    )
    model = get_model("qa")
    response = model.invoke(
        [
            ("system", system_prompt("generation")),
            ("human", f"Question: {state['question']}\n\nContext:\n{context}"),
        ]
    )
    return {"answer": str(response.content)}
