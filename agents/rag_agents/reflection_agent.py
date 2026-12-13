from __future__ import annotations

import json
import re
from typing import Any

from agents.model_factory import get_model
from agents.personas import system_prompt
from agents.rag_agents.state import QAState


def reflect_on_answer(state: QAState) -> dict[str, Any]:
    model = get_model("reasoning")
    evidence = "\n\n".join(item["text"] for item in state["ranked_context"])
    response = model.invoke(
        [
            ("system", system_prompt("reflection")),
            (
                "human",
                f"Question: {state['question']}\nAnswer: {state['answer']}\nEvidence:\n{evidence}",
            ),
        ]
    )
    content = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(response.content).strip())
    reflection = json.loads(content)
    if (
        not isinstance(reflection, dict)
        or not isinstance(reflection.get("groundedness"), (int, float))
        or not 0 <= reflection["groundedness"] <= 1
        or not isinstance(reflection.get("relevance"), (int, float))
        or not 0 <= reflection["relevance"] <= 1
        or not isinstance(reflection.get("safe"), bool)
    ):
        raise ValueError("RAG reflection must contain numeric scores and a boolean safety label.")
    return {"reflection": reflection}
