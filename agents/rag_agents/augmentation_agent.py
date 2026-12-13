from __future__ import annotations

import re
from typing import Any

from agents.rag_agents.state import QAState


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "for", "from",
    "has", "have", "how", "in", "is", "it", "of", "on", "or", "the", "to", "was",
    "were", "what", "when", "where", "which", "who", "with",
}


def augment_with_relevant_context(state: QAState) -> dict[str, Any]:
    query_terms = {
        token for token in re.findall(r"[a-z0-9]+", state["question"].casefold())
        if token not in _STOPWORDS
    }
    rescored = []
    for item in state.get("ranked_context", []):
        document_terms = set(re.findall(r"[a-z0-9]+", item["text"].casefold()))
        lexical_score = len(query_terms & document_terms) / max(1, len(query_terms))
        similarity = float(item.get("similarity", 0.0))
        rescored.append(
            {
                **item,
                "rerank_score": 0.75 * similarity + 0.25 * lexical_score,
            }
        )
    rescored.sort(key=lambda item: item["rerank_score"], reverse=True)
    return {"ranked_context": rescored[:4]}
