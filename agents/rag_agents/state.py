from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict


class QAState(TypedDict, total=False):
    question: str
    project_root: Path
    patient_id: str
    chunks: list[dict[str, str]]
    vectors: list[list[float]]
    query_vector: list[float]
    ranked_context: list[dict[str, Any]]
    answer: str
    reflection: dict[str, Any]
