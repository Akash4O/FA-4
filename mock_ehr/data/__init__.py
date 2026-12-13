from __future__ import annotations

import json
from pathlib import Path
from typing import Any


_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "ehr_mock_data"


def _load_dataset(filename: str) -> dict[str, Any]:
    path = _DATA_DIR / filename
    with path.open(encoding="utf-8") as file:
        dataset = json.load(file)
    if not isinstance(dataset, dict):
        raise ValueError(f"Mock EHR dataset must contain a JSON object: {path}")
    return dataset


PATIENTS = _load_dataset("patients.json")
MED_ORDERS = _load_dataset("meds.json")
LABS = _load_dataset("labs.json")
CARE_PLANS = _load_dataset("careplans.json")
ALLERGIES = _load_dataset("allergies.json")
GUIDELINES = _load_dataset("guidelines.json")
