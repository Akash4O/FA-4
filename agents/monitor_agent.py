from __future__ import annotations

import re
from pathlib import Path


def patient_ids(inbox: Path) -> list[str]:
    doctor_dir = inbox / "doctor_reports"
    ids = set()
    for path in doctor_dir.iterdir():
        if path.is_file() and ".ocr." not in path.name:
            match = re.match(r"(P\d+)_", path.name)
            if match:
                ids.add(match.group(1))
    return sorted(ids)


def find_patient_document(folder: Path, patient_id: str) -> Path | None:
    candidates = sorted(folder.glob(f"{patient_id}_*"))
    return next(
        (path for path in candidates if path.is_file() and ".ocr." not in path.name),
        None,
    )
