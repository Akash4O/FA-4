from __future__ import annotations

import json
import re
from typing import Any

from openai import OpenAIError

from agents.model_factory import get_model
from agents.personas import system_prompt

_NUMBER_TOKEN = re.compile(r"\d+(?:[.,]\d+)*")
_IDENTITY_FIELDS = {
    "bill_id",
    "currency",
    "language",
    "medicine_name",
    "patient_id",
    "patient_name",
    "sl_no",
    "source_file",
    "vendor_name",
}


def _validate_translation_preservation(
    original: Any, translated: Any, path: str = ""
) -> None:
    if isinstance(original, dict):
        if not isinstance(translated, dict) or set(original) != set(translated):
            raise ValueError(f"Translation changed structured fields at {path or 'root'}.")
        for key, value in original.items():
            field_path = f"{path}.{key}" if path else key
            field_name = str(key).casefold()
            if (
                field_name in _IDENTITY_FIELDS
                or field_name.endswith(("_id", "_code", "_date"))
            ) and translated[key] != value:
                raise ValueError(f"Translation changed a protected field: {field_path}.")
            _validate_translation_preservation(value, translated[key], field_path)
        return
    if isinstance(original, list):
        if not isinstance(translated, list) or len(original) != len(translated):
            raise ValueError(f"Translation changed list structure at {path}.")
        for index, (source_item, translated_item) in enumerate(zip(original, translated)):
            _validate_translation_preservation(
                source_item, translated_item, f"{path}[{index}]"
            )
        return
    if isinstance(original, str):
        if not isinstance(translated, str):
            raise ValueError(f"Translation changed a text value at {path}.")
        if _NUMBER_TOKEN.findall(original) != _NUMBER_TOKEN.findall(translated):
            raise ValueError(f"Translation changed numeric values at {path}.")
        return
    if translated != original or type(translated) is not type(original):
        raise ValueError(f"Translation changed a non-text value at {path}.")


def language_code(value: str | None) -> str:
    language = str(value or "en").strip().casefold()
    names = {
        "english": "en",
        "español": "es",
        "spanish": "es",
        "deutsch": "de",
        "german": "de",
        "français": "fr",
        "french": "fr",
        "हिंदी": "hi",
        "hindi": "hi",
        "nederlands": "nl",
        "dutch": "nl",
    }
    return names.get(language, language)


def _normalize_abbreviations(text: str, standards: dict[str, Any]) -> str:
    result = text
    mapping = standards.get("abbreviation_map", {})
    for abbreviation, expansion in sorted(mapping.items(), key=lambda item: -len(item[0])):
        result = re.sub(
            rf"(?<![A-Za-z0-9]){re.escape(abbreviation)}(?![A-Za-z0-9])",
            str(expansion),
            result,
            flags=re.IGNORECASE,
        )
    return result


def _normalize_fields(discharge: dict[str, Any], standards: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(discharge)
    for field in ("discharge_diagnosis", "allergies"):
        if isinstance(normalized.get(field), str):
            normalized[field] = [normalized[field]]
        normalized[field] = [
            _normalize_abbreviations(str(value), standards)
            for value in (normalized.get(field) or [])
        ]
    for field in ("follow_up_appointment", "discharge_instructions"):
        if normalized.get(field):
            normalized[field] = _normalize_abbreviations(str(normalized[field]), standards)
    normalized["medications"] = [
        {
            **medication,
            "frequency": _normalize_abbreviations(
                str(medication.get("frequency", "")), standards
            ),
            "remarks": _normalize_abbreviations(
                str(medication.get("remarks", "")), standards
            ),
        }
        for medication in (normalized.get("medications") or [])
    ]
    return normalized


def translate_text(
    text: str,
    language: str | None,
    standards: dict[str, Any],
    clinical_fields: dict[str, Any] | None = None,
) -> tuple[str, float, dict[str, Any] | None, str | None]:
    if language_code(language) in {"en", "eng"}:
        return _normalize_abbreviations(text, standards), 1.0, clinical_fields, None
    fields_instruction = (
        " Also return clinical_fields with the same keys and structure as the supplied "
        "JSON, translating text values while preserving IDs, numbers, dates, and codes."
        if clinical_fields is not None
        else ""
    )
    try:
        response = get_model("translation", temperature=0).invoke(
            [
                (
                    "system",
                    system_prompt("translation_normalization")
                    + " Translate clinical content into clear English without adding, "
                    "removing, or changing clinical facts. Preserve patient identifiers, "
                    "medicine names, strengths, quantities, dates, and codes. Return only "
                    "JSON with keys translation (full translated text) and confidence "
                    f"(number from 0 to 1).{fields_instruction}",
                ),
                (
                    "human",
                    f"Clinical text:\n{text}"
                    + (
                        "\n\nExtracted fields JSON:\n"
                        + json.dumps(clinical_fields, ensure_ascii=False)
                        if clinical_fields is not None
                        else ""
                    ),
                ),
            ]
        )
        content = str(response.content).strip()
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content)
        translated = json.loads(content)
        translated_text = translated["translation"]
        if not isinstance(translated_text, str):
            raise ValueError("Translation text must be a string.")
        confidence = float(translated["confidence"])
        if not 0 <= confidence <= 1:
            raise ValueError("Translation confidence must be between 0 and 1.")
        _validate_translation_preservation(text, translated_text, "translation")
        values = translated.get("clinical_fields")
        if clinical_fields is not None and not isinstance(values, dict):
            raise ValueError("Translation clinical_fields must be a JSON object.")
        if clinical_fields is not None and not set(clinical_fields).issubset(values):
            raise ValueError("Translation omitted one or more requested clinical fields.")
        if clinical_fields is not None:
            _validate_translation_preservation(
                clinical_fields, values, "clinical_fields"
            )
        elif values is not None and not isinstance(values, dict):
            raise ValueError("Translation clinical_fields must be a JSON object.")
        return (
            _normalize_abbreviations(translated_text, standards),
            confidence,
            values,
            None,
        )
    except (OpenAIError, RuntimeError, ValueError, KeyError, json.JSONDecodeError) as error:
        return _normalize_abbreviations(text, standards), 0.0, None, str(error)


def translate_and_normalize(
    discharge: dict[str, Any], rules: dict[str, Any]
) -> tuple[dict[str, Any], str, float, str | None]:
    normalized = dict(discharge)
    source = str(discharge.get("raw_text", ""))
    language = language_code(discharge.get("language"))
    standards = rules.get("normalization_standards", {})
    translatable_fields = {
        field: discharge.get(field)
        for field in (
            "discharge_diagnosis",
            "allergies",
            "follow_up_appointment",
            "discharge_instructions",
            "medications",
        )
    }
    if language in {"en", "eng"}:
        translated_text = _normalize_abbreviations(source, standards)
        confidence = 1.0
        clinical_values = translatable_fields
        error = None
    else:
        translated_text, confidence, clinical_values, error = translate_text(
            source, language, standards, translatable_fields
        )
    if clinical_values:
        for field in translatable_fields:
            if field in clinical_values:
                normalized[field] = clinical_values[field]
    if isinstance(normalized.get("discharge_diagnosis"), str):
        normalized["discharge_diagnosis"] = [normalized["discharge_diagnosis"]]
    if isinstance(normalized.get("allergies"), str):
        normalized["allergies"] = [normalized["allergies"]]
    if isinstance(normalized.get("medications"), list):
        normalized["medications"] = [
            {
                "sl_no": str(med.get("sl_no", index)),
                "medicine_name": str(med.get("medicine_name", med.get("name", ""))),
                "strength": str(med.get("strength", "")),
                "dosage": str(med.get("dosage", "")),
                "frequency": str(med.get("frequency", "")),
                "route": str(med.get("route", "")),
                "period": str(med.get("period", "")),
                "remarks": str(med.get("remarks", "")),
                "total_quantity": str(med.get("total_quantity", "")),
            }
            for index, med in enumerate(normalized["medications"], start=1)
            if isinstance(med, dict)
        ]
    return _normalize_fields(normalized, standards), translated_text, confidence, error
