from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings


ModelPurpose = Literal["translation", "reasoning", "qa", "vision"]

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_MODEL_ENV = {
    "translation": "LLM_TRANSLATION_MODEL",
    "reasoning": "LLM_REASONING_MODEL",
    "qa": "LLM_QA_MODEL",
    "vision": "LLM_VISION_MODEL",
}
_MODEL_DEFAULTS = {
    "translation": "global.anthropic.claude-haiku-5-5",
    "reasoning": "global.anthropic.claude-haiku-5-5",
    "qa": "gpt-5.4-mini",
    "vision": "gpt-5.4-mini",
}
_TRANSLATION_REQUEST_TIMEOUT_SECONDS = 30


def load_environment() -> None:
    load_dotenv(_PROJECT_ROOT / ".env", override=False)


def gateway_settings() -> tuple[str, str]:
    load_environment()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not base_url or not api_key:
        raise RuntimeError(
            "Configure OPENAI_BASE_URL and OPENAI_API_KEY in the project .env file."
        )
    return base_url, api_key


def get_model(
    purpose: ModelPurpose,
    *,
    temperature: float | None = None,
) -> ChatOpenAI:
    if purpose not in _MODEL_ENV:
        raise ValueError(f"Unsupported model purpose: {purpose}")
    base_url, api_key = gateway_settings()
    model_name = os.getenv(_MODEL_ENV[purpose], _MODEL_DEFAULTS[purpose]).strip()
    if not model_name:
        raise RuntimeError(f"Configure {_MODEL_ENV[purpose]} in the project .env file.")
    options = {
        "model": model_name,
        "base_url": base_url,
        "api_key": api_key,
    }
    if temperature is not None:
        options["temperature"] = temperature
    if purpose == "translation":
        options["request_timeout"] = _TRANSLATION_REQUEST_TIMEOUT_SECONDS
        options["max_retries"] = 0
    return ChatOpenAI(**options)


def get_embeddings() -> OpenAIEmbeddings:
    base_url, api_key = gateway_settings()
    model_name = os.getenv(
        "LLM_EMBEDDING_MODEL", "text-embedding-3-small"
    ).strip()
    if not model_name:
        raise RuntimeError("Configure LLM_EMBEDDING_MODEL in the project .env file.")
    return OpenAIEmbeddings(
        model=model_name,
        base_url=base_url,
        api_key=api_key,
    )
