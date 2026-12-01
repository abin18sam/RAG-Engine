"""LLM adapters and retry wrapper."""

import os
from typing import Callable, Dict, List

from .config import IngestionConfig
from .models import LLMError, MissingDependencyError
from .retry import retrying_llm

Messages = List[Dict[str, str]]
LLM = Callable[[Messages], str]


def openai_compatible_llm(config: IngestionConfig) -> LLM:
    if not config.llm_model:
        raise ValueError("Set llm_model in the ingestion configuration before creating an LLM")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise MissingDependencyError(
            "The OpenAI-compatible LLM requires `openai`; install it with `pip install openai`"
        ) from exc

    client = OpenAI(
        base_url=config.api_base_url,
        api_key=os.environ.get(config.api_key_env),
    )

    def call(messages: Messages) -> str:
        response = client.chat.completions.create(model=config.llm_model, messages=messages)
        content = response.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            raise LLMError("LLM returned an empty or invalid response")
        return content

    return call


def with_configured_retries(llm: LLM, config: IngestionConfig) -> LLM:
    return retrying_llm(llm, config.max_retries, config.backoff_seconds)
