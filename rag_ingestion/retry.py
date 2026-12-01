"""Small retry helpers shared by embedding and language-model calls."""

import logging
import time
from typing import Callable, TypeVar

T = TypeVar("T")
LOGGER = logging.getLogger(__name__)


def retry_call(
    operation: Callable[[], T],
    max_retries: int,
    backoff_seconds: float,
    logger: logging.Logger = LOGGER,
    operation_name: str = "request",
) -> T:
    """Run an operation with bounded exponential backoff; propagate the final error."""
    for attempt in range(1, max_retries + 1):
        try:
            return operation()
        except Exception:
            if attempt == max_retries:
                logger.exception("%s failed after %d attempt(s)", operation_name, attempt)
                raise
            delay = backoff_seconds * (2 ** (attempt - 1))
            logger.warning(
                "%s failed on attempt %d/%d; retrying in %.2f seconds",
                operation_name,
                attempt,
                max_retries,
                delay,
                exc_info=True,
            )
            if delay:
                time.sleep(delay)
    raise RuntimeError("retry loop exited unexpectedly")


def retrying_llm(
    llm: Callable,
    max_retries: int,
    backoff_seconds: float,
    logger: logging.Logger = LOGGER,
) -> Callable:
    """Wrap an LLM callable so transient request failures are retried."""
    def call(messages):
        return retry_call(
            lambda: llm(messages),
            max_retries=max_retries,
            backoff_seconds=backoff_seconds,
            logger=logger,
            operation_name="LLM request",
        )

    return call
