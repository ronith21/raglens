"""Primary LLM with an automatic fallback when the primary provider fails."""

import logging
import threading
from collections.abc import Iterator

from raglens.llm.base import BaseLLM, GenerationRequest, LLMError

logger = logging.getLogger(__name__)


class FallbackLLM(BaseLLM):
    """Calls ``primary``; on :class:`LLMError` answers with ``fallback`` instead.

    The reason for the last fallback is kept per thread in :attr:`degraded_reason` (empty when
    the primary answered), so the pipeline can attach a warning to that answer. When streaming,
    the fallback is only used if the primary fails before its first piece; a failure after text
    has been sent is raised, because the two answers cannot be spliced together.
    """

    def __init__(self, primary: BaseLLM, fallback: BaseLLM) -> None:
        self.primary = primary
        self.fallback = fallback
        self.name = primary.name
        self._state = threading.local()

    @property
    def degraded_reason(self) -> str:
        """Why the last call on this thread used the fallback ("" if it did not)."""
        reason: str = getattr(self._state, "reason", "")
        return reason

    def _degrade(self, exc: LLMError) -> None:
        self._state.reason = f"{self.primary.name} failed ({exc}); answered by {self.fallback.name}"
        logger.warning("LLM fallback: %s", self._state.reason)

    def generate(self, request: GenerationRequest) -> str:
        """Answer with the primary provider, or with the fallback if it fails."""
        self._state.reason = ""
        try:
            return self.primary.generate(request)
        except LLMError as exc:
            self._degrade(exc)
            return self.fallback.generate(request)

    def stream(self, request: GenerationRequest) -> Iterator[str]:
        """Stream from the primary provider, falling back if it fails before any output."""
        self._state.reason = ""
        started = False
        try:
            for piece in self.primary.stream(request):
                started = True
                yield piece
            return
        except LLMError as exc:
            if started:
                raise
            self._degrade(exc)
        yield from self.fallback.stream(request)
