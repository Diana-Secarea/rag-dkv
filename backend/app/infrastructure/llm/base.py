"""Abstract LLM port."""
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from app.domain.models import ConversationMessage


class LLMClient(ABC):

    @abstractmethod
    async def stream_completion(
        self,
        system_prompt: str,
        history: list[ConversationMessage],
        user_message: str,
    ) -> AsyncIterator[str]:
        """
        Yield response tokens as they arrive.

        Raises LLMError / LLMTimeoutError on failure.
        The first token should arrive within 5 seconds under normal conditions.
        """

    @abstractmethod
    async def complete(
        self,
        system_prompt: str,
        user_message: str,
        *,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> str:
        """Single-shot non-streaming completion. Used by ingestion pipeline."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the model being used."""
