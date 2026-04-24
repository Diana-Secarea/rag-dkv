"""
Anthropic Claude client with streaming support.

Why Claude / Anthropic
──────────────────────
  • Excellent multilingual quality (German + English without degradation)
  • Native streaming API with low time-to-first-token
  • Strong instruction-following — critical for prompt guardrails
  • claude-sonnet-4-6 balances quality and latency well for PoC requirements

The client is async-native and streams tokens directly from the Anthropic
SSE endpoint to our FastAPI response, minimising memory use and keeping
latency low.
"""
from collections.abc import AsyncIterator

import anthropic
import structlog

from app.core.config import Settings
from app.domain.exceptions import LLMError, LLMTimeoutError
from app.domain.models import ConversationMessage
from app.infrastructure.llm.base import LLMClient

logger = structlog.get_logger(__name__)


class AnthropicClient(LLMClient):
    def __init__(self, settings: Settings) -> None:
        self._model = settings.llm_model
        self._max_tokens = settings.llm_max_tokens
        self._temperature = settings.llm_temperature
        # The async client handles connection pooling internally
        self._client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)

    async def stream_completion(
        self,
        system_prompt: str,
        history: list[ConversationMessage],
        user_message: str,
    ) -> AsyncIterator[str]:
        messages = [
            {"role": msg.role, "content": msg.content} for msg in history
        ]
        messages.append({"role": "user", "content": user_message})

        try:
            async with self._client.messages.stream(
                model=self._model,
                max_tokens=self._max_tokens,
                temperature=self._temperature,
                system=system_prompt,
                messages=messages,
            ) as stream:
                async for text in stream.text_stream:
                    yield text

        except anthropic.APITimeoutError as exc:
            raise LLMTimeoutError("LLM API timed out") from exc
        except anthropic.AuthenticationError as exc:
            # Do NOT log the key
            raise LLMError("LLM authentication failed — check ANTHROPIC_API_KEY") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("LLM rate limit exceeded — please retry shortly") from exc
        except anthropic.APIError as exc:
            raise LLMError(f"LLM API error: {exc.message}") from exc

    async def complete(self, system_prompt: str, user_message: str, *, max_tokens: int = 2048, temperature: float = 0.0) -> str:
        parts: list[str] = []
        async for token in self.stream_completion(system_prompt, [], user_message):
            parts.append(token)
        return "".join(parts)

    @property
    def model_name(self) -> str:
        return self._model
