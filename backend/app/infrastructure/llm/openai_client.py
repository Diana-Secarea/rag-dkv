"""OpenAI client for GPT-4o (parsing) and GPT-4.1-mini (enhancement)."""
from __future__ import annotations

from collections.abc import AsyncIterator

import openai
import structlog

from app.core.config import Settings
from app.domain.exceptions import LLMError, LLMTimeoutError
from app.domain.models import ConversationMessage
from app.infrastructure.llm.base import LLMClient

logger = structlog.get_logger(__name__)


class OpenAIClient(LLMClient):
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = openai.AsyncOpenAI(api_key=settings.openai_api_key)

    async def complete(
        self,
        system_prompt: str,
        user_message: str,
        *,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        model: str | None = None,
    ) -> str:
        resolved = model or self._settings.openai_parse_model
        try:
            resp = await self._client.chat.completions.create(
                model=resolved,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return resp.choices[0].message.content or ""
        except openai.APITimeoutError as e:
            raise LLMTimeoutError("OpenAI timed out") from e
        except openai.AuthenticationError as e:
            raise LLMError("OpenAI auth failed — check OPENAI_API_KEY") from e
        except openai.RateLimitError as e:
            raise LLMError("OpenAI rate limit exceeded") from e
        except openai.APIError as e:
            raise LLMError(f"OpenAI error: {e}") from e

    async def stream_completion(
        self,
        system_prompt: str,
        history: list[ConversationMessage],
        user_message: str,
    ) -> AsyncIterator[str]:
        messages = [{"role": "system", "content": system_prompt}]
        messages += [{"role": m.role, "content": m.content} for m in history]
        messages.append({"role": "user", "content": user_message})
        try:
            async with await self._client.chat.completions.create(
                model=self._settings.openai_parse_model,
                messages=messages,
                stream=True,
            ) as stream:
                async for chunk in stream:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        yield delta
        except openai.APIError as e:
            raise LLMError(f"OpenAI error: {e}") from e

    @property
    def model_name(self) -> str:
        return self._settings.openai_parse_model
