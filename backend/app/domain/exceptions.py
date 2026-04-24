"""
Domain exception hierarchy.

Raising domain-specific exceptions — rather than bare ValueError / RuntimeError
— lets the API layer map errors to HTTP codes without knowing internals.
Each exception carries a human-readable `detail` that is safe to surface.
"""


class AppError(Exception):
    """Base for all application errors."""
    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


# ── Guardrails ────────────────────────────────────────────────────────────────

class PromptInjectionError(AppError):
    """Input contains patterns that indicate a prompt-injection attempt."""


class InputTooLongError(AppError):
    """User input exceeds the configured maximum length."""


class UnsafeInputError(AppError):
    """Input failed safety checks for reasons other than injection."""


# ── Retrieval ─────────────────────────────────────────────────────────────────

class EmptyKnowledgeBaseError(AppError):
    """The vector store has no documents; ingestion has not been run."""


class RetrievalError(AppError):
    """Unexpected failure during vector store query."""


# ── Document processing ───────────────────────────────────────────────────────

class UnsupportedDocumentTypeError(AppError):
    """File extension is not in the supported set."""


class DocumentProcessingError(AppError):
    """Failure while parsing or chunking a document."""


# ── LLM ───────────────────────────────────────────────────────────────────────

class LLMError(AppError):
    """Error returned by the LLM API."""


class LLMTimeoutError(LLMError):
    """LLM API did not respond within the configured timeout."""


class CrawlError(AppError):
    """HTTP fetch failed after all retries."""


class LLMParseError(AppError):
    """LLM returned output that could not be parsed as valid HTML/JSON."""
