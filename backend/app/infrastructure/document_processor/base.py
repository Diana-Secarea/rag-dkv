"""
Base classes for the document processing pipeline.

Design
──────
Each processor converts a source file into a flat list of `ParsedSection`
objects — semantically coherent blocks of text with provenance metadata.
The downstream chunker then applies a size-aware splitting strategy.

This separation of concerns means:
  • Processors focus on extraction fidelity
  • The chunker focuses on optimal token boundaries
  • Both are independently testable
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from app.domain.models import DocType


@dataclass
class ParsedSection:
    """A semantically coherent block of extracted text."""
    text: str
    section_heading: str | None = None   # nearest ancestor heading
    page: int | None = None              # only meaningful for PDFs
    is_table: bool = False               # tables get special chunking treatment
    metadata: dict = field(default_factory=dict)


class DocumentProcessor(ABC):
    """Base class for all format-specific document processors."""

    @property
    @abstractmethod
    def supported_type(self) -> DocType:
        """The DocType this processor handles."""

    @abstractmethod
    def process(self, path: Path) -> list[ParsedSection]:
        """
        Parse a file and return ordered sections.

        Raises DocumentProcessingError on unrecoverable failures.
        Processors should be robust to partial failures (skip corrupt pages,
        log warnings) rather than crashing on the first bad element.
        """
