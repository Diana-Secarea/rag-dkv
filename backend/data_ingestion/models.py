"""Internal pipeline data types used across data_ingestion stages."""
from dataclasses import dataclass, field


@dataclass
class CrawledPage:
    url: str
    raw_html: str
    title: str
    status_code: int


@dataclass
class TokenChunk:
    chunk_index: int
    total_chunks: int
    html_content: str
    plain_text: str
    token_count: int
