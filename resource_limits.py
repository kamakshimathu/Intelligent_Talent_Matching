"""Trusted resource budgets for local document and interactive operations."""

from argparse import ArgumentParser
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class ResourceLimits:
    max_document_bytes: int = 10 * 1024 * 1024
    max_pdf_pages: int = 100
    max_docx_expanded_bytes: int = 25 * 1024 * 1024
    max_docx_entries: int = 1000
    max_extracted_text_chars: int = 200_000
    max_search_query_chars: int = 500
    max_search_results: int = 50
    max_search_context_chars: int = 240
    max_directory_entries: int = 500
    max_path_chars: int = 4096
    max_interactive_query_chars: int = 10_000
    max_retrieval_chunks: int = 1000

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{field.name} must be a positive integer.")


DEFAULT_LIMITS = ResourceLimits()

QUERY_ERRORS = {
    "invalid_input": "Enter a valid text query.",
    "empty_input": "Enter a non-empty query.",
    "resource_limit_exceeded": "The query exceeds the configured length limit.",
}


def query_error(value: object, limits: ResourceLimits = DEFAULT_LIMITS) -> str | None:
    """Validate raw input before trimming, routing, or transmitting it."""
    if not isinstance(value, str):
        return "invalid_input"
    if len(value) > limits.max_interactive_query_chars:
        return "resource_limit_exceeded"
    if "\0" in value:
        return "invalid_input"
    if not value.strip():
        return "empty_input"
    return None


def search_error(keyword: object, limits: ResourceLimits = DEFAULT_LIMITS) -> str | None:
    if not isinstance(keyword, str):
        return "invalid_argument"
    if len(keyword) > limits.max_search_query_chars:
        return "resource_limit_exceeded"
    if not keyword.strip() or "\0" in keyword:
        return "invalid_argument"
    return None


class SafeArgumentParser(ArgumentParser):
    """Keep rejected argument values out of terminal diagnostics."""

    def error(self, message: str) -> None:
        self.exit(2, "Invalid command-line arguments. Use --help.\n")
