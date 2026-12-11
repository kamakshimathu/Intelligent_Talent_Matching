"""Best-effort minimization for synthetic data crossing display or provider boundaries."""

import os
import re
from pathlib import PureWindowsPath

_REDACTED = "[redacted]"
_PRIVATE_ENV = (
    "OPENAI_API_KEY", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_BASE_URL",
    "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "LANGSMITH_API_KEY",
)
_PATTERNS = (
    re.compile(r"(?i)\b(?:authorization[ \t]*:[ \t]*)?bearer[ \t]+[A-Za-z0-9._~+/=-]+"),
    re.compile(r"(?i)\b(?:api[_ -]?key|[A-Z0-9_]*(?:_KEY|_TOKEN|_SECRET|_PASSWORD)|password)"
               r"""[ \t]*[:=][ \t]*(?:"[^"\r\n]*"|'[^'\r\n]*'|[^\s,;]+)"""),
    re.compile(r"\b(?:sk-(?:proj-)?|gh[pousr]_|hf_)[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"(?im)^[ \t]*(?:e-?mail|phone|mobile|tel|address|location|linkedin|github|portfolio)"
               r"[ \t]*:[^\r\n]*"),
    re.compile(r"(?<![\w.+%-])[\w.+%-]+@[\w.-]+\.[A-Za-z]{2,}"),
    re.compile(r"(?<!\w)(?:\+\d{1,3}[ .-]?)?(?:\(\d{2,4}\)|\d{2,4})[ .-]\d{3,4}[ .-]\d{4}\b"),
    re.compile(r"(?<![\w/])\+?\d{10,15}(?![\w/])"),
    re.compile(r"""(?i)(?<!\w)(?:[A-Z]:[\\/]|\\\\)(?:[^\\/\r\n"<>|:]+[\\/])*[^\s"<>|]+"""),
    re.compile(r"""(?i)(?<![\w:/])/(?:home|users|var|private|tmp|mnt|media|srv|etc|opt|root)(?:/[^\s"<>|]+)+"""),
)


def redact_text(text: str) -> str:
    """Remove common contact details, local paths, and configured provider secrets."""
    secrets = [value for name in _PRIVATE_ENV if (value := os.environ.get(name))]
    for secret in sorted(secrets, key=len, reverse=True):
        text = text.replace(secret, _REDACTED)
    for pattern in _PATTERNS:
        text = pattern.sub(_REDACTED, text)
    return text


def source_reference(path: str) -> str:
    """Return the document label for either Windows or POSIX index metadata."""
    return redact_text(PureWindowsPath(path).name) or "Resume source"


def bounded_excerpt(text: str, max_chars: int) -> str:
    """Redact before truncating so an excerpt does not retain a partial identifier."""
    cleaned = redact_text(text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."
