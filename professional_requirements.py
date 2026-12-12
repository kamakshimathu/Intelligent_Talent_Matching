"""Small vocabulary for attributable professional evidence."""

import re

ACTIVITIES = {
    "building java services": re.compile(
        r"\b(?:built|build(?:ing)?|develop(?:ed|ing)?|implement(?:ed|ing)?|creat(?:ed|ing)?)\s+"
        r"(?:(?:new|a|several|multiple|scalable|backend|production|distributed)\s+){0,4}"
        r"(?:Java\s+(?:(?:backend|web|REST)\s+)?(?:microservices?|services?|APIs?)"
        r"|(?:microservices?|services?|APIs?)\s+(?:in|using|with)\s+Java)\b", re.I),
    "taking machine learning models to production": re.compile(
        r"\b(?:(?:took|tak(?:e|ing)|deploy(?:ed|ing)?|launch(?:ed|ing)?|shipp(?:ed|ing)|ship)\b"
        r"\s+(?:(?:a|the|trained|predictive|machine learning|ML|PyTorch|TensorFlow)\s+){0,4}models?\b"
        r"\s+(?:(?:successfully|directly)\s+)?(?:to|into|in)\s+production"
        r"|productioniz(?:ed|e|ing)\s+(?:(?:machine learning|ML|PyTorch)\s+)?models?)\b", re.I),
}

CAPABILITIES = {
    "reliable api design": re.compile(
        r"\b(?:idempoten\w*|retries|retry|timeouts?|circuit breakers?|contract validation|"
        r"fault.toleran\w*|failure handling|handled failures)\b", re.I),
}
API_CONTEXT = re.compile(r"\b(?:API contracts?|APIs?|(?:HTTP )?endpoints?|HTTP requests?)\b", re.I)


def assessment_limitation(kind: str, subject: str | None) -> str | None:
    if kind == "capability" and subject not in CAPABILITIES:
        return "No evidence rule is implemented for this capability."
    if kind in ("activity", "activity_experience") and subject not in ACTIVITIES:
        return "No evidence rule is implemented for this professional activity."
    return None
