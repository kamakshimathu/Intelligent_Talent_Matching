"""Explicit technology aliases and source spans for requirements extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass

SKILL_ALIASES = {
    "Python": ["Python"],
    "Java": ["Java"],
    "Spring Boot": ["Spring Boot"],
    "JavaScript": ["JavaScript", "JS"],
    "TypeScript": ["TypeScript", "TS"],
    "React": ["React", "React.js", "ReactJS"],
    "React Native": ["React Native", "React-Native"],
    "Angular": ["Angular"],
    "Node.js": ["Node.js", "NodeJS", "Node JS", "Node-JS", "Node"],
    "C": ["C"],
    "C++": ["C++"],
    "C#": ["C#", "C Sharp"],
    ".NET": [".NET", "dotnet", "dot net"],
    "ASP.NET": ["ASP.NET"],
    "FastAPI": ["FastAPI"],
    "Django": ["Django"],
    "Flask": ["Flask"],
    "Go": ["Go", "Golang"],
    "SQL": ["SQL"],
    "PostgreSQL": ["PostgreSQL", "Postgres"],
    "MySQL": ["MySQL"],
    "Redis": ["Redis"],
    "MongoDB": ["MongoDB"],
    "AWS": ["AWS", "Amazon Web Services"],
    "Azure": ["Azure"],
    "GCP": ["GCP", "Google Cloud"],
    "Docker": ["Docker"],
    "Kubernetes": ["Kubernetes", "K8s"],
    "Terraform": ["Terraform"],
    "Ansible": ["Ansible"],
    "Kafka": ["Kafka", "Apache Kafka"],
    "Spark": ["Spark", "Apache Spark"],
    "Airflow": ["Airflow"],
    "Machine Learning": ["Machine Learning", "ML"],
    "PyTorch": ["PyTorch"],
    "TensorFlow": ["TensorFlow"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "Pandas": ["Pandas"],
    "NumPy": ["NumPy"],
    "CI/CD": ["CI/CD", "CI CD", "CI-CD"],
    "REST APIs": ["REST API", "REST APIs", "RESTful"],
    "Microservices": ["Microservices", "Microservice"],
}


def normalized_skill(value: str) -> str:
    return " ".join(value.casefold().split())


_CANONICAL = {
    normalized_skill(alias): skill for skill, aliases in SKILL_ALIASES.items() for alias in aliases
}


def canonical_skill(value: str) -> str:
    return _CANONICAL.get(normalized_skill(value), " ".join(value.split()))


def _mention_pattern(alias: str) -> re.Pattern:
    escaped = re.escape(alias).replace(r"\ ", r"\s+")
    left = r"(?<![\w.])"
    right = r"(?!\w)"
    if alias in {"C", "C++", "C#"}:
        right = r"(?![\w+#]|:[\\/])"
    return re.compile(f"{left}{escaped}{right}", re.I)


_PATTERNS = tuple(
    (skill, _mention_pattern(alias))
    for skill, aliases in SKILL_ALIASES.items() for alias in aliases
)


@dataclass(frozen=True)
class SkillMention:
    skill: str
    start: int
    end: int


def skill_mentions(text: str) -> list[SkillMention]:
    """Return nonoverlapping aliases in source order, with longer spans winning."""
    matches = [
        SkillMention(skill, match.start(), match.end())
        for skill, pattern in _PATTERNS for match in pattern.finditer(text)
    ]
    matches.sort(key=lambda item: (item.start - item.end, item.start, item.skill))
    occupied = bytearray(len(text))
    selected = []
    for item in matches:
        if not any(occupied[item.start:item.end]):
            occupied[item.start:item.end] = b"\x01" * (item.end - item.start)
            selected.append(item)
    return sorted(selected, key=lambda item: item.start)
