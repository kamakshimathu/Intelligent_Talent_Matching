"""Shared structured requirements and the milestone's deterministic text adapter."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, fields, replace
from itertools import pairwise
from typing import Literal

from privacy import bounded_excerpt, redact_text
from professional_requirements import assessment_limitation
from resource_limits import ResourceLimits
from skill_mentions import (
    SKILL_ALIASES,
    SkillMention,
    canonical_skill,
    normalized_skill,
    skill_mentions,
)

Kind = Literal["skill", "overall_experience", "skill_experience", "activity", "activity_experience", "capability"]
PROFESSIONAL_KINDS = frozenset({"activity", "activity_experience", "capability"})
Priority = Literal["mandatory", "optional", "not_required", "clarification"]
Source = Literal["job_description", "refinement", "structured"]
EvidenceScope = Literal["general", "professional", "commercial", "proficiency", "leadership", "technical_review", "collaboration"]
CAPABILITY_SCOPES = frozenset({"leadership", "technical_review", "collaboration"})
_SCHEMA_VERSION = 2


def evidence_scope(text: str, *, capabilities: bool = True) -> EvidenceScope:
    if capabilities:
        if re.search(r"\b(?:leadership|supervision|supervising|technical oversight|team management)\b", text, re.I):
            return "leadership"
        if re.search(r"\b(?:code|technical|architecture)\s+reviews?\b", text, re.I):
            return "technical_review"
        if re.search(r"\b(?:collaboration|collaborating|pair programming)\b", text, re.I):
            return "collaboration"
    if re.search(r"\b(?:proficien\w*|expert(?:ise)?|advanced|mastery|fluen\w*)\b", text, re.I):
        return "proficiency"
    if re.search(r"\bcommercial\b", text, re.I):
        return "commercial"
    if re.search(r"\b(?:professional|production|employment|work experience|industry experience)\b", text, re.I):
        return "professional"
    return "general"


def _text(value: object, *, allow_empty: bool = False) -> None:
    if not isinstance(value, str) or "\0" in value or (not allow_empty and not value.strip()):
        raise ValueError("Invalid requirements text.")


@dataclass(frozen=True)
class Requirement:
    kind: Kind
    priority: Priority
    original_text: str
    source: Source = "structured"
    skill: str | None = None
    minimum_years: int | None = None
    explicit_priority: bool = True
    span: tuple[int, int] | None = None
    minimum_months: int | None = None
    alternatives: tuple[str, ...] = ()
    alternative_priority: Literal["mandatory", "optional"] | None = None
    subject: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("skill", "overall_experience", "skill_experience", *PROFESSIONAL_KINDS):
            raise ValueError("Invalid requirement kind.")
        if self.priority not in ("mandatory", "optional", "not_required", "clarification"):
            raise ValueError("Invalid requirement priority.")
        if self.source not in ("job_description", "refinement", "structured") or type(self.explicit_priority) is not bool:
            raise ValueError("Invalid requirement provenance.")
        _text(self.original_text)
        if self.span is not None and (
            not isinstance(self.span, tuple) or len(self.span) != 2
            or any(type(offset) is not int for offset in self.span) or not 0 <= self.span[0] < self.span[1]
        ):
            raise ValueError("Invalid source span.")
        if self.kind in PROFESSIONAL_KINDS:
            _text(self.subject)
            if self.skill is not None:
                raise ValueError("Professional criteria cannot name a technology as their subject.")
            object.__setattr__(self, "subject", normalized_skill(self.subject))
        elif self.subject is not None:
            raise ValueError("Only professional criteria can specify a subject.")
        elif self.kind == "overall_experience":
            if self.skill is not None:
                raise ValueError("Overall experience cannot name a skill.")
        else:
            _text(self.skill)
            object.__setattr__(self, "skill", canonical_skill(self.skill))
        if not isinstance(self.alternatives, tuple):
            raise ValueError("Invalid alternative skills.")
        if self.alternatives:
            for skill in self.alternatives:
                _text(skill)
            alternatives = tuple(dict.fromkeys(normalized_skill(canonical_skill(skill)) for skill in self.alternatives))
            if (self.priority != "clarification" or not self.skill or len(alternatives) < 2
                    or normalized_skill(self.skill) not in alternatives):
                raise ValueError("Alternatives must include this unresolved skill.")
            object.__setattr__(self, "alternatives", alternatives)
        if self.alternative_priority is not None and (
            self.alternative_priority not in ("mandatory", "optional") or not self.alternatives
            or self.kind != "skill"
        ):
            raise ValueError("Invalid alternative group priority.")
        if self.kind in ("skill", "activity", "capability"):
            if self.minimum_years is not None or self.minimum_months is not None:
                raise ValueError("A skill requirement cannot set a duration.")
        else:
            years, months = self.minimum_years, self.minimum_months
            if years is not None and (type(years) is not int or years < 0):
                raise ValueError("Minimum experience years must be a non-negative integer.")
            if months is None and years is not None:
                months = years * 12
            if type(months) is not int or months < 0 or (years is not None and years * 12 != months):
                raise ValueError("Invalid normalized minimum experience.")
            object.__setattr__(self, "minimum_months", months)
            object.__setattr__(self, "minimum_years", months // 12 if months % 12 == 0 else None)

    @property
    def identifier(self) -> str:
        if self.subject:
            return f"{self.kind}:{self.subject}"
        return f"{self.kind}:{normalized_skill(self.skill)}" if self.skill else self.kind

    @property
    def assessment_limitation(self) -> str | None:
        return assessment_limitation(self.kind, self.subject)

    @property
    def duration_text(self) -> str:
        if self.minimum_years is not None:
            return f"{self.minimum_years}+ years"
        return f"{self.minimum_months}+ months" if self.minimum_months is not None else ""


@dataclass(frozen=True)
class Requirements:
    original_text: str = ""
    role: str = ""
    items: tuple[Requirement, ...] = ()

    def __post_init__(self) -> None:
        _text(self.original_text, allow_empty=True)
        _text(self.role, allow_empty=True)
        if not isinstance(self.items, tuple) or any(not isinstance(item, Requirement) for item in self.items):
            raise ValueError("Requirements must contain a tuple of requirement items.")
        object.__setattr__(self, "items", tuple(dict.fromkeys(self.items)))

    def _groups(self) -> dict[str, list[Requirement]]:
        groups: dict[str, list[Requirement]] = {}
        for item in self.items:
            groups.setdefault(item.identifier, []).append(item)
        return groups

    @staticmethod
    def _considered(items: list[Requirement]) -> list[Requirement]:
        if items[0].kind == "skill":
            return [item for item in items if item.explicit_priority] or items
        return items

    @classmethod
    def _conflict(cls, items: list[Requirement]) -> bool:
        return len({(item.priority, item.minimum_months) for item in cls._considered(items)}) > 1

    @property
    def conflicts(self) -> tuple[str, ...]:
        return tuple(key for key, items in self._groups().items() if self._conflict(items))

    @property
    def clarification_items(self) -> tuple[Requirement, ...]:
        return tuple(
            self._considered(items)[0] for items in self._groups().values()
            if self._considered(items)[0].priority == "clarification" or self._conflict(items)
        )

    def clarification_labels(self) -> list[str]:
        return [redact_text(item.subject or item.skill or "Overall experience") + (
            " experience" if item.kind in ("skill_experience", "activity_experience") else ""
        ) for item in self.clarification_items]

    @property
    def skill_experience(self) -> tuple[Requirement, ...]:
        return tuple(item for item in self._active() if item.kind == "skill_experience")

    @property
    def active_items(self) -> tuple[Requirement, ...]:
        return self._active()

    def _active(self) -> tuple[Requirement, ...]:
        return tuple(
            self._considered(items)[0] for items in self._groups().values()
            if self._considered(items)[0].priority in ("mandatory", "optional") and not self._conflict(items)
        )

    @property
    def skills(self) -> list[str]:
        return [item.skill for item in self._active() if item.kind == "skill"]

    @property
    def mandatory_skills(self) -> list[str]:
        return [item.skill for item in self._active() if item.kind == "skill" and item.priority == "mandatory"]

    @property
    def optional_skills(self) -> list[str]:
        return [item.skill for item in self._active() if item.kind == "skill" and item.priority == "optional"]

    @property
    def not_required_skills(self) -> list[str]:
        return [
            self._considered(items)[0].skill for items in self._groups().values()
            if items[0].kind == "skill" and self._considered(items)[0].priority == "not_required"
            and not self._conflict(items)
        ]

    @property
    def overall_minimum(self) -> Requirement | None:
        return next((item for item in self._active()
                     if item.kind == "overall_experience" and item.priority == "mandatory"), None)

    @property
    def minimum_overall_years(self) -> int | float | None:
        item = self.overall_minimum
        if item is None:
            return None
        return item.minimum_years if item.minimum_years is not None else item.minimum_months / 12

    def fits(self, limits: ResourceLimits) -> bool:
        texts = (self.original_text, self.role, *(text for item in self.items for text in (item.original_text, item.skill or "", item.subject or "")))
        return all(len(text) <= limits.max_interactive_query_chars for text in texts)

    def to_payload(self) -> dict:
        return {
            "schema_version": 3 if any(item.subject for item in self.items) else _SCHEMA_VERSION,
            "original_text": self.original_text,
            "role": self.role,
            "items": [{key: value for key, value in asdict(item).items()
                       if key not in {"alternative_priority", "subject"} or value is not None} for item in self.items],
        }

    @classmethod
    def from_payload(cls, payload: object) -> Requirements:
        if (not isinstance(payload, dict) or set(payload) != {"schema_version", "original_text", "role", "items"}
                or type(payload["schema_version"]) is not int or payload["schema_version"] not in (1, 2, 3)
                or not isinstance(payload["items"], list)):
            raise ValueError("Invalid requirements schema.")
        expected = {field.name for field in fields(Requirement)}
        optional = {"alternative_priority"} if payload["schema_version"] >= 2 else set()
        if payload["schema_version"] == 3:
            optional.add("subject")
        else:
            expected.remove("subject")
        if payload["schema_version"] == 1:
            expected -= {"span", "minimum_months", "alternatives", "alternative_priority"}
        if any(not isinstance(item, dict) or not expected - optional <= set(item) <= expected for item in payload["items"]):
            raise ValueError("Invalid requirement item fields.")
        items = tuple(Requirement(**{
            key: tuple(value) if key in {"span", "alternatives"} and isinstance(value, list) else value
            for key, value in item.items()
        }) for item in payload["items"])
        return cls(payload["original_text"], payload["role"], items)

    def redacted(self) -> Requirements:
        return replace(self, original_text=redact_text(self.original_text), role=redact_text(self.role), items=tuple(
            replace(item, original_text=redact_text(item.original_text),
                    subject=redact_text(item.subject) if item.subject else None) for item in self.items
        ))


_CLAUSE = re.compile(r"[;\n!?]+|\.(?=\s|$)|\b(?:but|whereas)\b", re.I)
_JOIN = re.compile(r"\band\s*/\s*or\b|[,/]|(?:\band\b|\bor\b|\bincluding\b)", re.I)
_ALTERNATIVE = {"or", "and/or", "/"}
_QUALIFIER = re.compile(
    r"(?P<exclusion>\b(?:exclude[ds]?|reject|avoid|without|must\s+not\s+have)\b)"
    r"|(?P<not_required>\b(?:not\s+(?:a\s+)?(?:required|mandatory|necessary|needed|must[- ]have)"
    r"|no\s+need\s+for|no\s+[^,;\n]{1,65}\b(?:necessary|required|needed|mandatory))\b)"
    r"|(?P<optional>\b(?:nice[- ]to[- ]have|prefer(?:red|ably|ence)?|desirable|beneficial|optional|bonus|a plus)\b)"
    r"|(?P<mandatory>\b(?:require[ds]?|necessary|mandatory|must[- ]have|needs?)\b)"
    r"|(?P<clarification>\b(?:maybe|possibly|not|no)\b)",
    re.I,
)
_DURATION = re.compile(r"(?<![\w.+\-–—−])(\d{1,4})\+?\s*-?\s*(years?|yrs?|months?|mos?)\b", re.I)
_RANGE_PREFIX = re.compile(r"\b\d+(?:\s*[-–—]\s*|\s+(?:to|through)\s+)\s*$", re.I)
_EXPLICIT_OVERALL = re.compile(r"^\s*(?:of\s+)?(?:overall|total|professional|work|industry)\b", re.I)
_OVERALL_PREFIX = re.compile(r"\b(?:overall|total)(?:\s+experience)?\s*:?\s*$", re.I)
_OVERALL_SUFFIX = re.compile(r"\s*(?:of\s+)?(?:overall|total)\b", re.I)
_GENERAL_EXPERIENCE = re.compile(r"^['’]?\s*(?:of\s+)?experience\b", re.I)
_MINIMUM = re.compile(r"\b(?:minimum(?:\s+of)?|at\s+least)\s*$", re.I)
_BEFORE_DURATION = re.compile(r"\s*:?\s*(?:(?:requires?|minimum|at least)\s+)?", re.I)
_AFTER_DURATION = re.compile(r"['’]?\s*(?:of\s+)?(?:(?:commercial|professional|production|hands-on)\s+)?(?:experience\s+)?(?:(?:with|in|using)\s+)?", re.I)
_COORDINATION = re.compile(r"[\s,]*(?:(?:and(?:\s*/\s*or)?|or|/)[\s,]*)?", re.I)
_LIST_INTRO = re.compile(r"(?:experience|proficiency|familiarity|skills?)\s+(?:in|with|using|of)", re.I)
_NON_EXPERIENCE = re.compile(r"^\s*(?:contract|project|program|degree|course)s?\b", re.I)
_ROLE = re.compile(r"\b([A-Z][A-Za-z /+-]+?(?:Engineer|Developer|Scientist|Analyst|Architect|Manager))\b")
_ROLE_PREFIX = re.compile(r"\b(?:for|as|role[:\s]+)\s+(?:a|an)?\s*(?=[A-Z])")


@dataclass
class _Part:
    start: int
    end: int
    connector: str
    mentions: list[SkillMention]
    cues: list[re.Match]
    durations: list[re.Match]


def _parts(text: str, start: int, end: int, mentions: list[SkillMention]) -> list[_Part]:
    parts = []
    connector = ""
    left = start
    joins = [match for match in _JOIN.finditer(text, start, end)
             if not any(item.start < match.end() and match.start() < item.end for item in mentions)]
    for right, next_left, next_connector in [
        *((match.start(), match.end(), re.sub(r"\s+", "", match.group().lower())) for match in joins),
        (end, end, ""),
    ]:
        found = [item for item in mentions if left <= item.start < right]
        cues = list(_QUALIFIER.finditer(text, left, right))
        durations = list(_DURATION.finditer(text, left, right))
        if cues and not found and not durations and parts and parts[-1].mentions:
            # A qualifier-only segment such as ", not mandatory" qualifies the preceding list.
            parts[-1].cues.extend(cues)
            parts[-1].end = right
        elif text[left:right].strip():
            parts.append(_Part(left, right, connector, found, cues, durations))
        left, connector = next_left, next_connector
    return parts


def _cue_priority(cues: list[re.Match]) -> Priority | None:
    priorities = {cue.lastgroup for cue in cues}
    if "exclusion" in priorities or "clarification" in priorities:
        return "clarification"
    if "optional" in priorities:
        priorities.discard("not_required")  # "optional, not mandatory"
    if len(priorities) > 1:
        return "clarification"
    return next(iter(priorities), None)


def _bare_part(text: str, part: _Part) -> bool:
    if not part.mentions or part.cues or part.durations:
        return False
    surrounding = []
    cursor = part.start
    for mention in part.mentions:
        surrounding.append(text[cursor:mention.start])
        cursor = mention.end
    surrounding.append(text[cursor:part.end])
    remainder = "".join(surrounding).strip(" \t\n-*•()")
    return not remainder or bool(_LIST_INTRO.fullmatch(remainder))


def _scope_priorities(text: str, parts: list[_Part], heading: Priority | None) -> list[Priority | None]:
    local = [_cue_priority(part.cues) if part.mentions else None for part in parts]
    for index, part in enumerate(parts):
        if local[index] and any(
            first.skill != second.skill and not _COORDINATION.fullmatch(text[first.end:second.start])
            for first, second in pairwise(part.mentions)
        ):
            local[index] = "clarification"
    bare = [_bare_part(text, part) for part in parts]
    incoming: list[set[Priority]] = [set() for _ in parts]
    uncertain = set()
    for forward in (True, False):
        carry = None
        uncertain_carry = False
        indices = range(len(parts)) if forward else range(len(parts) - 1, -1, -1)
        for index in indices:
            part = parts[index]
            if not part.mentions or ((part.connector == "including") if forward
                                     else (index + 1 < len(parts) and parts[index + 1].connector == "including")):
                carry, uncertain_carry = None, False
            if local[index]:
                if forward:
                    points_to_list = any(cue.end() <= part.mentions[0].start for cue in part.cues)
                else:
                    points_to_list = any(cue.start() >= part.mentions[-1].end for cue in part.cues)
                carry = local[index] if points_to_list else None
                uncertain_carry = not points_to_list and local[index] != "mandatory"
            elif bare[index]:
                if carry:
                    incoming[index].add(carry)
                elif uncertain_carry:
                    uncertain.add(index)
            else:
                carry, uncertain_carry = None, False
    return [
        signal or ("clarification" if len(cues) > 1 else next(iter(cues), None))
        or ("clarification" if index in uncertain else heading)
        for index, (signal, cues) in enumerate(zip(local, incoming, strict=True))
    ]


@dataclass(frozen=True)
class _Alternatives:
    skills: tuple[str, ...]
    wording: str
    priority: Literal["mandatory", "optional"] | None = None


def _flat_alternative_priority(
    text: str, parts: list[_Part], signals: list[Priority | None],
) -> Literal["mandatory", "optional"] | None:
    declared = {signal for signal in signals if signal}
    if len(declared) > 1 or declared.intersection({"clarification", "not_required"}):
        return None
    for index, part in enumerate(parts):
        if len(part.mentions) != 1 or part.durations or (index and part.connector != "or"):
            return None
        mention, = part.mentions
        remainder = text[part.start:mention.start] + " " + text[mention.end:part.end]
        remainder = _QUALIFIER.sub("", remainder)
        remainder = re.sub(r"\b(?:either|is|are)\b|[()]", "", remainder, flags=re.I).strip()
        if index == 0:
            remainder = re.sub(r"^(?:find|show|list)\s+(?:me\s+)?(?:the\s+)?candidates?\s+with\b", "", remainder, flags=re.I).strip()
        if remainder and not _LIST_INTRO.fullmatch(remainder):
            return None
    return "optional" if "optional" in declared else "mandatory"


def _parentheses(text: str, start: int, stop: int) -> list[tuple[int, int]] | None:
    pending, spans = [], []
    for position in range(start, stop):
        if text[position] == "(":
            pending.append(position)
        elif text[position] == ")":
            if not pending:
                return None
            spans.append((pending.pop(), position))
    return None if pending else spans


def _alternative_skills(text: str, parts: list[_Part], signals: list[Priority | None]) -> dict[int, _Alternatives]:
    """Respect explicit boundaries without assigning precedence to mixed operators."""
    if not parts:
        return {}
    spans = _parentheses(text, parts[0].start, parts[-1].end)
    enclosing = []
    for part in parts:
        anchor = part.mentions[0].start if part.mentions else part.start
        enclosing.append(next((span for span in spans or () if span[0] < anchor < span[1]), None))
    groups = {}
    index = 1
    while index < len(parts):
        if parts[index].connector not in _ALTERNATIVE:
            index += 1
            continue
        first, last = index - 1, index
        group_span = enclosing[first] if enclosing[first] == enclosing[last] else None

        def within(part_index: int, boundary=group_span) -> bool:
            return boundary is None or enclosing[part_index] == boundary

        while last + 1 < len(parts) and within(last + 1) and parts[last + 1].connector in _ALTERNATIVE:
            last += 1
        if group_span is None:
            left_operand, right_operand = enclosing[first], enclosing[last]
            if left_operand:
                while first > 0 and enclosing[first - 1] == left_operand:
                    first -= 1
            if right_operand:
                while last + 1 < len(parts) and enclosing[last + 1] == right_operand:
                    last += 1
        unidentified = any(not part.mentions for part in parts[first:last + 1])
        while first > 0 and within(first - 1) and parts[first].connector != "including":
            current = text[parts[first].start:parts[first].end]
            preceding = text[parts[first - 1].start:parts[first - 1].end]
            either_starts_left = parts[first].connector == "and" and re.search(r"\beither\b", preceding, re.I)
            if re.search(r"\beither\b", current, re.I) or not (_bare_part(text, parts[first - 1]) or either_starts_left):
                break
            first -= 1
        while (last + 1 < len(parts) and within(last + 1) and parts[last + 1].connector != "including"
               and _bare_part(text, parts[last + 1])):
            last += 1
        alternatives = tuple(dict.fromkeys(
            normalized_skill(mention.skill) for item in parts[first:last + 1] for mention in item.mentions
        ))
        if len(alternatives) >= 2 or (unidentified and alternatives):
            # A missing recognized side keeps the original language without inventing a member.
            group = _Alternatives(
                alternatives if not unidentified else (),
                text[parts[first].start:parts[last].end].strip(),
                _flat_alternative_priority(text, parts[first:last + 1], signals[first:last + 1])
                if not unidentified and spans is not None else None,
            )
            groups.update(dict.fromkeys(range(first, last + 1), group))
        index = last + 1
    return groups


def clarification_details(item: Requirement) -> dict:
    """Explain a withheld requirement without choosing an interpretation."""
    wording = bounded_excerpt(item.original_text, 400)
    if item.kind in ("activity", "capability"):
        return {"wording": wording, "explanation": "Confirm the requested activity or capability and its priority."}
    if item.kind != "skill":
        if item.kind == "overall_experience" and _has_explicit_overall_scope(item.original_text):
            return {"wording": wording, "explanation": "Confirm the overall duration threshold and whether it is mandatory or optional."}
        return {"wording": wording, "explanation": "Specify whether the duration applies overall, to a named activity, or to each alternative."}
    mentions = skill_mentions(item.original_text)
    connectors = [item.original_text[a.end:b.start].strip().lower() for a, b in pairwise(mentions)]
    if len(mentions) == 3 and set(connectors) == {"and", "or"}:
        a, b, c = (mention.skill for mention in mentions)
        left, right = connectors
        return {"wording": wording, "explanation": "Confirm how these requirements are grouped.",
                "interpretations": [f"({a} {left} {b}) {right} {c}", f"{a} {left} ({b} {right} {c})"]}
    if item.alternatives or any(connector in _ALTERNATIVE for connector in connectors):
        return {"wording": wording, "explanation": "Specify the acceptable branches. Flat alternatives can be assessed separately from other mandatory requirements."}
    return {"wording": wording, "explanation": "Confirm the criterion, its priority, or the intended alternative."}


def _duration_targets(text: str, match: re.Match, mentions: list[SkillMention]) -> list[SkillMention]:
    following = [item for item in mentions if item.start >= match.end()]
    preceding = [item for item in reversed(mentions) if item.end <= match.start()]
    candidates = []
    for initial, bridge, forward in (
        (following, _AFTER_DURATION, True), (preceding, _BEFORE_DURATION, False),
    ):
        if not initial:
            continue
        first = initial[0]
        gap = text[match.end():first.start] if forward else text[first.end:match.start()]
        if not bridge.fullmatch(gap):
            continue
        group = [first]
        for item in initial[1:]:
            link = text[group[-1].end:item.start] if forward else text[item.end:group[-1].start]
            if not _COORDINATION.fullmatch(link):
                break
            group.append(item)
        candidates.append(group)
    return candidates[0] if len(candidates) == 1 else []


def _has_explicit_overall_scope(text: str) -> bool:
    return any(_OVERALL_PREFIX.search(text[:match.start()]) or _OVERALL_SUFFIX.match(text[match.end():])
               for match in _DURATION.finditer(text))


def _duration_items(
    text: str, part: _Part, match: re.Match, mentions: list[SkillMention],
    priorities: dict[SkillMention, Priority], relationships: dict[SkillMention, tuple[str, ...]],
    priority: Priority | None, source: Source, clause_end: int,
) -> list[Requirement]:
    suffix = text[match.end():clause_end]
    if _NON_EXPERIENCE.match(suffix):
        return []
    months = int(match[1]) * (1 if match[2].lower().startswith("mo") else 12)
    prefix = text[part.start:match.start()]
    if _RANGE_PREFIX.search(prefix):
        priority = "clarification"
    span = match.span()
    phrase = text[part.start:part.end].strip()
    explicitly_total = bool(_OVERALL_PREFIX.search(prefix) or _OVERALL_SUFFIX.match(suffix))
    targets = [] if explicitly_total else _duration_targets(text, match, mentions)
    overall = explicitly_total or bool(_EXPLICIT_OVERALL.match(suffix) and not targets)
    if targets:
        items = []
        for target in targets:
            alternatives = relationships.get(target, ())
            chosen = "clarification" if alternatives or priorities[target] == "clarification" else priority or priorities[target]
            start, end = min(part.start, target.start), max(part.end, target.end)
            items.append(Requirement(
                "skill_experience", chosen, text[start:end].strip(), source, skill=target.skill,
                explicit_priority=priority is not None or chosen == "clarification",
                span=span, minimum_months=months, alternatives=alternatives,
            ))
        return items
    if not overall:
        general = _GENERAL_EXPERIENCE.match(suffix)
        ambiguous_with_skill = re.search(r"\b(?:with|for|in)\s*$", prefix, re.I) and part.mentions
        overall = (bool(general) and not ambiguous_with_skill) or (not mentions and bool(_MINIMUM.search(prefix)))
    return [Requirement(
        "overall_experience", (priority or "mandatory") if overall else "clarification",
        phrase, source, explicit_priority=priority is not None or not overall, span=span, minimum_months=months,
    )]


def parse_requirements(text: str, *, source: Source = "job_description") -> Requirements:
    """Resolve recognized skill spans, phrase priorities, and explicitly scoped durations."""
    _text(text, allow_empty=True)
    items = []
    heading: Priority | None = None
    mentions = skill_mentions(text)
    start = 0
    for end, next_start in [(match.start(), match.end()) for match in _CLAUSE.finditer(text)] + [(len(text), len(text))]:
        clause = text[start:end].strip()
        if clause.endswith(":") and not any(start <= item.start < end for item in mentions):
            heading = _cue_priority(list(_QUALIFIER.finditer(clause)))
        else:
            scoped = [item for item in mentions if start <= item.start < end]
            parts = _parts(text, start, end, scoped)
            signals = _scope_priorities(text, parts, heading)
            groups = _alternative_skills(text, parts, signals)
            priorities = {}
            relationships = {}
            for index, (part, signal) in enumerate(zip(parts, signals, strict=True)):
                group = groups.get(index)
                alternatives = group.skills if group else ()
                if group:
                    signal = "clarification"
                for mention in part.mentions:
                    selected = signal or "mandatory"
                    priorities[mention] = selected
                    relationships[mention] = alternatives
                    items.append(Requirement(
                        "skill", selected, group.wording if group else text[part.start:part.end].strip(),
                        source, skill=mention.skill,
                        explicit_priority=signal is not None, span=(mention.start, mention.end),
                        alternatives=alternatives,
                        alternative_priority=group.priority if group else None,
                    ))
            for index, (part, signal) in enumerate(zip(parts, signals, strict=True)):
                duration_priority = _cue_priority(part.cues) or signal
                previous_alternative = index > 0 and part.connector in _ALTERNATIVE
                next_alternative = index + 1 < len(parts) and parts[index + 1].connector in _ALTERNATIVE
                duration_part = part
                if previous_alternative or next_alternative:
                    duration_priority = "clarification"
                    duration_part = replace(
                        part,
                        start=parts[index - 1].start if previous_alternative else part.start,
                        end=parts[index + 1].end if next_alternative else part.end,
                    )
                for match in part.durations:
                    items.extend(_duration_items(
                        text, duration_part, match, scoped, priorities, relationships,
                        duration_priority, source, end,
                    ))
        start = next_start
    # Keep the catalog order used by the deterministic matcher.
    order = {skill: index for index, skill in enumerate(SKILL_ALIASES)}
    items.sort(key=lambda item: order.get(item.skill, len(order)))
    role_text = " ".join(text.split())
    prefix = _ROLE_PREFIX.search(role_text)
    role = (_ROLE.match(role_text, prefix.end()) if prefix else None) or _ROLE.search(role_text)
    return Requirements(text, role.group(1).strip() if role else "", tuple(items))


def _scope_clarification_priority(item: Requirement) -> Priority | None:
    """Recover a single stated priority from the original ambiguous duration phrase."""
    if item.kind != "overall_experience" or item.priority != "clarification" or item.source == "structured":
        return None
    text = item.original_text
    durations = list(_DURATION.finditer(text))
    if (len(durations) != 1 or _has_explicit_overall_scope(text)
            or _RANGE_PREFIX.search(text[:durations[0].start()])
            or any(match.group().casefold() in _ALTERNATIVE for match in _JOIN.finditer(text))):
        return None
    priority = _cue_priority(list(_QUALIFIER.finditer(text)))
    return priority if priority in ("mandatory", "optional") else None


def refine_requirements(current: Requirements, feedback: str) -> Requirements:
    """Replace addressed criteria while retaining unresolved or optional priorities on a bare mention."""
    parsed = parse_requirements(feedback, source="refinement")
    groups = current._groups()
    for key, items in parsed._groups().items():
        if key in groups and items[0].kind == "skill" and all(not item.explicit_priority for item in items):
            continue
        if key in groups and all(not item.explicit_priority for item in items):
            # A new duration without a priority cue inherits the existing priority or conflict.
            old = groups[key]
            priority = "clarification" if current._conflict(old) else old[0].priority
            recovered = None
            if len(old) == len(items) == 1 and _has_explicit_overall_scope(items[0].original_text):
                recovered = _scope_clarification_priority(old[0])
            items = [replace(item, priority=recovered or priority, explicit_priority=recovered is not None) for item in items]
        groups[key] = items
    return Requirements(current.original_text, current.role or parsed.role,
                        tuple(item for group in groups.values() for item in group))
