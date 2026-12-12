"""Assess source-linked evidence from retrieved resume chunks, independently of ranking."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date
from typing import Literal

from privacy import redact_text
from professional_requirements import ACTIVITIES, API_CONTEXT, CAPABILITIES
from requirements_model import (
    PROFESSIONAL_KINDS,
    EvidenceScope,
    Requirements,
    evidence_scope,
)
from resume_parser import SECTION_ALIASES
from skill_mentions import SkillMention, normalized_skill, skill_mentions

Status = Literal["supported", "contradicted", "uncertain", "not_found", "unassessable"]
Category = Literal[
    "professional", "practical", "self_reported_skill", "education_or_training",
    "learning", "indirect", "negated", "ambiguous", "team", "third_party", "organization",
    "leadership", "technical_review", "collaboration",
]
Strength = Literal["direct", "limited", "uncertain"]
Activity = Literal["implementation", "maintenance", "operations"]
CAPABILITY_CATEGORIES = frozenset({"leadership", "technical_review", "collaboration"})

MAX_EXCERPT = 300
MAX_OBSERVATIONS = 6
MAX_REQUIREMENTS = 64


@dataclass(frozen=True)
class SourceReference:
    document_id: str | None
    chunk_id: str | None
    section: str
    span: tuple[int, int]
    excerpt: str


@dataclass(frozen=True)
class SkillEvidence:
    category: Category
    status: Status
    strength: Strength
    source: SourceReference
    scope: EvidenceScope = "general"
    activity: Activity | None = None


@dataclass(frozen=True)
class DurationEvidence:
    category: Literal["self_reported", "employment_interval", "role_associated", "unresolved_dates"]
    precision: Literal["reported", "approximate", "minimum", "maximum", "month", "year", "unknown"]
    source: SourceReference
    months: int | None = None
    start_month: str | None = None
    end_month_exclusive: str | None = None
    skill_source: SourceReference | None = None
    scope: EvidenceScope = "general"


@dataclass(frozen=True)
class DurationAssessment:
    status: Status
    reported_months: int | None
    dated_months: int | None
    possible_upper_bound_months: int | None
    observations: tuple[DurationEvidence, ...]
    limitations: tuple[str, ...]
    conflicting_claims: bool = False


@dataclass(frozen=True)
class RequirementEvidence:
    requirement_id: str
    status: Status
    skill_status: Status | None
    observations: tuple[SkillEvidence, ...]
    duration: DurationAssessment
    limitations: tuple[str, ...]


@dataclass(frozen=True)
class CandidateEvidence:
    reference_date: str
    overall_experience: DurationAssessment
    requirements: tuple[RequirementEvidence, ...]
    limitations: tuple[str, ...]

    def to_payload(self) -> dict:
        return asdict(self)


_IMPLEMENTATION = r"built|created|developed|implemented|wrote|designed|integrated"
_MAINTENANCE = r"maintained|patched|debugged|repaired|upgraded|fixed"
_OPERATIONS = r"deployed|managed|migrated|operated|used|stored|queried|configured|administered|monitored"
_USAGE = rf"(?:{_IMPLEMENTATION}|{_MAINTENANCE}|{_OPERATIONS}|worked\s+with|experience\s+(?:with|in))"
_CLAUSE_BREAK = re.compile(
    rf"[;!?]|\.(?=\s|$)|\b(?:but|however|whereas)\b|"
    rf"(?:,\s*(?:and\s+)?|\s+and\s+)(?=(?:I\b|{_USAGE}|currently|learning|studying|no|never|completed|assisted|observed)\b)", re.I,
)
_PERSONAL_START = r"\s*(?:[-*\u2022]\s*)?(?:I\s+)?(?:(?:personally|directly|independently|jointly)\s+)?"
_ACTION_START = re.compile(rf"{_PERSONAL_START}(?P<action>{_USAGE})\b", re.I)
_MAINTENANCE_ACTION = re.compile(rf"(?:{_MAINTENANCE})\b", re.I)
_OPERATIONS_ACTION = re.compile(rf"(?:{_OPERATIONS})\b", re.I)
_COLLABORATIVE_ACTION = re.compile(r"\bby\s+(?P<action>building|implementing|developing|writing|maintaining|patching|debugging|operating|deploying|configuring|querying)\b", re.I)
_THIRD_PARTY = re.compile(r"\b(?:other\s+(?:developers|engineers|people|colleagues|teams)|(?:an?|another|an external|the|our|my)\s+(?:vendors?|contractors?|consultants?|developers?|engineers?|colleagues|team))\b", re.I)
_BARE_OTHER_ACTOR = re.compile(r"^\s*(?:[-*\u2022]\s*)?(?:vendors|contractors|consultants|developers|engineers|colleagues)\b", re.I)
_OTHER_ACTOR_ACTION = re.compile(rf"\s*(?:who\s+|that\s+)?{_USAGE}\b", re.I)
_NONPERSONAL_CATEGORIES = frozenset({"organization", "team", "third_party", "indirect"})
_ORGANIZATION = re.compile(r"^\s*(?:[-*\u2022]\s*)?(?:our|the|my)\s+(?:company|organisation|organization|department|client|employer)\b", re.I)
_TEAM = re.compile(r"^\s*(?:[-*\u2022]\s*)?(?:we|(?:our|the|my)\s+team)\b", re.I)
_TEAM_RESPONSIBILITY = re.compile(r"\bteam\s+(?:(?:was|is)\s+)?(?:responsible|owned)\b", re.I)
_LEADERSHIP = re.compile(rf"{_PERSONAL_START}(?:led|supervised|oversaw|directed|coached|mentored|managed(?=\s+(?:(?:a|the|an)\s+)?(?:team|engineers|developers|staff)\b))\b", re.I)
_REVIEW = re.compile(rf"{_PERSONAL_START}(?:reviewed|audited|assessed|performed\s+(?:technical|code)\s+reviews?)\b", re.I)
_COLLABORATION = re.compile(rf"{_PERSONAL_START}(?:collaborated|partnered|paired|contributed\s+to)\b", re.I)
_PROFESSIONAL = re.compile(r"\b(?:professional|commercial|production|on the job|at work)\b", re.I)
_EXPERIENCE_QUALIFIERS = r"(?:(?:any|prior|hands-on|commercial|professional|practical|direct|production|work)\s+)*"
_NEGATED = re.compile(
    rf"\b(?:no|without|lack(?:ed|s|ing)?|(?:do(?:es)? not|don['\u2019]t|doesn['\u2019]t)\s+have)\s+{_EXPERIENCE_QUALIFIERS}experience\b"
    r"|\b(?:never|not)\s+(?:(?:personally|directly)\s+)?(?:use[ds]?|work(?:ed)?\s+with|deploy(?:ed)?|implement(?:ed)?)\b"
    r"|\bwithout\s+(?:ever\s+)?(?:using|deploying|implementing|working\s+with)\b", re.I,
)
_NEGATED_SKILL_PREFIX = re.compile(rf"\b(?:no|without)\s+{_EXPERIENCE_QUALIFIERS}$", re.I)
_NEGATED_SKILL_SUFFIX = re.compile(rf"(?:\s+{_EXPERIENCE_QUALIFIERS}experience\b|\s*:\s*no\s+{_EXPERIENCE_QUALIFIERS}experience\b)", re.I)
_LEARNING = re.compile(r"\b(?:learn(?:ing|er)|studying|tutorials?|introductory|beginner|just started)\b", re.I)
_EDUCATION = re.compile(r"\b(?:education|certifi(?:cation|ed|cate)|courses?|coursework|training|classroom|bootcamp|degree)\b", re.I)
_PASSIVE_DENIAL = re.compile(r"^\s+(?:(?:was|were|is|are)\s+|(?:has|have)\s+(?:not|never)\s+been\s+)(?:(?:not|never)\s+)?(?:personally\s+)?(?:used|deployed|implemented|maintained)\b", re.I)
_PASSIVE_NEGATION = re.compile(r"\b(?:not|never)\b", re.I)
_INDIRECT = re.compile(r"\b(?:observed|shadowed|assisted|exposure to|worked\s+with\s+(?:a|the)\s+team)\b", re.I)
_SKILL_LIST = re.compile(r"\b(?:skills\s*(?:include|:)|familiar\s+with|knowledge\s+of|proficient\s+in)\b|\bskills\s*:", re.I)
_NON_WORK = re.compile(r"\b(?:unemployed|career break|employment gap|parental leave|sabbatical)\b", re.I)
_NON_EMPLOYMENT_DURATION = re.compile(r"\b(?:hobby|personal project|unpaid project|volunteer work|project dates)\b|^\s*(?:[-*]\s*)?project\s*:", re.I)
_KEY = re.compile(r"[0-9a-f]{64}")
_PUBLIC_SECTIONS = {*SECTION_ALIASES, "training"}
_POSIX_PATH = re.compile(r"(?i)\bfile:/{1,3}[^\s<>\"']+|(?<![\w:/])/(?!/)[^\s<>\"']+")


def _attribution(text: str) -> Category | None:
    if _ORGANIZATION.match(text):
        return "organization"
    if _TEAM.match(text):
        return "team"
    if _LEADERSHIP.match(text):
        return "leadership"
    if _REVIEW.match(text):
        return "technical_review"
    if _COLLABORATION.match(text):
        return "collaboration"
    if _INDIRECT.search(text) or _TEAM_RESPONSIBILITY.search(text):
        return "indirect"
    if _BARE_OTHER_ACTOR.match(text):
        return "third_party"
    actor = _THIRD_PARTY.search(text)
    if actor and (not _ACTION_START.match(text) or _OTHER_ACTOR_ACTION.match(text[actor.end():])):
        return "third_party"
    return None


def _denied_passively(text: str, subject: SkillMention, mentions: list[SkillMention]) -> bool:
    end = subject.end
    for next_subject in mentions:
        if next_subject.start < end:
            continue
        if not _COORDINATED_SKILLS.fullmatch(text[end:next_subject.start]):
            break
        end = next_subject.end
    match = _PASSIVE_DENIAL.match(text[end:])
    return bool(match and _PASSIVE_NEGATION.search(match.group()))


def _category(text: str, section: str, mention: SkillMention, mentions: list[SkillMention]) -> tuple[Category, Activity | None]:
    before = text[:mention.start]
    after = text[mention.end:]
    attribution = _attribution(text)
    if attribution in _NONPERSONAL_CATEGORIES:
        return attribution, None
    if (_NEGATED.search(before)
            or _denied_passively(text, mention, mentions)
            or _NEGATED_SKILL_SUFFIX.match(after) and (_NEGATED_SKILL_PREFIX.search(before) or after.lstrip().startswith(":"))):
        return "negated", None
    if _LEARNING.search(text):
        return "learning", None
    if section in {"education", "certifications", "training"} or _EDUCATION.search(text):
        return "education_or_training", None
    if section == "skills" or _SKILL_LIST.search(text):
        return "self_reported_skill", None
    action = _ACTION_START.match(before)
    joint = _COLLABORATIVE_ACTION.search(before) if attribution == "collaboration" else None
    if (action or joint) and attribution not in {"leadership", "technical_review"}:
        verb = (action or joint)["action"]
        if _MAINTENANCE_ACTION.fullmatch(verb) or verb.lower() in ("maintaining", "patching", "debugging"):
            activity = "maintenance"
        elif _OPERATIONS_ACTION.fullmatch(verb) or verb.lower() in ("operating", "deploying", "configuring", "querying"):
            activity = "operations"
        else:
            activity = "implementation" if not verb.lower().startswith(("worked", "experience")) else None
        if (section == "experience" or _PROFESSIONAL.search(text)) and not _NON_EMPLOYMENT_DURATION.search(text):
            return "professional", activity
        return "practical", activity
    if attribution in CAPABILITY_CATEGORIES:
        cue = {"leadership": _LEADERSHIP, "technical_review": _REVIEW, "collaboration": _COLLABORATION}[attribution]
        if cue.match(before):
            return attribution, None
    return "ambiguous", None


def _redact_citation(text: str) -> str:
    return _POSIX_PATH.sub("[redacted]", redact_text(text))


def _source(chunk: dict, start: int, end: int) -> SourceReference:
    metadata, text = chunk["metadata"], chunk["text"]
    # Redact the source line before selecting a display window. The offsets
    # remain relative to the original chunk, not the redacted display text.
    left = text.rfind("\n", 0, start) + 1
    right = text.find("\n", end)
    cleaned = _redact_citation(text[left:right if right != -1 else len(text)]).strip()
    needle = _redact_citation(text[start:end]).strip()
    position = cleaned.find(needle) if needle else -1
    window = max(0, position - 80)
    clipped = cleaned[window:window + MAX_EXCERPT - 6].strip()
    if len(cleaned) <= MAX_EXCERPT:
        clipped = cleaned
    else:
        prefix = "..." if window else ""
        suffix = "..." if window + MAX_EXCERPT - 6 < len(cleaned) else ""
        clipped = f"{prefix}{clipped}{suffix}"
    section = metadata.get("section", "unknown")
    if not isinstance(section, str) or section not in _PUBLIC_SECTIONS or redact_text(section) != section:
        section = "unknown"
    return SourceReference(_source_id(metadata, "document_id"), _source_id(metadata, "chunk_id"), section, (start, end), clipped)


def _source_id(metadata: dict, key: str) -> str | None:
    value = metadata.get(key)
    return value if isinstance(value, str) and _KEY.fullmatch(value) and value == redact_text(value) else None


_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
_MONTH_NAME = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DATE_PART = rf"(?:{_MONTH_NAME}\.?\s+)?\d{{4}}(?:-\d{{2}}(?!\d))?"
_DATE_RANGE = re.compile(
    rf"(?<![\w/])(?P<start>{_DATE_PART})\s*(?:to\b|through\b|[-\u2013\u2014])\s*"
    rf"(?P<end>{_DATE_PART}|present|current|ongoing)(?![\w/-])", re.I,
)
_DATE_HINT = re.compile(r"\b(?:19\d{2}|20\d{2}|present|current|ongoing)\b", re.I)
_NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve".split()
_MINIMUM = r"(?:at least|more than|over)\s+"
_MAXIMUM = r"(?:at most|no more than|up to|less than|under)\s+"
_DURATION = re.compile(
    rf"(?<![\w.\-])(?:(?P<minimum>{_MINIMUM})|(?P<maximum>{_MAXIMUM})|(?P<approximate>(?:about|approximately|around|nearly)\s+|~\s*))?"
    rf"(?P<number>\d{{1,3}}(?:\.\d{{1,2}})?|{'|'.join(_NUMBERS)})\s*(?P<plus>\+)?\s*"
    r"(?P<unit>years?|yrs?|months?|mos?)\b", re.I,
)
_SKILL_AFTER = re.compile(r"\s*(?:of\s+)?(?:(?:professional|commercial|production|hands-on)\s+)?(?:(?:experience|use|work)\s+)?(?:with\s+|in\s+|using\s+)?", re.I)
_SKILL_BEFORE = re.compile(r"\s*(?:(?:(?:professional|commercial|production)\s+)?experience(?:\s+of)?\s*[:=]?|[:,=]|for)?\s*", re.I)
_OVERALL = re.compile(r"\b(?:overall|total|professional|industry|career|work)\b|\bof\s+experience\b", re.I)
_OVERALL_QUALIFIER = re.compile(r"\b(?:overall|total|career)\b", re.I)
_RANGE_PREFIX = re.compile(r"(?:\bbetween\s+\w+\s+and|\b\d+(?:\.\d+)?\s*(?:to|[-\u2013\u2014]))\s*$", re.I)
_COORDINATED_SKILLS = re.compile(r"\s*(?:and|or|,|/|&)\s*", re.I)
_SCOPE_PREFIX = re.compile(r"\b(?:commercial|professional|production)\s+$", re.I)
_SCOPE_SUFFIX = re.compile(r"^\s*(?:of\s+)?(?:commercial|professional|production)\s+(?:experience|use|work)\b", re.I)

_Durations = dict[str | None, list[DurationEvidence]]
_SkillObservations = dict[str, dict[tuple[Category, str], SkillEvidence]]


@dataclass(frozen=True)
class _Role:
    start: int
    end: int
    precision: Literal["month", "year"]
    source: SourceReference

    def observation(self, skill_source: SourceReference | None = None) -> DurationEvidence:
        return DurationEvidence(
            "role_associated" if skill_source else "employment_interval", self.precision, self.source,
            self.end - self.start, _month_label(self.start), _month_label(self.end), skill_source,
        )


def _month_label(index: int) -> str:
    year, month = divmod(index, 12)
    return f"{year:04d}-{month + 1:02d}"


def _date_part(value: str, *, end: bool) -> tuple[int, bool] | None:
    parts = value.split()
    if value.isdecimal():
        year, month = int(value), 12 if end else 1
        year_only = True
    elif len(parts) == 1 and "-" in value:
        year, month = map(int, value.split("-"))
        year_only = False
    else:
        name, year_text = parts
        if not year_text.isdecimal():
            return None
        year, month = int(year_text), _MONTHS.index(name[:3].lower()) + 1
        year_only = False
    if not 1900 <= year <= 9999 or not 1 <= month <= 12:
        return None
    return year * 12 + month - 1 + int(end), year_only


def _role(match: re.Match, reference: date, source: SourceReference) -> _Role | None:
    current = reference.year * 12 + reference.month - 1
    start = _date_part(match["start"], end=False)
    ongoing = match["end"].lower() in {"present", "current", "ongoing"}
    end = (current, False) if ongoing else _date_part(match["end"], end=True)
    if start is None or end is None or start[0] > current:
        return None
    if end[0] > current + 1 and not end[1]:
        return None
    if end[1] and end[0] > (reference.year + 1) * 12:
        return None
    stop = min(end[0], current + int(not ongoing))
    if stop <= start[0]:
        return None
    return _Role(start[0], stop, "year" if start[1] or end[1] else "month", source)


def _union_months(observations: list[DurationEvidence]) -> int | None:
    intervals = sorted((item.start_month, item.end_month_exclusive) for item in observations if item.start_month and item.end_month_exclusive)
    if not intervals:
        return None

    def month_index(label: str) -> int:
        year, month = map(int, label.split("-"))
        return year * 12 + month - 1

    total = previous_end = 0
    for start, end in intervals:
        first, last = month_index(start), month_index(end)
        total += max(0, last - max(previous_end, first))
        previous_end = max(last, previous_end)
    return total


def _clauses(line: str):
    start = 0
    for separator in _CLAUSE_BREAK.finditer(line):
        if (separator.group().strip() not in {".", ";", "!", "?"}
                and not re.match(r"\s*I\b", line[separator.end():])
                and _attribution(line[start:separator.start()]) in _NONPERSONAL_CATEGORIES):
            continue
        yield start, line[start:separator.start()]
        start = separator.end()
    yield start, line[start:]


def _claim_target(text: str, match: re.Match, mentions: list[SkillMention]) -> tuple[SkillMention | None, bool]:
    for index, mention in enumerate(mentions):
        if match.end() <= mention.start and _SKILL_AFTER.fullmatch(text[match.end():mention.start]):
            coordinated = index + 1 < len(mentions) and _COORDINATED_SKILLS.fullmatch(text[mention.end:mentions[index + 1].start])
            return mention, bool(coordinated)
    for index in range(len(mentions) - 1, -1, -1):
        mention = mentions[index]
        if mention.end <= match.start() and _SKILL_BEFORE.fullmatch(text[mention.end:match.start()]):
            coordinated = index > 0 and _COORDINATED_SKILLS.fullmatch(text[mentions[index - 1].end:mention.start])
            return mention, bool(coordinated)
    return None, False


def _append_claims(
    claims: _Durations, chunk: dict, section: str, text: str, offset: int, mentions: list[SkillMention],
) -> None:
    if (section in {"education", "certifications", "training"} or _EDUCATION.search(text)
            or _LEARNING.search(text) or _attribution(text) is not None or _NEGATED.search(text)):
        return
    for match in _DURATION.finditer(text):
        if _RANGE_PREFIX.search(text[:match.start()]):
            continue
        number = match["number"].lower()
        value = _NUMBERS.index(number) if number in _NUMBERS else float(number)
        months = value * (12 if match["unit"].lower().startswith(("y", "yr")) else 1)
        if not float(months).is_integer() or not 0 <= months <= 1200:
            continue
        target, coordinated = _claim_target(text, match, mentions)
        if coordinated:
            continue
        if target is None and (section in {"projects", "skills"} or _NON_EMPLOYMENT_DURATION.search(text)
                               or not _OVERALL.search(text) or (mentions and not _OVERALL_QUALIFIER.search(text))):
            continue
        key = normalized_skill(target.skill) if target else None
        start = min(match.start(), target.start) if target else match.start()
        end = max(match.end(), target.end) if target else match.end()
        if target:
            if prefix := _SCOPE_PREFIX.search(text[:start]):
                start = prefix.start()
            if suffix := _SCOPE_SUFFIX.match(text[end:]):
                end += suffix.end()
        if match["maximum"] and match["plus"]:
            continue
        precision = ("maximum" if match["maximum"] else "minimum" if match["minimum"] or match["plus"] else
                     "approximate" if match["approximate"] else "reported")
        claim_scope = evidence_scope(text[start:end] if target else text)
        claims[key].append(DurationEvidence("self_reported", precision, _source(chunk, offset + start, offset + end), int(months), scope=claim_scope))


def _professional_key(kind: str, subject: str) -> str:
    return f"{'activity' if kind == 'activity_experience' else kind}:{subject}"


_ACTIVITY_DENIAL = re.compile(rf"{_PERSONAL_START}(?:(?:have|has|had|did|do)\s+)?(?:never|not)\s+(?:personally\s+)?$", re.I)
_ACTIVITY_TENURE_PREFIX = re.compile(rf"{_PERSONAL_START}(?:(?:spent|have|had|with)\s+)?$", re.I)
_ROLE_TENURE_PREFIX = re.compile(
    rf"{_PERSONAL_START}(?:(?:senior|junior|staff|lead|principal|software|backend|machine learning|"
    r"ML|data|cloud|platform|Java|full.stack)\s+){0,5}"
    r"(?:engineer|developer|consultant|scientist|architect)\s+with\s+$", re.I)
_ACTIVITY_TENURE_LINK = re.compile(r"\s*(?:of\s+)?(?:experience\s+)?(?:in\s+)?", re.I)
_NONPROFESSIONAL = re.compile(r"\b(?:academic|university|student|experiment(?:al)?|prototype|sandbox|staging|pre-production|production-like|mock|demo|hobby|hypothetical|planned|proposed|would|intended to|hope to)\b", re.I)
_ACTIVITY_OBJECT_NEGATION = re.compile(r"\b(?:not|never|without)\b", re.I)
_WORK_CONTEXT = re.compile(r"\b(?:professional|commercial|at work|on the job)\b", re.I)
_MACHINE_LEARNING = re.compile(r"\bmachine learning\b", re.I)
_CAPABILITY_ACTION = re.compile(rf"{_PERSONAL_START}(?:designed|built|implemented|developed|created|added|integrated)\b", re.I)
_CAPABILITY_LINK = re.compile(r"(?:[\s-]+(?:in|on|for|to|with|the|a|our|bounded|exponential|mechanisms?|request|operations?|using))*[\s-]*", re.I)


def _api_reliability_context(clause: str, signal: re.Match) -> bool:
    for context in API_CONTEXT.finditer(clause):
        left, right = sorted((context, signal), key=lambda match: match.start())
        if left.end() <= right.start() and _CAPABILITY_LINK.fullmatch(clause[left.end():right.start()]):
            return True
    return False


def _activity_claims(text: str, action: re.Match):
    for claim in _DURATION.finditer(text):
        prefix = text[:claim.start()]
        role_claim = bool(_ROLE_TENURE_PREFIX.fullmatch(prefix))
        left = (claim.end() <= action.start() and (role_claim or _ACTIVITY_TENURE_PREFIX.fullmatch(prefix))
                and _ACTIVITY_TENURE_LINK.fullmatch(text[claim.end():action.start()]))
        right = (action.end() <= claim.start() and re.fullmatch(r"\s+for\s+", text[action.end():claim.start()], re.I))
        if (left or right) and not (claim["maximum"] and claim["plus"]):
            yield claim, bool(left), bool(left and role_claim)


def _record_professional(chunk, section, clause, offset, active_role, wanted, observations, durations):
    actor = _attribution(clause)
    work_context = section == "experience" or _WORK_CONTEXT.search(clause)
    limited = (actor is not None or section in {"skills", "education", "certifications", "training"}
               or _LEARNING.search(_MACHINE_LEARNING.sub("", clause)) or _EDUCATION.search(clause)
               or _NONPROFESSIONAL.search(clause) or _NON_EMPLOYMENT_DURATION.search(clause))
    for key, rule in wanted.items():
        activity = key.startswith("activity:")
        match = next((signal for signal in rule.finditer(clause)
                      if activity or _api_reliability_context(clause, signal)), None)
        if not match:
            continue
        prefix = clause[:match.start()]
        claims = list(_activity_claims(clause, match)) if activity else []
        personal = re.fullmatch(_PERSONAL_START, prefix, re.I)
        if actor is None and (_ACTIVITY_DENIAL.fullmatch(prefix) or _NEGATED.search(prefix)):
            category, status = "negated", "contradicted"
        elif not limited and (work_context or any(role for _, _, role in claims)) and (
            not _ACTIVITY_OBJECT_NEGATION.search(clause)
        ) and (
            (personal or any(left for _, left, _ in claims)) if activity else _CAPABILITY_ACTION.match(clause)
        ):
            category, status = "professional", "supported"
        else:
            category, status = "ambiguous", "uncertain"
        citation = _source(chunk, offset + match.start(), offset + match.end())
        observation = SkillEvidence(category, status, "limited" if status == "uncertain" else "direct", citation)
        observations[key].setdefault((category, normalized_skill(clause)), observation)
        if status != "supported" or not activity:
            continue
        if active_role:
            durations[key].append(active_role.observation(citation))
        for claim, _, _ in claims:
            number = claim["number"].lower()
            months = (_NUMBERS.index(number) if number in _NUMBERS else float(number)) * (12 if claim["unit"].lower().startswith("y") else 1)
            if float(months).is_integer() and 0 <= months <= 1200:
                precision = ("maximum" if claim["maximum"] else "minimum" if claim["minimum"] or claim["plus"] else
                             "approximate" if claim["approximate"] else "reported")
                source = _source(chunk, offset + min(claim.start(), match.start()), offset + max(claim.end(), match.end()))
                durations[key].append(DurationEvidence("self_reported", precision, source, int(months)))


def _collect(chunks: list[dict], wanted: set[str], reference: date, professional: dict) -> tuple[_SkillObservations, _Durations]:
    skills, durations = defaultdict(dict), defaultdict(list)
    seen = set()
    for chunk in chunks:
        metadata, text = chunk["metadata"], chunk["text"]
        section = metadata.get("section", "unknown")
        signature = (_source_id(metadata, "document_id"), section, tuple(normalized_skill(line) for line in text.splitlines()))
        if section == "header" or signature in seen:
            continue
        seen.add(signature)
        offset = 0
        active_role = None
        for raw_line in text.splitlines(keepends=True):
            line = raw_line.rstrip("\r\n")
            date_matches = list(_DATE_RANGE.finditer(line)) if section == "experience" else []
            nonwork = _EDUCATION.search(line) or _LEARNING.search(line) or _NON_WORK.search(line) or _NON_EMPLOYMENT_DURATION.search(line)
            if date_matches:
                match = date_matches[0]
                citation = _source(chunk, offset + match.start(), offset + match.end())
                active_role = _role(match, reference, citation) if len(date_matches) == 1 and not nonwork else None
                if active_role:
                    durations[None].append(active_role.observation())
                elif not nonwork:
                    durations[None].append(DurationEvidence("unresolved_dates", "unknown", citation))
            elif not _ACTION_START.match(line.lstrip()):
                active_role = None
                if section == "experience" and _DATE_HINT.search(line) and not nonwork:
                    durations[None].append(DurationEvidence("unresolved_dates", "unknown", _source(chunk, offset, offset + len(line))))
            for start, clause in _clauses(line):
                if professional:
                    _record_professional(chunk, section, clause, offset + start, active_role, professional, skills, durations)
                mentions = skill_mentions(clause)
                canonical_clause = clause
                for alias in reversed(mentions):
                    canonical_clause = canonical_clause[:alias.start] + alias.skill + canonical_clause[alias.end:]
                fingerprint = normalized_skill(canonical_clause).strip(" ,.-*\u2022")
                for mention in mentions:
                    key = normalized_skill(mention.skill)
                    if key not in wanted:
                        continue
                    category, activity = _category(clause, section, mention, mentions)
                    source = _source(chunk, offset + start + mention.start, offset + start + mention.end)
                    personal = category in {"professional", "practical"} or category in CAPABILITY_CATEGORIES
                    status = "supported" if personal else "contradicted" if category == "negated" else "uncertain"
                    strength = "direct" if status != "uncertain" else "uncertain" if category == "ambiguous" else "limited"
                    # Compare canonicalized clauses across overlapping chunks, without treating repeated mentions as corroboration.
                    scope = category if category in CAPABILITY_CATEGORIES else evidence_scope(clause, capabilities=category == "negated")
                    if scope == "general" and category == "professional":
                        scope = "professional"
                    skills[key].setdefault((category, fingerprint), SkillEvidence(category, status, strength, source, scope, activity))
                    if category == "professional" and active_role:
                        durations[key].append(active_role.observation(source))
                _append_claims(durations, chunk, section, clause, offset + start, mentions)
            offset += len(raw_line)
    return skills, durations


def _duration(items: list[DurationEvidence], *, overall: bool) -> DurationAssessment:
    unique = {}
    for item in items:
        cited_role = normalized_skill(item.source.excerpt) if item.category != "self_reported" else None
        signature = (item.category, item.precision, item.months, item.start_month, item.end_month_exclusive, cited_role, item.scope)
        unique.setdefault(signature, item)
    observations = list(unique.values())
    claims = [item for item in observations if item.category == "self_reported"]
    reported = {item.months for item in claims}
    precise = {item.months for item in claims if item.precision == "reported"}
    roles = [item for item in observations if item.start_month is not None]
    dated = _union_months([item for item in roles if item.precision == "month"]) if overall else None
    upper = _union_months(roles) if any(item.precision == "year" for item in roles) or not overall else None
    limitations = []
    if len(reported) > 1:
        limitations.append("Multiple distinct self-reported durations require review.")
    if any(item.precision != "reported" for item in claims):
        limitations.append("Qualified claims remain labeled as approximate, minimum or maximum.")
    if any(item.category == "unresolved_dates" for item in observations):
        limitations.append("Some employment date evidence could not be interpreted.")
    if roles and overall:
        limitations.append("Observed roles may be incomplete. Calendar coverage cannot establish full-time equivalent experience.")
    if roles and not overall:
        limitations.append("Role coverage bounds possible exposure. Continuous skill use is unknown.")
    if overall and upper is not None:
        limitations.append("Year-only endpoints contribute only to the possible calendar envelope.")
    if not observations:
        limitations.append("No attributable duration in the retrieved chunks.")
    if len(observations) > MAX_OBSERVATIONS:
        limitations.append("Only a subset of duration citations is displayed.")
    summary = next(iter(precise)) if len(reported) == len(precise) == 1 else None
    uncertain = len(reported) > 1 or any(item.category == "unresolved_dates" for item in observations)
    status = "supported" if not uncertain and (summary is not None or dated is not None) else "uncertain" if observations else "not_found"
    representatives = sorted(observations, key=lambda item: item.category != "self_reported")
    return DurationAssessment(status, summary, dated, upper, tuple(representatives[:MAX_OBSERVATIONS]), tuple(limitations), len(reported) > 1)


def assess_candidate_evidence(
    chunks: list[dict], requirements: Requirements, *, reference_date: date | None = None,
) -> CandidateEvidence:
    """Classify observations without making eligibility or competency judgments."""
    reference = reference_date or date.today()
    items = {}
    for item in requirements.items:
        items.setdefault(item.identifier, item)
    selected = list(items.values())[:MAX_REQUIREMENTS]
    wanted = {normalized_skill(item.skill) for item in selected if item.skill}
    professional = {_professional_key(item.kind, item.subject):
                    (CAPABILITIES if item.kind == "capability" else ACTIVITIES)[item.subject]
                    for item in selected if item.kind in PROFESSIONAL_KINDS and item.assessment_limitation is None}
    skills, durations = _collect(chunks, wanted, reference, professional)
    overall = _duration(durations[None], overall=True)
    rows = []
    for item in selected:
        identifier = redact_text(item.identifier)
        if item.assessment_limitation:
            rows.append(RequirementEvidence(identifier, "unassessable", None, (), _duration([], overall=False), (item.assessment_limitation,)))
            continue
        if item.kind == "overall_experience":
            rows.append(RequirementEvidence(identifier, overall.status, None, (), overall, ()))
            continue
        key = _professional_key(item.kind, item.subject) if item.subject else normalized_skill(item.skill)
        observations = list(skills[key].values())
        requested_scope = evidence_scope(item.original_text) if not item.subject else "general"
        statuses = {"uncertain" if observation.category in CAPABILITY_CATEGORIES and observation.scope != requested_scope
                    else observation.status for observation in observations}
        duration = _duration(durations[key], overall=False)
        positive_claim = any(observation.months and observation.category == "self_reported"
                             for observation in durations[key])
        mixed = "contradicted" in statuses and ("supported" in statuses or positive_claim)
        skill_status = ("uncertain" if mixed else "supported" if "supported" in statuses else
                        "contradicted" if "contradicted" in statuses else "uncertain" if statuses else "not_found")
        limitations = []
        if mixed:
            limitations.append("Positive and negated observations coexist. Review the scope of each citation.")
        if len(observations) > MAX_OBSERVATIONS:
            limitations.append("Only a subset of skill citations is displayed.")
        # Keep direct and negated observations visible before filling remaining slots.
        first_by_status, first_by_scope = {}, {}
        for observation in observations:
            first_by_status.setdefault(observation.status, observation)
            first_by_scope.setdefault((observation.status, observation.scope), observation)
        representatives = tuple(dict.fromkeys([*first_by_status.values(), *first_by_scope.values(), *observations]))
        status = skill_status
        if item.kind in ("skill_experience", "activity_experience") and skill_status != "contradicted" and not mixed:
            status = duration.status
            if status == "not_found" and skill_status != "not_found":
                status = "uncertain"
        rows.append(RequirementEvidence(identifier, status, skill_status, tuple(representatives[:MAX_OBSERVATIONS]), duration, tuple(limitations)))

    limitations = [
        "Only retrieved chunks were inspected. Missing evidence does not establish absence.",
        "Evidence strength is heuristic. Skills outside the shared vocabulary and ambiguous wording may be missed.",
        "Source offsets are half-open character spans in the indexed chunk. Excerpts are redacted for display.",
    ]
    if len(items) > MAX_REQUIREMENTS:
        limitations.append("Some requirement identifiers were omitted from the bounded result.")
    return CandidateEvidence(reference.isoformat(), overall, tuple(rows), tuple(limitations))
