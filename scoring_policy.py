"""Deterministic, versioned requirements alignment and evidence review."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from math import fsum, isclose
from statistics import mean
from typing import Literal

from candidate_evidence import MAX_REQUIREMENTS, CandidateEvidence, RequirementEvidence
from privacy import redact_text
from requirements_model import (
    CAPABILITY_SCOPES,
    EvidenceScope,
    Requirement,
    Requirements,
    evidence_scope,
)

POLICY_VERSION = "2.0"
Status = Literal["supported", "contradicted", "uncertain", "not_found", "conflicting", "insufficient", "unassessable"]
Priority = Literal["mandatory", "optional"]


@dataclass(frozen=True)
class ScoringWeights:
    mandatory_skills: float = 0.50
    optional_skills: float = 0.15
    experience: float = 0.20
    semantic: float = 0.15

    def __post_init__(self) -> None:
        values = tuple(asdict(self).values())
        if (any(type(value) not in (int, float) or not 0 <= value <= 1 for value in values)
                or not isclose(fsum(values), 1.0, rel_tol=0, abs_tol=1e-12)):
            raise ValueError("Scoring weights must be finite fractions between zero and one that sum to one.")


DEFAULT_WEIGHTS = ScoringWeights()


@dataclass(frozen=True)
class Criterion:
    identifier: str
    label: str
    priority: Priority
    kind: Literal["skill", "alternative", "overall_experience", "skill_experience", "activity", "activity_experience", "capability"]
    scope: EvidenceScope
    evidence_ids: tuple[str, ...]
    minimum_months: int | None = None
    assessment_limitation: str | None = None


@dataclass(frozen=True)
class UnresolvedRequirement:
    identifier: str | None
    label: str
    status: Literal["ambiguous", "insufficient_requirements"]


@dataclass(frozen=True)
class ScoringPlan:
    criteria: tuple[Criterion, ...]
    unresolved_requirements: tuple[UnresolvedRequirement, ...]

    @property
    def clarification(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(item.label for item in self.unresolved_requirements))


@dataclass(frozen=True)
class CriterionAssessment:
    criterion: Criterion
    status: Status
    credit: float
    supported_months: int | None = None
    duration_basis: Literal["self_reported", "observed_coverage"] | None = None
    options: tuple[tuple[str, Status], ...] = ()


@dataclass(frozen=True)
class ScoreAssessment:
    score: float | None
    policy_version: str
    configured_weights: dict[str, float]
    effective_weights: dict[str, float]
    component_scores: dict[str, float | None]
    contributions: dict[str, float] | None
    mandatory: tuple[CriterionAssessment, ...]
    optional: tuple[CriterionAssessment, ...]
    evidence_review_status: Literal["requirements_supported", "review_required", "clarification_required"]
    clarification: tuple[str, ...]
    unresolved_requirements: tuple[UnresolvedRequirement, ...]
    limitations: tuple[str, ...]

    def to_payload(self) -> dict:
        return asdict(self)


def _flat_groups(requirements: Requirements) -> dict[tuple[str, ...], Priority]:
    memberships = {}
    for item in requirements.items:
        if item.alternatives and item.kind == "skill":
            memberships.setdefault(tuple(sorted(item.alternatives)), []).append(item)
    groups = {}
    conflicts = set(requirements.conflicts)
    for members, items in memberships.items():
        identifiers = {f"skill:{member}" for member in members}
        priorities = {item.alternative_priority for item in items}
        if (identifiers == {item.identifier for item in items} and len(priorities) == 1 and None not in priorities
                and not identifiers & conflicts
                and not any(item.identifier in identifiers and tuple(sorted(item.alternatives)) != members
                            for item in requirements.items)
                and not any(item.skill and item.kind == "skill_experience" and item.alternatives
                            and set(item.alternatives).intersection(members) for item in requirements.items)):
            groups[members] = priorities.pop()
    return groups


def build_scoring_plan(requirements: Requirements) -> ScoringPlan:
    identifiers = {item.identifier for item in requirements.items}
    if len(identifiers) > MAX_REQUIREMENTS:
        return ScoringPlan((), (UnresolvedRequirement(None, f"Narrow the request to {MAX_REQUIREMENTS} distinct criteria for evidence assessment.",
                                                      "insufficient_requirements"),))
    groups = _flat_groups(requirements)
    clarification = []
    for item in requirements.clarification_items:
        if item.kind == "skill" and tuple(sorted(item.alternatives)) in groups:
            continue
        label = item.subject or item.skill or "Overall experience"
        if item.kind == "skill_experience":
            label += " experience"
        clarification.append(UnresolvedRequirement(redact_text(item.identifier), redact_text(label), "ambiguous"))

    criteria = []
    for item in requirements.active_items:
        label = (f"Skill: {item.skill}" if item.kind == "skill" else
                 item.subject if item.subject and item.minimum_months is None else _duration_label(item))
        identifier = redact_text(item.identifier)
        criteria.append(Criterion(identifier, redact_text(label), item.priority, item.kind,
                                   "general" if item.subject else evidence_scope(item.original_text), (identifier,),
                                   item.minimum_months, item.assessment_limitation))
    for members, priority in groups.items():
        evidence_ids = tuple(redact_text(f"skill:{name}") for name in members)
        names = {item.identifier: item.skill for item in requirements.items}
        label = redact_text(" or ".join(names[f"skill:{name}"] for name in members))
        criteria.append(Criterion("alternative:" + "|".join(evidence_ids), label, priority, "alternative", "general", evidence_ids))
    duration_by_skill = {item.identifier.replace("_experience:", ":", 1): item for item in criteria
                         if item.kind in ("skill_experience", "activity_experience") and item.minimum_months}
    criteria = [item for item in criteria if not (
        item.kind in ("skill", "activity") and (duration := duration_by_skill.get(item.identifier))
        and item.priority == duration.priority and _scope_matches(item.scope, duration.scope)
    )]
    if not criteria and not clarification:
        clarification.append(UnresolvedRequirement(None, "Specify at least one skill or experience criterion.", "insufficient_requirements"))
    return ScoringPlan(tuple(criteria), tuple(clarification))


def _duration_label(item: Requirement) -> str:
    if item.subject:
        return f"Minimum activity duration ({item.subject}): {item.duration_text}"
    return (f"Minimum {item.skill} experience: {item.duration_text}" if item.skill
            else f"Minimum experience: {item.duration_text}")


def _scope_matches(required: EvidenceScope, observed: EvidenceScope) -> bool:
    if required in CAPABILITY_SCOPES or observed in CAPABILITY_SCOPES:
        return required == observed
    return required == "general" or required == observed or required == "professional" and observed == "commercial"


def _skill_status(row: RequirementEvidence | None, scope: EvidenceScope) -> Status:
    if not row or not row.observations:
        return "not_found"
    positive = {item.scope for item in row.observations if item.status == "supported"
                and scope != "proficiency" and _scope_matches(scope, item.scope)}
    negative = {item.scope for item in row.observations if item.status == "contradicted"}
    if any(_scope_matches(denial, usage) for denial in negative for usage in positive):
        return "conflicting"
    if positive:
        return "supported"
    return "contradicted" if any(_scope_matches(denial, scope) for denial in negative) else "uncertain"


def _duration_assessment(criterion: Criterion, row: RequirementEvidence | None, evidence: CandidateEvidence) -> CriterionAssessment:
    minimum = criterion.minimum_months
    if minimum == 0:
        return CriterionAssessment(criterion, "supported", 1)
    overall = criterion.kind == "overall_experience"
    if not overall and row is None:
        return CriterionAssessment(criterion, "not_found", 0)
    duration = evidence.overall_experience if overall else row.duration
    skill_status = _skill_status(row, criterion.scope)
    if duration.conflicting_claims or skill_status == "conflicting":
        return CriterionAssessment(criterion, "conflicting", 0)

    reported = duration.reported_months
    if criterion.scope != "general" and not any(
        item.category == "self_reported" and item.precision == "reported" and item.months == reported
        and criterion.scope != "proficiency" and _scope_matches(criterion.scope, item.scope)
        for item in duration.observations
    ):
        reported = None
    dated = duration.dated_months if overall and criterion.scope in ("general", "professional") else None
    if reported is not None and dated is not None and dated > reported:
        return CriterionAssessment(criterion, "conflicting", 0)
    if skill_status == "contradicted":
        return CriterionAssessment(criterion, "conflicting" if reported and reported > 0 else "contradicted", 0)
    if duration.status != "supported":
        unknown = duration.status == "not_found" and skill_status == "not_found"
        return CriterionAssessment(criterion, "not_found" if unknown else "uncertain", 0)
    if reported is not None:
        status = "supported" if reported >= minimum else "insufficient"
        return CriterionAssessment(criterion, status, min(reported / minimum, 1), reported, "self_reported")
    if dated is not None:
        status = "supported" if dated >= minimum else "uncertain"
        return CriterionAssessment(criterion, status, min(dated / minimum, 1), dated, "observed_coverage")
    return CriterionAssessment(criterion, "uncertain", 0)


def _criterion_assessment(criterion: Criterion, rows: dict[str, RequirementEvidence], evidence: CandidateEvidence) -> CriterionAssessment:
    if criterion.assessment_limitation:
        return CriterionAssessment(criterion, "unassessable", 0)
    if criterion.minimum_months is not None:
        return _duration_assessment(criterion, rows.get(criterion.evidence_ids[0]), evidence)
    options = tuple((key, _skill_status(rows.get(key), criterion.scope)) for key in criterion.evidence_ids)
    statuses = {status for _, status in options}
    if "supported" in statuses:
        status = "supported"
    elif "conflicting" in statuses:
        status = "conflicting"
    elif statuses == {"contradicted"}:
        status = "contradicted"
    elif statuses == {"not_found"}:
        status = "not_found"
    else:
        status = "uncertain"
    return CriterionAssessment(criterion, status, float(status == "supported"),
                               options=options if criterion.kind == "alternative" else ())


def semantic_alignment(chunks: list[dict]) -> float:
    """Apply the legacy max/mean blend to the best three distinct chunks."""
    def relevance(chunk: dict) -> float:
        value = chunk.get("relevance", 0)
        if type(value) not in (int, float) or not 0 <= value <= 1:
            return 0.0
        return float(value)

    ids, contents, distinct = set(), set(), []
    for chunk in sorted(chunks, key=relevance, reverse=True):
        chunk_id = chunk["metadata"].get("chunk_id")
        content = " ".join(chunk["text"].casefold().split())
        if (chunk_id and chunk_id in ids) or content in contents:
            continue
        if chunk_id:
            ids.add(chunk_id)
        contents.add(content)
        distinct.append(relevance(chunk))
        if len(distinct) == 3:
            break
    return (0.7 * distinct[0] + 0.3 * mean(distinct)) * 100 if distinct else 0.0


def score_candidate(plan: ScoringPlan, evidence: CandidateEvidence, chunks: list[dict],
                    weights: ScoringWeights = DEFAULT_WEIGHTS) -> ScoreAssessment:
    rows = {item.requirement_id: item for item in evidence.requirements}
    assessments = tuple(_criterion_assessment(criterion, rows, evidence) for criterion in plan.criteria)
    mandatory = tuple(item for item in assessments if item.criterion.priority == "mandatory")
    optional = tuple(item for item in assessments if item.criterion.priority == "optional")

    def alignment(items: Iterable[CriterionAssessment]) -> float | None:
        credits = [item.credit for item in items]
        return mean(credits) * 100 if credits else None

    skills = [item for item in assessments if item.criterion.minimum_months is None]
    components = {
        "mandatory_skills": alignment(item for item in skills if item.criterion.priority == "mandatory"),
        "optional_skills": alignment(item for item in skills if item.criterion.priority == "optional"),
        "experience": alignment(item for item in assessments if item.criterion.minimum_months is not None),
        "semantic": semantic_alignment(chunks),
    }
    configured = asdict(weights)
    total_weight = fsum(configured[key] for key, value in components.items() if value is not None)
    effective = {key: configured[key] / total_weight if total_weight and value is not None else 0.0
                 for key, value in components.items()}
    scored = not plan.clarification and total_weight > 0
    contributions = {key: effective[key] * (value or 0.0) for key, value in components.items()} if scored else None
    status = ("clarification_required" if plan.clarification else "review_required" if any(
        item.status != "supported" for item in mandatory
    ) else "requirements_supported")
    limitations = ["Scores measure heuristic alignment with the available evidence.",
                   "Duration from observed roles measures calendar coverage. Workload and full career coverage are unknown."]
    if not total_weight:
        limitations.append("Applicable components have zero configured weight.")
    if plan.clarification:
        limitations.append("Scoring is withheld while requirement clarification is outstanding.")
    if any(item.status == "unassessable" for item in assessments):
        limitations.append("Unassessable criteria remain in the applicable denominator with zero confirmed credit.")
    return ScoreAssessment(min(100.0, fsum(contributions.values())) if contributions is not None else None,
                           POLICY_VERSION, configured, effective, components, contributions, mandatory, optional,
                           status, plan.clarification, plan.unresolved_requirements, tuple(limitations))
