"""Document-level aggregation and deterministic ranking over retrieved evidence."""

from dataclasses import dataclass, field
from hashlib import sha256
from typing import Literal

from candidate_evidence import CandidateEvidence
from scoring_policy import ScoreAssessment

RANKING_SCHEMA_VERSION = 1
Group = Literal["supported", "evidence_review", "clarification"]
GROUPS: tuple[Group, ...] = ("supported", "evidence_review", "clarification")


@dataclass
class Candidate:
    candidate_id: str
    document_id: str | None
    name: str
    source: str
    chunks: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class AssessedCandidate:
    candidate: Candidate
    assessment: ScoreAssessment
    evidence: CandidateEvidence


def _chunk_order(chunk: dict) -> tuple:
    metadata = chunk["metadata"]
    return (
        -chunk["relevance"], metadata.get("chunk_id") or "", metadata.get("section") or "",
        metadata.get("chunk_index", -1), chunk["text"], metadata.get("candidate_name") or "",
    )


def aggregate_candidates(chunks: list[dict]) -> list[Candidate]:
    """Treat each indexed source as one candidate identity."""
    by_source: dict[str, list[dict]] = {}
    for chunk in chunks:
        source = chunk["metadata"].get("resume_path")
        if isinstance(source, str) and source:
            by_source.setdefault(source, []).append(chunk)

    pool = []
    for source, source_chunks in by_source.items():
        # The backend hashes its canonical corpus-relative source the same way.
        source_id = sha256(source.encode("utf-8")).hexdigest()
        ordered = sorted(source_chunks, key=_chunk_order)
        document_id = source_id if any(row["metadata"].get("document_id") == source_id for row in ordered) else None
        name = next((row["metadata"]["candidate_name"] for row in ordered if row["metadata"].get("candidate_name")),
                    "Unknown Candidate")
        unique = []
        seen_ids, seen_text = set(), set()
        for row in ordered:
            metadata = row["metadata"]
            if metadata.get("document_id") not in (None, source_id):
                # Imported inputs can lack the SQLite source-to-ID guarantee.
                metadata = {key: value for key, value in metadata.items() if key not in ("document_id", "chunk_id")}
                row = {**row, "metadata": metadata}
            chunk_id = metadata.get("chunk_id")
            # Keep section distinctions, which determine how the evidence is interpreted.
            content = (metadata.get("section"), row["text"])
            if (chunk_id and chunk_id in seen_ids) or content in seen_text:
                continue
            if chunk_id:
                seen_ids.add(chunk_id)
            seen_text.add(content)
            unique.append(row)
        pool.append(Candidate(source_id, document_id, name, source, unique))
    return pool


def rank_candidates(pool: list[AssessedCandidate]) -> dict[Group, list[AssessedCandidate]]:
    groups: dict[Group, list[AssessedCandidate]] = {group: [] for group in GROUPS}
    for row in pool:
        status = row.assessment.evidence_review_status
        group = ("supported" if status == "requirements_supported" else
                 "clarification" if status == "clarification_required" else "evidence_review")
        groups[group].append(row)
    for rows in groups.values():
        rows.sort(key=_rank_key)
    return groups


def _rank_key(row: AssessedCandidate) -> tuple[bool, float, str]:
    score = row.assessment.score
    return score is None, -score if score is not None else 0.0, row.candidate.candidate_id
