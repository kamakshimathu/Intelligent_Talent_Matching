# Structured requirements

M3A shares a validated requirements model between the conversational agent and
the deterministic matcher. The model carries the requirements separately from
the text used for retrieval. This avoids a second interpretation of priorities
when the agent turns a conversation into a search query.

## Contract

| Field | Meaning |
| --- | --- |
| `schema_version` | Version 3 adds scoped professional criteria. Versions 1 and 2 still load. Contracts with only legacy kinds continue to serialize as version 2. |
| `original_text` | Original request on the model, or the source phrase on an individual item. |
| `role` | Display and retrieval context. An empty role is valid. |
| `items` | Ordered requirement records. An empty list is valid. |
| `kind` | `skill`, `overall_experience`, `skill_experience`, `activity`, `capability`, or `activity_experience`. |
| `skill` | Skill label for skill items. Known aliases resolve to the existing canonical labels. |
| `subject` | Case-folded, whitespace-normalized label required for the three professional kinds. Legacy kinds omit it. |
| `minimum_months` | Nonnegative integer duration for experience criteria. Presence criteria have no duration. |
| `minimum_years` | Whole-year compatibility field. A duration such as 18 months has no whole-year value. |
| `priority` | `mandatory`, `optional`, `not_required`, or `clarification`. |
| `source` | Provenance of the item: `job_description`, `refinement`, or `structured`. |
| `explicit_priority` | Whether an explicit cue or a structured caller assigned the priority. |
| `span` | Optional zero-based, end-exclusive character offsets of the skill mention or duration in its source request. Offsets refer to the source before redaction. |
| `alternatives` | Normalized skill labels that belong to the same unresolved alternative group. |
| `alternative_priority` | Optional group-level priority for a fully represented flat `or` group. The members remain individual evidence references and the group is one criterion. |

Each item derives a normalized identifier from its kind and normalized skill,
for example `skill:react` or `skill_experience:react`. The overall experience
identifier is `overall_experience`. Duplicate records collapse in input order.
Different source phrases remain available for review and a skill counts once
toward the score. Explicit skill priorities take precedence over unqualified
duplicates. Contradictory explicit priorities and competing duration thresholds
remain visible and stay outside the active checks until clarified. An explicit
refinement can replace a prior decision. A bare mention during refinement keeps
the previous skill priority.

Professional criteria derive IDs from their kind and subject, such as
`activity_experience:building java services`. The original phrase, source,
priority and optional span remain available. A structured caller can supply
`Requirement("activity_experience", "mandatory", "Five years building Java services",
subject="building Java services", minimum_months=60)` in the shared contract.
Free-form extraction still uses the existing technology and duration grammar.
Callers supply professional interpretations explicitly once scope is resolved.

An ambiguous criterion requires clarification before enforcement. A clear
criterion outside the professional evidence vocabulary remains active with a
derived assessment limitation. Candidate assessment reports it as
`unassessable` and respects the specified mandatory or optional priority.

## Extraction rules

- The [alias registry](../skill_mentions.py) matches supported identifiers
  case-insensitively at token boundaries. Longer overlapping spans win.
  For example, `Node.js` does not also yield JavaScript and `React Native`
  has its own identifier. `Postgres` and `PostgreSQL` share an identifier.
  Punctuation in C++, C#, .NET and ASP.NET is part of the match.
- Sentence boundaries and clause separators constrain qualifiers. Leading
  cues can carry across a coordinated list, and trailing cues apply to the
  preceding list. Competing cues with unclear scope are surfaced for
  clarification. `AWS is not required` records a non-requirement. `AWS
  optional` records a positive preference. Exclusionary wording stays open
  for clarification and creates no candidate filter.
- Conjunctions retain separate named skills. `React or Angular` retains
  both names in a flat alternative group. A phrase such as `React or
  a similar framework` preserves the wording with an unidentified
  alternative. Only a fully resolved group receives a group priority.
- Durations normalize to whole months. `5 years overall, including 2 years
  of React` records 60 months overall and 24 months for React. Explicit
  durations can cover coordinated skills, and independent durations retain
  their own scope. Unclear attachment, such as `Experience with Python and
  SQL, 3 years preferred`, requires clarification. Conflicting thresholds
  for the same criterion stay unresolved. The scoring policy compares whole
  calendar months.

## Entry points and scope

The CLI and evaluator still accept a text job description. The matcher converts
that text to the shared schema. Agent turns retain the same model as a versioned,
redacted session payload. The agent renders text for retrieval and hands the
validated requirements directly to the matcher. Existing notebook consumers
can use `extract_job_requirements` for the legacy summary fields.

For example, `React required. AWS preferred.` checks React for mandatory
evidence and AWS may contribute to optional alignment. `Python or Java
required` checks one alternative criterion. The
[scoring policy](scoring-policy.md) applies dispositions to candidate evidence
and reports unknown duration independently of the score. Requirements
extraction uses a finite catalog and local phrase rules.
Unqualified recognized skills retain the legacy mandatory default. Ordinary
words such as `Go` can still resemble skill mentions. Multisentence
references, implied qualifications, deeply nested alternatives, and
fractional or non-year/month source units fall outside the supported grammar.
