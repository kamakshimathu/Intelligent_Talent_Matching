# Candidate evidence assessment

The matcher assesses retrieved resume chunks for each candidate using
the [shared requirements contract](requirements-contract.md) and the same
span-aware skill vocabulary as requirements extraction. The matcher adds
`candidate_evidence` to each result and the agent carries that field into its
shortlist. The [scoring policy](scoring-policy.md) interprets these observations
for mandatory evidence review and matching scores. Human reviewers retain final
hiring authority.

## Contract

| Field | Meaning |
| --- | --- |
| `reference_date` | ISO calendar date used for interpreting ongoing roles. Deterministic callers can pass `reference_date` to `assess_candidate_evidence`; ordinary matching uses the current local date. |
| `overall_experience` | Duration assessment for observations attributable to employment or an overall self-report. |
| `requirements` | One row per displayed normalized requirement ID, for example `skill:python`, `skill_experience:python`, or `overall_experience`. Rows include skill observations, duration and any limitations. |
| `limitations` | Coverage, interpretation and presentation limits. |

`supported` indicates a direct usage observation or an attributable duration
claim or observation. `contradicted` identifies an explicit denial in the cited
context. `uncertain` covers limited evidence, conflicting statements, unclear
dates or qualified durations. `not_found` means relevant evidence was
absent from the inspected chunks. A skill-duration row exposes `skill_status`
separately so that direct usage evidence can coexist with unknown duration.
Status describes what the source supports. The scoring policy compares thresholds.
An `unassessable` row identifies a clear criterion for which no evidence rule is
implemented. It carries a limitation even when there are no matching citations.
When direct evidence conflicts with a denial or an incompatible duration claim,
the evidence retains both observations and the scoring disposition is `conflicting`.

Skill categories are `professional`, `practical`, `self_reported_skill`,
`education_or_training`, `learning`, `indirect`, `negated` and `ambiguous`.
Professional and practical usage can support a claim when the wording links the
candidate to the skill. Lists, coursework, certification, learning and team
exposure are limited evidence. Strength labels are `direct`, `limited` and
`uncertain`. They describe the clarity and attribution of the text, with no
statistical calibration. Positive and negated observations can coexist, with
their source context retained for review.

## Citation and coverage

Each citation uses the stable document and chunk IDs supplied by the FAISS and
SQLite backend, the indexed section name, and half-open character offsets in
the original chunk. Skill spans pinpoint the alias. Duration spans point to
the claim, date range or unresolved date line. IDs are `null` for inputs
without a valid backend identifier. Excerpts are redacted before clipping to
300 characters. A redacted excerpt can differ in length from the original
span. Header text and filesystem paths are excluded from the citation fields.

Identical chunk content within a document and section is considered once.
Equivalent aliases and clauses repeated by chunk overlap collapse to one
observation per skill and context. Repeated claims or role spans do not
increase duration. The assessment keeps at most 64 requirement rows and six
citations per observation type in each row, reserving room for conflicting
skill statuses. Duration totals use the deduplicated observations before
citation truncation. Partial or paraphrased repetitions may remain visible.
Citation counts do not strengthen a status. Evidence covers only retrieved
chunks and the shared skill vocabulary. A relevant role heading or another
part of the resume may be missing.

## Duration

- Self-reported amounts are in whole months with the citation and reported
  precision. Approximate amounts, minimums and maximums stay qualified. Distinct
  amounts are retained for review rather than collapsed to the largest claim.
- Supported employment date ranges are interpreted within the experience
  section. Month-labeled ranges count covered calendar months, including both
  endpoint months for ended roles. Ongoing roles count through the last
  completed month at the reference date. Reversed, invalid, future or unclear
  dates do not add duration.
- Overlapping windows are merged before counting unique months. Gaps are
  omitted. Year-only endpoints contribute a possible calendar envelope without
  extending the month-precision total. Observed dates can come from an
  incomplete employment history and supply no full-time equivalent measure.
- Skill duration requires an explicitly attributable claim or a skill usage
  observation within a recognizable dated work entry. A same-chunk role
  association cites both the dates and the usage. The union of associated role
  windows is a potential upper bound for those roles. Continuous skill use,
  workload and experience beyond the retrieved evidence remain unknown.
- Unavailable durations are `null`. A generic career total stays separate
  from skill tenure. `reported_months` and `dated_months` remain separate even
  when both are available.

## Professional activities and capabilities

- Initial activity rules cover building Java services and taking machine learning
  models to production. They require attributable action and professional context.
  A skill list, title, career total, training, academic project, experimental work
  or team involvement alone supplies no direct support. Explicit scoped denials
  and competing direct observations remain source-linked for review.
- Activity duration requires a claim directly attached to the supported action.
  Exact self-reports and approximate estimates retain their stated precision.
  A dated role with attributable activity can supply a deduplicated upper bound
  for the observed roles. Continuous activity and independently verified tenure
  remain unknown. Unknown duration is `null`; an upper bound has a separate field.
- Reliable API design requires attributable work on APIs or endpoints with a
  connected reliability practice, such as idempotency, request failure handling,
  retries or contract validation. A generic REST mention or a retry mechanism
  unrelated to the API supplies no direct evidence. A positive observation
  describes a claimed practice. Actual system reliability requires separate
  verification.

| Synthetic evidence | Assessment |
| --- | --- |
| Spent 60 months building Java services. | Direct activity and an exact 60-month self-report. |
| Eight years of experience. Built Java services. | Direct activity with unknown activity duration. |
| Trained PyTorch models in a sandbox. | Production deployment evidence absent. |
| Implemented idempotent HTTP endpoints. | Direct text evidence of a reliability practice. |
| Designed REST APIs. | Reliable API design evidence absent. |

## Controlled examples

| Synthetic evidence | Legacy path | Structured assessment |
| --- | --- | --- |
| Built REST APIs using Node.js | The JavaScript alias `JS` matched the suffix of `Node.js`. | Direct Node.js usage. JavaScript was absent from the inspected chunk. |
| No commercial experience with AWS | An AWS match contributed to scoring and could satisfy the legacy check. | Explicit contradiction scoped to commercial experience. |
| Currently learning Kubernetes | A Kubernetes hit contributed to scoring. | Limited learning evidence. Professional duration remains unknown. |
| Five years of professional experience. Skills include Python. | The legacy path could use career metadata and independently count Python as matched. It had no skill-duration record. | 60 months self-reported overall. Python is self-reported and its duration is unknown. |
| Two one-year roles separated by two years | The earliest-to-latest year heuristic could report four years. It did not model individual or overlapping roles. | 24 observed months for Jan–Dec 2020 and Jan–Dec 2023. For Jan 2020–Dec 2022 and Jan 2021–Dec 2023, the union is 48 months. |
| A repeated highly relevant chunk | A controlled duplicate raised the legacy semantic score from 83.7 to 87.5. | Equivalent observations cite one representative. Calendar coverage stays unchanged. |
| No candidate duration evidence | The legacy internal scorer substitutes zero for missing years. | Unknown duration with a `not_found` status. |

Typical prose is supported by deterministic patterns. Complex negation,
multi-column resumes, date formats outside the recognized grammar, qualifiers
and claims split across chunks may need manual review.
