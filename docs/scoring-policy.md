# Evidence-based matching policy 2.0

The matcher owns the score and mandatory evidence review. The agent carries
the same structured result into its shortlist and existing Streamlit report.
The evaluator records the policy version, scored candidate count, and any
clarification alongside its existing metrics. The score is a heuristic measure
of requirement alignment with the cited evidence. It has no statistical
calibration as a hiring probability. Hiring authority remains with reviewers.

## Previous formula

The legacy score rounded `0.50 × semantic + 0.35 × skills + 0.15 × experience`
to an integer. Semantic was `100 × (0.7 × best relevance + 0.3 × mean of best
three chunks)`. Repeated chunks could enter the average. Skills were the
percentage of extracted aliases found in resume text or metadata, with a
default of 50 for an empty skill list. Required and optional aliases shared
that denominator. Overall experience used the maximum indexed years divided
by the minimum, capped at 100%, and received full credit when no minimum was
specified. Missing years started at zero. The agent separately reconstructed
mandatory skill and overall experience checks from matcher fields and prose.

## Policy 2.0 components

| Component | Default weight | Component score |
| --- | ---: | --- |
| Mandatory alignment | 50% | Mean confirmed credit across active mandatory skill, alternative-group, activity and capability presence criteria |
| Optional alignment | 15% | Mean confirmed credit across active optional skill, alternative-group, activity and capability presence criteria |
| Experience alignment | 20% | Mean of the active overall, skill-specific and activity-specific threshold alignment ratios |
| Semantic relevance | 15% | `0.7 × best + 0.3 × mean of up to three distinct chunks` |

Component scores are on a 0–100 scale. A component with no applicable
criterion has a `null` component score and zero effective weight. Remaining
weights are divided by the sum of their configured weights. A present but
unsupported criterion stays in its component denominator. Weighted
contributions add to the overall score. The matcher retains full precision
for sorting and output, and the agent rounds to one decimal for display.
Weights must be finite fractions from zero to one and total one. When
applicable weights total zero, the score is `null` and mandatory evidence
review still runs. An empty or materially ambiguous requirements contract
returns clarification and withholds the score. Where resolved criteria are
also present, their individual assessments remain visible for review.
`unresolved_requirements` distinguishes ambiguous criteria from insufficient
job requirements and carries the normalized identifier where one exists.

The existing squared L2 retrieval transform `1 / (1 + distance)` remains in
the backend. Semantic scoring keeps the best occurrence by chunk ID and by
case-folded, whitespace-normalized chunk text within a candidate, then uses
at most three distinct chunks. Paraphrases and partial overlaps may remain.
Semantic relevance has no role in confirming a requirement.

## Requirement review

Each active criterion records a status, scope, confirmed credit, and links to
the associated [source-linked evidence](candidate-evidence.md) via its
normalized IDs. Direct practical or professional use supports a general
skill criterion. A commercial criterion needs explicitly commercial evidence.
A professional criterion needs professional or commercial use, and the
current evidence model cannot establish proficiency. Education, skills lists,
team exposure and learning can explain an `uncertain` assessment. `not_found`
describes the inspected evidence coverage. `contradicted` requires a denial
covering the criterion. Positive and negative evidence in overlapping scopes
is `conflicting` and requires review. Optional gaps never change mandatory
review. Ambiguous requirements are listed for clarification before enforcement.

A clear but `unassessable` criterion earns zero confirmed credit and stays in
its component denominator. A mandatory one sends the candidate to evidence
review while other resolved criteria can still produce a partial score. An
optional one affects alignment and leaves mandatory review unchanged. The
partial score reflects confirmed alignment under incomplete assessment coverage.

An explicitly represented flat `or` group with recognized members and a
consistent priority counts once. One supported member satisfies it. Each
member's status is available in the group assessment. Mixed or nested groups,
unknown members, overlapping groups and duration alternatives that the schema
cannot resolve require clarification. Older version 2 sessions with only the
unresolved member list can still load and retain their ambiguity.

## Duration policy

- Independent overall and skill-specific thresholds use
  `min(supported_months / required_months, 1)`. Exact attributable self-reports
  can count, with provenance and scope retained. An exact report below the
  minimum is `insufficient` evidence for that threshold. An explicit zero
  minimum imposes no duration floor.
- Month-precise employment windows contribute unique observed calendar months
  to overall duration. Coverage below the threshold can earn partial credit
  but remains `uncertain`, since the retrieved history may be incomplete.
  Observed coverage yields no estimate of workload or full-time equivalence.
- Approximate claims, qualified minima or maxima, year-only envelopes, and
  skill-associated role windows remain review evidence and earn no confirmed
  duration credit by themselves. Unknown months remain `null`. Conflicting
  claims, including a dated overall count that exceeds a reported career total,
  require review. Overall months never transfer to individual skills.
- A positive skill-duration requirement subsumes the implied presence
  requirement for the same skill, priority, and covered scope. This assigns
  the duration deficit to the experience component once.
- Activity-specific thresholds use exact self-reports attributable to the
  supported activity. Approximate claims and deduplicated role-window upper
  bounds earn no confirmed credit on their own. A positive activity-duration
  threshold also subsumes presence for the same activity and priority. A
  separately specified technology criterion remains independent.

The compatibility `eligible` flag denotes supported mandatory evidence.
`score_assessment` contains the
policy version, configured and effective weights, component scores and
contributions, criterion assessments, and aggregate review state.
`candidate_evidence` retains the bounded citations. The [shared ranking
contract](candidate-ranking.md) orders the authoritative result before
truncation and returns a separate mandatory evidence-review group.

## Controlled examples

With all four components applicable, component scores of 100 mandatory, 0
optional, 50 experience and 80 semantic contribute 50, 0, 10, and 12 points,
for **72**. A supported mandatory skill and semantic relevance of 0.80 with
no optional or duration criteria yields `(50 + 12) / 0.65 = 95.38`.

| Synthetic fixture | Legacy score | Policy 2.0 |
| --- | ---: | --- |
| AWS required, commercial AWS denied, relevance 0.90 | 95 | 20.77, mandatory scope needs review |
| JavaScript required, only Node.js used, relevance 0.80 | 90 | 18.46, JavaScript evidence absent from retrieved chunks |
| Python required, 36 months overall required, 24 months reported, relevance 0.80 | 85 | 88.63, reported duration below threshold |
| React or Angular, Angular used, relevance 0.80 | 72 | 95.38, group supported |
| Python required, repeated high-relevance chunk | 92 without the duplicate and 94 with it | 96.25 in both cases |

These controlled examples test the calculation. The expanded evaluation is
assigned to M3F. Coverage is limited to retrieved text, the shared technology
catalog, and the deterministic context and date grammar. The default weights
and treatment of explicit self-reports remain proposed pending evaluation and
owner acceptance.
