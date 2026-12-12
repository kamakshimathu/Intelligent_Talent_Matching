# Candidate aggregation and ranking

The matcher applies [Policy 2.0](scoring-policy.md) once per candidate to the
complete pool represented in the retrieved FAISS chunks. It groups and ranks
the resulting assessments before applying output limits. The agent, CLI,
Streamlit report and evaluator use this ordering. All decisions about hiring
remain with a human reviewer.

## Identity and evidence

The matching unit is one indexed resume document. The FAISS and SQLite backend
validates document IDs as SHA-256 hashes of corpus-relative source references.
The matcher reuses that value as `candidate_id`. For a legacy row without a
verified document ID, it hashes the complete supplied source reference and
leaves `document_id` null. A mismatched document ID cannot link distinct source
references. Source labels may share names or basenames. They remain separate
candidates, and the system has no person-level relationship across documents.
Renaming or moving a document to a different corpus-relative reference changes
its identifier.

Identical chunk IDs and identical section/text pairs are considered once within
each document. The highest-relevance occurrence is retained. Stable chunk
metadata and text resolve ties for evidence selection. The existing candidate
evidence and semantic scoring deduplication also handle their respective
normalized repetitions. Public rows expose opaque IDs, a minimized source
label, and bounded, redacted evidence. Raw source paths remain internal.

## Result contract

`ranking.schema_version` is `1`. `ranking.status` distinguishes `ranked`,
`clarification_required`, `empty`, and `unavailable` results. A job request
without any usable criteria returns a clarification state before retrieval.
When some criteria are usable, the `clarification` group can carry provisional
observations with null scores until the requirements are clarified.

| Group | Meaning |
| --- | --- |
| `supported` | Policy 2.0 found support for every applicable mandatory criterion. The compatibility `eligible` flag follows this assessment. |
| `evidence_review` | One or more mandatory criteria require review. The row retains the assessment, reasons, and source evidence, including missing, uncertain, contradictory, conflicting, and below-threshold evidence. |
| `clarification` | Requirements need clarification before a candidate can be classified in either mandatory group. |

Optional gaps do not change mandatory group membership. Within each group,
higher **unrounded** scores come first, followed by rows with unavailable
scores. Exact score ties and ties among unavailable scores use the ascending
candidate ID. A displayed zero can be a legitimate score. `group_rank` starts
at one within each group. `rank` follows the returned groups in the table's
order and is the ordinal used by the report and candidate tools.

`top_k_candidates` defaults to 10 and caps each group after ranking. A
resolved request can return up to 20 distinct rows at the default across the
two groups, bounded by the number of retrieved candidates and the existing
retrieval cap. A request in clarification returns at most 10 preview rows at
the default. The legacy `top_matches` and agent `candidate_shortlist` remain
limited to `top_k_candidates` and take the first rows in supported, review,
then clarification order. The flat view repeats rows from the grouped result
for compatibility. Consumers that need complete returned review results
should read `ranking.groups.evidence_review`. The result reports requested
retrieval depth, actual chunks retrieved, candidates assessed, and total,
returned, and truncated values per group. Existing retrieval defaults and
request validation are unchanged.

## Controlled reproduction

For `React required. AWS optional.`, two candidates scored **81.25**. The
first used React and had retrieval relevance 1.0. The second used both skills
and had relevance 0.0. Before M3E the matcher returned the first discovered
candidate at top-1, so the agent could choose the second based on optional
coverage only when both reached its intermediate shortlist. Reversing the
input could also reverse the matcher result. Policy 2.0 ranking now returns
the candidate with the lower stable ID in either input order. A separate
fixture confirms a higher-scoring candidate with 59 reported months against
a 60-month mandatory threshold remains in evidence review when a supported
candidate has a lower score.

## Evaluation

The existing hit and recall fields use the combined compatibility list. Each
job retains the same expected-candidate denominator and all jobs remain in
the aggregate. These fields measure agreement with the historical name-based
fixtures in the combined returned view. They do not establish mandatory
support. The `supported_` metrics use only the supported group, and
`ranked_groups` records the separate ordered results with IDs. Existing
expected labels remain name-based, so duplicate display names would require
identity-aware expectations in the expanded M3F evaluation.

Coverage is limited to candidates represented in the retrieved chunks. A
document outside that pool, or a qualifying statement in an unretrieved
chunk, cannot affect the result. The expanded evaluation and acceptance of
the proposed Policy 2.0 weights remain M3F work.
