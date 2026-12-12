# M6 evaluation methodology

## Existing evidence

The original golden set has six synthetic jobs with expected candidate names. The compatibility evaluator reports binary relevance over the combined and supported outputs and measures end-to-end latency at retrieval depth 50. It has no independent mandatory or passage judgments. The archived baseline files preserve the original output and environment. [Original evaluation report](evaluation-report.md)

M3F separates 12 new corpus queries with partial positive relevance labels from 48 controlled fixtures with source-linked criterion and group expectations. A small controlled subset has grades. Its evaluator preserves ranking views, deterministic reruns, and per-case failure causes. `scripts/m3_metrics.py` already supplies counted measures, ranking metrics, and an aggregator. M3G adds corrective fixtures, M3G.1 retains owner-clarified Java and ML contracts and scoped assessments, and M5C expands C11 diagnostics to compare discovery, qualifying excerpts, and independent supported and combined recall under fixed depths. M5A and M5B provide measurement boundaries and exact encoder reuse parity. The original recall and hit calculations, the M3 helpers, and the M5 experiments overlap but use different units and denominators. M6 reuses the existing counted-measure and pooling helpers and keeps the older evaluator semantics and evidence intact. [M3F evaluation](m3f-evaluation.md) · [M3G corrections](m3g-correctness-review.md) · [Scoped assessment](m3g1-scoped-assessment.md) · [M5 measurements](retrieval-performance.md)

Existing conversation unit suites cover routing, ranking explanations, interview plans, clarification, and transactional state, with expensive resources or providers mocked at their boundaries. CI runs both agent modes, lint, syntax, dependency checks, security scans, and archived evidence checks. Existing evaluation tests provide synthetic replay and frozen-calculation checks. M6A adds a unified result contract and a panel spanning passage, ranking, eligibility, and conversation. Production behavior and historical artifacts stay unchanged. [Engineering checks](engineering-checks.md)

## Frozen M6 extension

| Cohort | Development | Held out | Total |
| --- | ---: | ---: | ---: |
| Passage and retrieval | 12 | 8 | 20 |
| Graded ranking and eligibility | 10 | 6 | 16 |
| Conversation | 8 | 4 | 12 |
| Total | 30 | 18 | 48 |

The extension includes 58 isolated fictional fixture documents. Matching scenarios freeze the query, criterion IDs, priority, optional duration thresholds, document grades, criterion dispositions, and 1-based placements of fixture passages in the ranked chunk stream. Additional stream positions can be left sparse in an offline analysis. For an M6B runner that calls the matcher with injected retrieval, fill intervening positions deterministically with unique irrelevant fixture chunks. Derive filler identity from scenario ID and absolute rank, keep it outside the labeled candidate IDs, and document its grade-0 display and source treatment in the adapter. This keeps boundary scenarios at ranks 40, 41, 80, and 81 comparable. Full-source labels remain the same even when a qualifying source is outside the retrieved subset. The unsupported-evidence error metric separately conditions on that source reaching assessment. Conversation scenarios freeze named sessions, action sequence, expected checks and fixtures for successful, empty, and unavailable retrieval. The adapter should use the real agent and synthetic matcher boundary for conversation, record observable checks, and avoid reconstructing outcomes from the labels. [Scenarios](../evaluation_data/m6_scenarios.json) · [Fixtures](../evaluation_data/synthetic/m6_fixtures.json) · [Labeling guide](evaluation-labeling-guide.md)

Group related variants into families before assigning partitions. Within each layer, sort family names by SHA-256 of UTF-8 `itm-m6-v1:<family>`, using the family as a secondary key. Allocate the first ceiling of one third of the families to held out, then place every member of a family in its assigned split. The loader rejects duplicate IDs and duplicate normalized fixture inputs, incompatible family assignments, cross-partition fixture reuse, and malformed or inconsistent labels. Exact duplicate detection cannot prove semantic independence.

Dataset `m6-1.0.0` and schema version 1 use SHA-256 over UTF-8 files with LF line endings. The split hash uses compact UTF-8 JSON of sorted pairs of scenario ID and partition. The separate manifest pins the scenario, fixture, and split hashes. The fixtures and assignments were frozen before running the M6A smoke, and held-out matcher outcomes remain unevaluated. M6A neither embeds these fixtures nor adds them to the active corpus. [Hash manifest](../evaluation_data/m6_manifest.json)

## Measures and denominators

Every measure emits `numerator`, `denominator`, and `value`. An undefined measure has denominator zero and a null value. Macro results average defined case values and count excluded cases. Eligibility and conversation also preserve pooled numerators and denominators for their applicable decisions.

| Measure | Denominator and convention |
| --- | --- |
| Document and Passage Recall@K | Known grade-2/3 documents or passages in the first K unique results divided by all known grade-2/3 targets in the case. Report partial-label recall as coverage of known targets. |
| Candidate discovery coverage | Relevant document IDs found in the initial discovery pool divided by all known relevant document IDs. This remains separate from final candidate ranking. |
| Qualifying evidence coverage | Unique passages linked by supported judgments that reached assessment divided by all such cited passages in the case. A retrieved passage can be relevant to a denial and contribute to Passage Recall without serving as a qualifying positive. |
| Precision@K | Relevant IDs divided by the actual unique prefix length, for passages or ranked candidates. An empty prefix or one containing an unjudged ID makes precision undefined. |
| Ranking Recall@K, Hit@K, reciprocal rank | Recall uses known relevant targets. Hit uses one case-level trial, and reciprocal rank uses the first relevant ID across the full returned view. A miss counts as zero when a known target exists. Unjudged ranks still occupy rank positions. MRR is the macro average of per-case reciprocal rank. |
| nDCG@K | `(2^grade − 1) / log2(rank + 1)` summed through K and divided by the ideal sum over the labeled candidate grades. Require complete grades for the judgment set and returned prefix, and positive ideal gain. Grade 1 can yield nDCG for a case with no binary positives. |
| False mandatory support | Mandatory judgments erroneously marked supported divided by all known non-supported mandatory judgments on assessed, labeled documents. |
| False unsupported assessment | Mandatory criteria with positive evidence erroneously deemed unsupported divided by known supported mandatory judgments on assessed documents whose required cited passages all reached assessment. Count a missing criterion on an assessed document as wrong. |
| Supported-group contamination | Labeled documents incorrectly assigned to the supported group divided by labeled documents that the application assigned there. Report assessment coverage alongside these rates. |
| Criterion and clarification accuracy | Exact dispositions over assessed, labeled mandatory or optional criteria. The uncertainty and contradiction metrics use their respective labeled subsets, and attribution uses explicitly annotated observations. Clarification is an exact set check over unresolved criterion IDs. Deliberately unknown judgments are excluded. |
| Conversation checks | Correct applicable turns divided by turns with a judgment for intent, selection, requirement update, grounded explanation, interview topics, state preservation, or outcome. Mandatory question coverage counts distinct judged criterion-turn pairs. Multi-turn success requires every judged check and the full expected turn sequence. |

Deduplicate by stable identity before truncation, keeping first occurrence. Keep the supplied ranking order, including ties resolved by the originating system, and give distinct IDs separate positions. Report empty observed output as a miss when a target exists. Keep an unavailable observation separate from a valid empty output. No-binary-relevance jobs exclude recall, hit, and reciprocal rank and appear in a separate case count. Precision remains measurable on their nonempty fully judged results. Review, supported, and combined ranking metrics are separate; a relevant document outside a group's labeled population has zero gain within that group. A clarification-only case uses only the clarification-preview ranking view. Eligibility errors and ranking shortfalls have separate failure classes. A ranking shortfall versus the labeled ideal is a diagnostic and needs a paired baseline before it is called a regression.

## Execution and proposed gates

```powershell
python -B -m scripts.evaluate_m6 validate
python -B -m scripts.evaluate_m6 smoke
python -B -m unittest discover -s tests -p 'test_evaluation*.py'
```

`validate` checks the frozen data, integrity and partition counts. `smoke` emits a versioned JSON result using idealized, label-derived observations for development cases only. It checks deterministic wiring and exercises no matcher, model, or index. Unit tests score hand-calculated rankings, invalid records, missing assessments, task failures, and independently seeded false support, contamination, and ranking and retrieval errors. A report contains commit and dirty state, Python and installed distribution versions, reference settings, dataset and split hashes, execution metadata, case observations and failure classes, nullable timing, metric denominators, and macro aggregates. The report adapter can supply the actual scoring/retrieval settings, corpus and generation identity, and model name and revision in `execution`. Those model, generation, and run-specific policy fields are null for the oracle smoke.

For M6B, review these proposed gates before running comparative application observations:

- Preserve the existing frozen false mandatory support and supported-group contamination control results, including their sample sizes.
- Require dataset validation, repeatable fixture results, and detection of seeded regressions. Preserve the mandatory privacy, filesystem authorization, and resource limit checks in both execution modes.
- Compare retrieval, evidence correctness, conversation, and ranking separately under fixed inputs. Report regressions, case counts, coverage gaps, and unavailable measurements by layer. Evaluate the held-out partition under a single frozen protocol after development.
- Record the baseline, source, index, model revision, variants, and matched measurement boundaries before evaluating latency targets. Request independent judgment review and explicit owner approval before changing ADR-012's proposed status.

This controlled panel has sparse synthetic passages and intentionally placed retrieval results. A perfect oracle report only exercises schema and calculation plumbing. The panel supplies no independent real-world performance or hiring evidence. [Engineering decisions](engineering-decisions.md)

## M6B application evaluation

The controlled adapter materializes the synthetic text in temporary directories and injects ranked rows at the existing retrieval boundary. Sparse positions use unique neutral passages from a grade-zero synthetic padding document. Matching, claim and duration assessment, scoring, grouping, and ranking all run through application code. A reference date of 12 December 2026 holds time-sensitive fixture judgments constant. The adapter captures the ranked stream, initial and supplemental assessment inputs, full candidate pool, returned views, and citation ownership. The controlled fixture timings include local instrumentation and do not measure encoder or FAISS performance.

The conversation adapter invokes the real `MatchingAgent` with new named session states, runs LangGraph and deterministic fallback, and injects controlled empty and unavailable retrieval at existing boundaries. It observes candidate resolution before formatting and verifies that explanation citations appear in the rendered response. Required source links and state invariants are checked as subsets of observed links or behaviors. Interview focus compares topic sets. The protocol fixes the adapter version, source and dataset hashes, denominator rules, scoring and retrieval settings, runtime, and expected live model and generation before held-out collection. [Frozen M6B protocol](evidence/m6b-protocol.json)

```powershell
python -B -m scripts.evaluate_m6b development
python -B -m scripts.evaluate_m6b freeze
python -B -m scripts.evaluate_m6b held-out
python -B -m scripts.evaluate_m6b regression
```

The commands create new JSON files and refuse to overwrite evidence. For a separate replay on the same source, dataset, and environment, pass an unused output path with `--output` for the command being repeated. The published development and protocol files remain the prerequisites for the held-out and final regression commands. The two development runs produced the same observation digest with timing excluded. The held-out partition ran once with the frozen protocol, exercising both conversation modes.

### Observed results

The table gives macro case means for retrieval and ranking, with the number of defined cases in parentheses. Eligibility and conversation rates use pooled applicable judgments. The reports retain each layer's full counts and null results. [Development observations](evidence/m6b-development.json) · [Held-out observations](evidence/m6b-held-out.json)

| Metric | Development | Held out |
| --- | ---: | ---: |
| Document Recall@10, first unique documents in retrieved stream | 84.21% (19) | 100.00% (14) |
| Passage Recall@10 | 53.51% (19) | 75.00% (14) |
| Passage Recall@40 | 53.51% (19) | 82.14% (14) |
| Passage Recall@80 | 76.32% (19) | 100.00% (14) |
| Passage Precision@10 | 38.95% (19) | 47.38% (14) |
| Initial candidate discovery | 78.95% (19) | 92.86% (14) |
| Qualifying evidence reached assessment | 62.12% (11) | 83.33% (9) |
| Combined Recall@10 | 82.35% (17) | 92.86% (14) |
| Combined nDCG@10 | 79.25% (19) | 84.33% (14) |
| Supported Recall@10 | 54.55% (11) | 88.89% (9) |
| Supported nDCG@10 | 54.55% (11) | 83.82% (9) |
| False mandatory support | 0/10 | 0/10 |
| False unsupported with all cited evidence available | 0/9 | 0/9 |
| Supported-group contamination | 0/6 | 0/10 |
| Mandatory criterion accuracy | 18/23 | 19/20 |
| Optional criterion accuracy | 2/2 | undefined (0) |
| Uncertainty accuracy | 9/10 | 6/7 |
| Contradiction and conflict accuracy | 1/1 | 2/2 |
| Explicit attribution accuracy | 1/3 | 2/2 |
| Clarification set accuracy, matcher cases | 18/22 | 14/14 |
| Conversation intent | 21/21 | 11/11 |
| Conversation state preservation | 2/2 | 4/4 |
| Full multi-turn success | 8/8 | 3/4 |

Document recall uses first occurrences in the returned stream. Initial discovery requires an assessed candidate from the depth-40 prefix. For example, the first-tail-rank case retrieved the rank-41 PostgreSQL passage and left its document undiscovered for assessment. Rank 80 was available for one-gap recovery; rank 81 stayed outside the lookahead. The two-gap fixture stayed in review. These are documented bounds. Padding passages can change rank competition, so the controlled proportions describe fixture behavior under the injected stream.

Development identified free-text interpretation gaps for the explicitly scoped Java activity-duration contract and two mandatory capabilities outside the public parser vocabulary. Those cases exercised the raw text interface; the application's existing structured contract is a distinct path. Third-party attribution remained uncertain in the similar-work-history fixture. Held-out technical review of a React product yielded `uncertain` where the frozen judgment says `not_found`. The candidate stayed in evidence review. Keep that distinction for human label review. No partition had false mandatory support, supported-group contamination, cross-document citation ownership failure, or an exceeded expansion bound.

Both execution modes agreed on all 12 conversation scenarios and preserved every judged active or isolated session. The held-out `conversation-clarification-state-resolve-scope` case left a preferred duration proposal pending after “Change to 36 months of overall experience.” The request resolved the scope in its wording, but the bare duration refinement inherited the old `clarification` priority. The earlier active search remained intact. Recommend retaining ADR-012's proposed status until the owner reviews this unresolved end-to-end clarification defect. A focused M6C correction would address the shared requirements refinement contract: preserve a recoverable explicit preference when a scope-only follow-up removes the ambiguity, and continue asking for clarification where the priority is genuinely unresolved. The frozen judgment and application source were preserved during M6B. [Structured requirements](requirements-contract.md) · [Conversation contract](conversation.md)

### Regression gates and actual encoder replay

Ordinary CI discovers the M6 gate tests in both modes. The lightweight gates check dataset and fixture integrity, metric legality, deterministic observations, frozen false support and contamination, new decisions on the evaluated development controls, cross-document citation ownership, resource bounds, and session preservation. Existing privacy, filesystem, and input-limit tests remain mandatory. The separate release verifier checks both partitions, their shared frozen protocol, and the offline historical replay. Seeded false support, contamination, cross-document citation, invalid denominators, excess supplements, and lost session state fail their hard gates. A missing qualifying passage and reordered ranking trigger separate quality-regression diagnostics.

The archived-control replay covered 48 scenarios. It reproduced 0 false mandatory support out of 41 and 0 contamination out of 44 supported assignments, matched all five frozen clarification cases, and preserved identity and ordering under reversed fixture input. The separate offline replay used the unchanged active FAISS generation and its cached encoder through normal retrieval. All six raw historical jobs matched the M5C per-job combined and supported Recall@10 at depth 40. The means were 72.22% combined and 9.72% supported. C11 moved from uncertain to supported, cited the rank-51 passage at supported rank 3, and retained its original semantic score and discovery pool. One encoder construction served eight queries, including both C11 variants. The index bytes were verified before and after. [Regression and live replay evidence](evidence/m6b-regression-gates.json)

These gates establish local synthetic correctness and repeatability under the stated boundaries. The rates reflect small, machine-authored samples and have no independent human validation. The historical positives support comparisons on six jobs. They cannot establish broader relevance, hiring accuracy, or a latency target.

## M6C post-discovery regression verification

The original held-out record remains the record of the initial run. The shared refinement contract now recovers an explicit mandatory or optional cue from saved wording when the user supplies an explicit overall duration scope. It carries forward the corrected duration and refinement provenance and preserves unrelated requirements. If the saved priority remains unresolved, the existing pending flow asks for confirmation and retains the last successful search.

Development remained at 8/8 multi-turn tasks. The original held-out run passed 3/4. Replaying those cases after discovery passed 4/4, with only the known clarification case changing. “Change to 36 months of overall experience” now commits the optional duration and clears pending state in both modes. A separate machine-authored variant with a mandatory 24-month total also passed in both modes. Failure and retry tests confirm that the previous active result remains available until a corrected search succeeds. Both partitions reproduced their post-correction observations with timing excluded. [Post-discovery evidence](evidence/m6c-post-correction.json)

The M6 hard gates, existing frozen eligibility and clarification controls, cached-encoder historical relevance, and C11 source recovery all passed. Eligibility and retrieval metrics were unchanged across the frozen M6 cases. ADR-012 is accepted within the synthetic portfolio scope under Policy 2.0. The correction replay measures a known regression and the synthetic judgments remain unreviewed by independent annotators. [Engineering decisions](engineering-decisions.md#adr-012--assess-evidence-before-scoring-requirement-alignment)
