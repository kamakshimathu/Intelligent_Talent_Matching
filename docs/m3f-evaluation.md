# M3F matching evaluation

**Publication readiness is FAIL.** The controlled evaluation exposed one false mandatory support decision and one missed clarification. The historical rerun also lost expected candidates from the returned shortlist even though FAISS retrieved all 19 expected documents. Keep ADR-012 proposed and retain the current weights while those defects are addressed. The graded subset is too small to distinguish reasonable weighting policies.

## Method and reproducibility

The [frozen dataset](../evaluation_data/m3f_scenarios.json) contains 12 new queries against the existing 36-resume synthetic corpus and 48 controlled evidence scenarios. The six [historical jobs](../evaluation_data/golden_dataset.json) ran separately. Dataset version `m3f-1.0.0` has SHA-256 `f63687d19ccce23cdffef201d156061ba4d065880cfbc05b2342b7c3c04533fb` over UTF-8 LF bytes. The labels were written from the source text and intended requirements before either matcher ran. They are machine-authored and await engineering-owner review. No label was revised after observing a result.

Each label identifies the document by the SHA-256 ID of its corpus-relative source reference, records its supporting text and expected criterion and group decisions, and marks relevance separately. The corpus labels are partial positive judgments based on the complete resume. A hit can therefore be missed when the relevant document or a necessary excerpt falls outside the retrieved chunks. Controlled scenarios specify the input chunks, relevance, and known evidence state. Four controlled scenarios have fully specified graded relevance, based on direct skill or duration support and explicit optional criteria. Historical name labels were mapped to unique IDs in the validated index catalog while retaining the original expected sets.

From the repository root, use the existing Python 3.11 runtime environment with the active synthetic FAISS generation and exact cached model revision:

```powershell
python -B -m scripts.evaluate_m3
python -B -m unittest discover -s tests -p test_m3f_evaluation.py
```

The evaluator writes the [machine-readable record](evidence/m3f-evaluation.json). It records the dirty source state and source hashes, evaluation time, runtime versions, and index identity. The read-only run used `IndexFlatL2`, the existing model `sentence-transformers/all-MiniLM-L6-v2` at `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, and generation `564d7aca839f4da8aab73e8211086268`. New corpus queries used 40 chunks. Historical queries used 50 chunks and a 10-candidate limit. Controlled fixtures used their declared limits. The same loaded index and CPU embedder were shared across live queries. Retrieval results were captured before ranking. For each case, M3 was replayed with reversed chunk order to compare scores, assessment and ordering.

The merged M2 matcher at `7ade27829f822c8c595b8f1c12b701a5d97fac56` ran from a temporary source archive in a separate process with the same runtime packages. It received the same frozen chunk payload, including relevance and document identity. It had no path to the active index through the evaluation boundary. Only the original M2 fields and matching output were attributed to that implementation. Separate evidence groups and structured criterion assessments are unavailable there.

## Denominators

| Metric | Numerator and denominator |
| --- | --- |
| Hit Rate@1, @3, @5, @10 | Queries with at least one labeled target in the prefix divided by queries with at least one target. |
| Precision@K | Relevant results divided by actual nonempty prefix length, pooled over fully judged prefixes. An unjudged result makes that prefix inapplicable. |
| Recall@K | Mean of per-query target hits divided by that query's target count. Queries without targets are excluded. The JSON separately records the raw document hits and total target count. |
| MRR | Mean reciprocal position of the first target within the returned list, with zero credit for a miss. The denominator is queries with a target. |
| nDCG@K | Discounted gain using `(2^grade − 1) / log2(rank + 1)`, divided by ideal gain. The mean uses queries with complete grades for their judgments and prefix, and positive ideal gain. |
| Structured requirements | Exact active criterion IDs, priorities, scopes, month floors, and unresolved IDs divided by labeled expanded queries. |
| Mandatory criterion correctness | Correct criterion statuses divided by labeled mandatory criteria on retrieved and assessed documents. A missing criterion on an assessed document is incorrect. |
| False mandatory support | Judged non-supported criteria incorrectly reported as supported divided by all judged non-supported mandatory criteria on assessed documents. |
| Group correctness and contamination | Correct groups divided by assessed, labeled documents. Contamination is incorrectly supported documents divided by assessed, labeled documents placed in the supported group. |
| Review recall | Expected review documents returned in the review group divided by all labeled expected review documents. |
| Clarification and determinism | Correct clarification decisions or exact results after reversing fixed input chunks divided by the queries tested. The five explicitly labeled clarification cases are also reported as an acceptance gate. |
| Latency | Observed wall-clock seconds per call and the mean, median and maximum across comparable calls in each cohort. Model/index initialization is recorded separately. |

A zero denominator yields `null`. For combined ranks the target is the labeled relevant set. For supported ranks it is relevant documents with supported labels, or the original positive targets for the historical comparison. For review ranks it is labeled review documents. The historical hit and recall formulas, label sets, job denominator, and cutoffs are preserved. The controlled M2 eligibility proxy uses its legacy eligibility flag only among labeled review documents that M2 actually returned.

## Results

| Cohort and view | Hit@1 | Hit@3 | Recall@10 | MRR |
| --- | ---: | ---: | ---: | ---: |
| Controlled, M2 combined | 25/36 | 35/36 | 95.83% | 0.8333 |
| Controlled, M3 combined | 36/36 | 36/36 | 98.61% | 1.0000 |
| Controlled, M3 supported | 36/36 | 36/36 | 98.61% | 1.0000 |
| Controlled, M3 evidence review | 36/37 | 36/37 | 97.30% | 0.9730 |
| New corpus queries, M2 combined | 8/12 | 10/12 | 95.83% | 0.7662 |
| New corpus queries, M3 combined | 11/12 | 12/12 | 95.83% | 0.9444 |
| New corpus queries, M3 supported | 11/12 | 11/12 | 87.50% | 0.9167 |
| New corpus queries, M3 evidence review | N/A | N/A | N/A | N/A |

Controlled Precision@10 was **42/82** for M3 combined, **42/44** for supported, and **39/39** for review. Review recall was **39/40** documents. M3 combined nDCG@10 was **0.9566** over four graded queries, compared with **0.7066** in M2. These denominators come from small designed fixtures. Partial corpus review judgments are unavailable. The supported corpus Precision@10 computation applies only to fully judged prefixes, 17 returned documents across the applicable queries, so it cannot characterize the whole set.

| Category | Corpus cases with no observed findings | Controlled cases with no observed findings |
| --- | ---: | ---: |
| Straightforward | 6/6 | 4/4 |
| Priorities | 2/2 | 6/6 |
| Aliases and overlapping technologies | 1/2 | 6/6 |
| Experience | 1/2 | 8/8 |
| Candidate evidence | N/A | 6/8 |
| Alternatives | N/A | 6/6 |
| Clarification | N/A | 4/5 |
| Ranking and identity | N/A | 5/5 |

Controlled requirements were exact on **47/48** cases. Controlled mandatory decisions matched **92/94** judgments and grouping matched **84/86** document judgments. False mandatory support was **1/41** non-supported criterion judgments, and supported contamination was **1/45** supported document assignments. M2's legacy flag marked **27/40** returned, labeled review documents eligible. The legacy flag measures a different decision surface from mandatory criterion correctness. The corpus cohort yielded **40/42** labeled mandatory decisions and **21/23** correct groups. It has no labeled negatives for estimating false mandatory support. All 60 new scenarios produced identical M3 results after reversal, including all five ranking and identity cases.

## Historical six-job comparison

Archived ChromaDB, archived FAISS, and the isolated merged M2 replay each yielded Hit@1 and Hit@3 of **6/6** and Recall@5 and Recall@10 of **100%**. The merged M2 replay reproduced all six archived FAISS top-10 orders. M3 combined returned Hit@1 **3/6**, Hit@3 **4/6**, Recall@5 **47.22%**, and Recall@10 **61.11%**. M3 supported returned Hit@1 and Hit@3 **2/6**, and Recall@5 and Recall@10 **9.72%**. These historical relevance labels do not convey mandatory evidence support.

| Job | M2 → M3 combined leader and score | M3 expected documents at 10 | M3 groups from complete assessed pool |
| --- | --- | ---: | --- |
| Python backend | Isabella 85 → Lena 56.9 | 2/3 | 26 review |
| Java backend | Tom 86 → Oliver, score withheld | 0/3 | 27 clarification |
| Full stack | Oliver 85 → Oliver 94.8 | 4/4 | 1 supported, 27 review |
| Machine learning | Ivan 87 → Oliver, score withheld | 0/3 | 27 clarification |
| DevOps platform | Ben 89 → Ben 58.0 | 3/3 | 24 review |
| Data engineer | Grace 85 → Rachel 93.8 | 3/3 | 1 supported, 27 review |

All **19/19** expected documents were retrieved and assessed. Java and ML wording such as `with 5+ years experience building Java services` left the experience scope unresolved. The combined view then surfaced ID-sorted clarification previews. Six expected documents were outside those previews. Review the intended overall versus skill-specific scope with the owner and test a safe interpretation of common job prose. The Python shortlist lost John at the review cutoff. His retrieved evidence supported Python, while the other required skills and production experience remained uncertain. That loss follows stricter evidence requirements and review ranking. The full stack, DevOps and data engineering jobs retained every expected document in the combined top ten. Their review groups include positive historical labels because the original benchmark never judged mandatory support.

## Failure analysis and publication gates

| Case | Cause and evidence | Recommended follow-up |
| --- | --- | --- |
| C09 | Evidence false negative. [Isabella's resume](../resumes/resume_isabella_romero.txt) explicitly says `Stored metadata in PostgreSQL`. The cited chunk was present, yet PostgreSQL remained uncertain. | Cover direct authorship with data-operation verbs. |
| C11 | Retrieval coverage at the excerpt level. [Emma's resume](../resumes/resume_emma_wilson.txt) supports Python use, but the frozen Python implementation excerpt was absent from the retrieved chunks. Her seven-year claim was retrieved. | Inspect per-requirement chunk coverage while keeping the same retrieval depth for the regression. |
| V06 | **Confirmed false mandatory support.** The controlled text attributes Python work to `other developers` and the candidate's work to documentation. It was scored as supported and placed in the supported group. | Require candidate attribution for a direct-action cue. |
| V07 | Passive negation was missed in `Python was not used`. The result stayed in review as uncertain, so the grouping remained correct. | Cover negations following the skill mention. |
| Q05 | **Missed clarification.** `Either AWS and Terraform or Azure` became mandatory AWS plus `Terraform or Azure`. That changes the grouping logic and permits assessment before intended scope is clear. | Keep mixed conjunctions unresolved until the user specifies the groups. |
| Historical Java and ML | The duration parser withheld scores and the ID-ordered preview omitted six historical positives. | Add owner-reviewed examples for overall duration stated in narrative prose and measure their effect separately from ranking. |
| Historical Python | John fell below the compatibility cutoff after structured evidence review. FAISS retrieval itself did not lose him. | Validate the evidence expectations and review ordering with the owner before using historical relevance as a mandatory matching gate. |

The zero-false-support, uncontaminated-supported-group, and explicit clarification gates failed. Ranking and identity passed **5/5**. The historical losses have an identified mechanism, with the Java and ML interpretation still requiring owner validation. Publication remains blocked by V06 and Q05 even if historical ordering changes are accepted. Add regression gates for actor attribution and preservation of mixed-scope alternatives before repeating this frozen run. Keep ADR-012 proposed. A meaningful holdout with more graded judgments and independently reviewed labels belongs in M6.

The final run spent 21.907 s opening the index and loading the cached model. The six historical M3 calls then averaged 0.121 s with the same loaded model. M2 replay averaged 0.007 s per historical query and excluded retrieval. Archived ChromaDB averaged 2.315 s per job. Archived FAISS averaged 2.553 s on its first pass and 0.256 s on repeat. Different initialization and timing boundaries prevent direct speed comparisons. This run measures functional behavior on synthetic cases. Its metrics describe the software regression fixtures and provide no measure of hiring outcomes, fairness, probability calibration, or production readiness.
