# M3G correctness review

**M3G correctness changes are verified. Publication readiness is FAIL.** The frozen and independent mandatory-support gates now pass. Historical combined Recall@10 remains 61.11%. Two duration-scope decisions require engineering-owner review, and one qualifying corpus excerpt still falls outside the existing retrieval cutoff. ADR-012 remains proposed.

## Baseline and implementation

Before editing the matcher, I reproduced all 66 M3F cases with identical findings and ranking and quality metrics. The evaluator and FAISS/SQLite suites passed 9/9 and 12/12. The frozen dataset SHA-256 was `f63687d19ccce23cdffef201d156061ba4d065880cfbc05b2342b7c3c04533fb`, and all 46 protected hashes matched. The current rerun is stored separately from the [original M3F report](evidence/m3f-evaluation.json).

| Finding | Cause and correction |
| --- | --- |
| V06, false support | The old matcher looked for any action verb before a technology mention. It treated `built` in work attributed to other developers as a candidate action. Evidence extraction now distinguishes a candidate action from explicitly third-party, collective, or organizational claims. A new explicit first-person clause can establish personal contribution. |
| C09, PostgreSQL evidence | The alias was recognized and the evidence chunk was retrieved. The direct storage verb was outside the prior action vocabulary. Storage, query and related operations now provide direct evidence when attributable to the candidate. |
| V07, missed denial | The old patterns primarily looked for negation before the alias. A passive denial now attaches to its named subject or explicitly coordinated skill subjects within the clause. Team or organizational statements remain qualified. |
| Q05, mixed scope | The flat-alternative scanner expanded only over bare adjacent skill phrases. Leading `either` could block the expansion at the preceding conjunct, leaving one skill mandatory and grouping the other two into an alternative. The scanner now preserves the mixed range and returns both plausible groupings when they can be stated safely. |

Evidence entries retain citation, category, status, and strength. Direct entries can also identify implementation, maintenance, or operations. Leadership, technical review, and collaboration can support explicitly scoped requirements. Those categories alone cannot satisfy general hands-on requirements. In collective descriptions, an attributable personal clause or a stated contribution such as implementing a component can supply hands-on evidence. A shared accomplishment with no specified personal action remains uncertain. These rules are conservative, clause-level evidence interpretation and can miss actors or pronouns that require wider context.

The approved flat schema continues to score explicit conjunctions of individual skills and flat alternative groups, for example `Python and (Kafka or Redis)`. Mixed ungrouped terms, attached durations with unresolved scope, and complex nested alternatives require clarification. An explicitly grouped disjunction containing a conjunction can be understood syntactically but still lies outside the flat scoring contract. It carries an explanation and has no final mandatory decision. The request preview and bounded ranking contract still apply. No operator precedence or expanded nested scoring policy was selected.

## Owner decisions on historical durations

| Query and exact wording | M2 interpretation | M3 parsed structure and reason | Owner decision and effect |
| --- | --- | --- | --- |
| [Java backend](../job_descriptions/java_backend.txt): “We need a senior backend engineer with 5+ years experience building Java services.” | Five years overall. Java, Spring Boot, PostgreSQL and AWS were mandatory skill labels. | Those four skill criteria remain; the 60-month duration has priority `clarification` and is outside active checks. `Building Java services` could narrow the duration scope without an explicitly attributable Java-tenure phrase. | Specify **60 months total professional experience plus the existing Java skill criteria**, or **60 months specifically building Java services**. Miguel and Tom report nine and six career years respectively and cite Java delivery. Victor reports four career years. The cited role work does not independently establish 60 months of Java service building. |
| [Machine learning](../job_descriptions/machine_learning.txt): “We are hiring a machine learning engineer with 4+ years experience taking models to production.” | Four years overall. Python, AWS, Docker, Machine Learning and PyTorch were mandatory skill labels. | Those five skill criteria remain; the 48-month duration has priority `clarification` and is outside active checks. The experience phrase may describe the work context or narrow the required duration to production model delivery. | Specify **48 months total professional experience plus the existing skills**, or **48 months taking models into production**, and confirm how the production capability should be evidenced. Ivan and Lena report six and five career years and cite model or embedding deployments. David cites operating a retrieval service and has year-only roles. The cited passages do not establish 48 months of production model delivery. |

Both clarifications are warranted under the current policy because changing the scope changes which duration evidence can qualify. The historical M2 behavior demonstrates one interpretation but carries no engineering-owner authorization for it. An overall duration floor would also leave the separate mandatory skill assessments in effect.

| Expected document for the affected queries | Stable document ID |
| --- | --- |
| [Miguel Torres](../resumes/resume_miguel_torres.txt) | `8be2fce4d66f1133f3ff8c198d65628642c5d1e63075697a0cb0aad6559f31d7` |
| [Tom Anderson](../resumes/resume_tom_anderson.txt) | `862e3cb8b36b28008a3f0017ffc63cfa32f329e9a901f54e7989855d5ef4dfb4` |
| [Victor Hughes](../resumes/resume_victor_hughes.txt) | `8318be06bb4fff2ecb489b3a6df27b81c4f020b8fd8d0cd4b5d5c369bf1235f7` |
| [Ivan Petrov](../resumes/resume_ivan_petrov.txt) | `58150efd9640f026b77c4b17cecb1922f989d0dc642ed7c2d330d879e33cd090` |
| [David Okafor](../resumes/resume_david_okafor.txt) | `ac28704ae64a37b27537df270c83b67f6f1c82d917264366dced2b0e851564cf` |
| [Lena Muller](../resumes/resume_lena_muller.txt) | `6a52b2b0c5e2244d365e7b1e039db4b9dd44fb0225c8252a410f4279cd6482ab` |

## Historical candidate trace

All 19 expected documents were retrieved, resolved to stable identities, and assessed from their retrieved chunks. The [M3G evidence](evidence/m3g-evaluation.json) records every expected ID, retrieved chunk IDs, source-linked excerpts, criterion findings, legacy and current ranks, group positions before truncation, and the stage of any exclusion. Combined ranks below are M3F → M3G.

| Job | Supported | Evidence review | Clarification previews outside the cutoff |
| --- | --- | --- | --- |
| Python backend | None | Isabella 2→1, Emma 3→3. John was outside the combined list in both, and his final full review rank was 12. | None |
| Java backend | None | None | Victor 14, Tom 15, Miguel 18 |
| Full stack | Oliver 1→1 | Priscilla 2→2, Ethan 6→6, Victor 9→10 | None |
| Machine learning | None | None | Ivan 11, Lena 13, David 22 |
| DevOps platform | None | Ben 1→1, Daniel 2→2, Aisha 8→8 | None |
| Data engineer | Rachel 1→1 | Grace 2→2, Elena 3→3 | None |

The Java and ML previews are held by the request-level scope decision, then limited to 10 IDs. John reached full mandatory assessment with supported Python and insufficient corroboration for the other criteria in his retrieved evidence. He fell outside the review limit after sorting. The archived relevance labels specify historically expected candidates but do not independently label mandatory support. Changing the cutoff or conferring support from legacy keyword matches would change the evaluation semantics.

### Missing qualifying Python excerpt

For C11, Emma's source passage `Developed Python services and background workers for payment reconciliation` is in indexed chunk `e3fe6e21c26b6c7685650e1a84564dd5271f847a9b87bdbfa21b2964e18be81d`. That chunk was absent from the captured top 40. Other chunks from the same document were retrieved, so candidate aggregation retained the document and assessment proceeded. The first exclusion was the **retrieval cutoff for the qualifying chunk**, before evidence processing. Keep this as a focused retrieval-coverage case for the next evaluation milestone and compare unchanged-depth retrieval alternatives under separate authorization.

## Frozen and independent results

The [unchanged M3F denominators](m3f-evaluation.md) were used. New independently worded fixtures cover implementation, maintenance, third-party and collective work, leadership, review, collaboration, passive and active denials, explicit grouping and withheld alternatives, and the evidence-review cutoff.

| Gate or metric | M3F | M3G |
| --- | ---: | ---: |
| Controlled false mandatory support | 1/41 | **0/41** |
| Controlled supported contamination | 1/45 | **0/44** |
| Explicit frozen clarification | 4/5 | **5/5** |
| Frozen ranking and identity | 5/5 | **5/5** |
| Frozen chunk-order determinism | 60/60 | **60/60** |
| Controlled combined Hit@1 / Recall@10 | 100% / 98.61% | 100% / 98.61% |
| Controlled supported Hit@1 / Recall@10 | 100% / 98.61% | 100% / 98.61% |
| Controlled review Hit@1 / Recall@10 | 97.30% / 97.30% | 100% / 100% |
| Controlled review recall, document count | 39/40 | 40/40 |
| New-corpus combined Hit@1 / Recall@10 | 91.67% / 95.83% | 100% / 95.83% |
| New-corpus supported Hit@1 / Recall@10 | 91.67% / 87.50% | 100% / 95.83% |
| Historical combined Hit@1 / Recall@10 | 50% / 61.11% | 66.67% / 61.11% |
| Historical supported Hit@1 / Recall@10 | 33.33% / 9.72% | 33.33% / 9.72% |

All 48 frozen controlled scenarios passed. Eleven of 12 corpus scenarios passed, with C11 remaining. The independent suite passed 21/21 scenarios, with 0/16 false mandatory-support judgments, 0/14 contaminated supported assignments and 21/21 deterministic results. Its review recall is 15/16 because G21 deliberately limits the review view to one of two review candidates. Corpus and historical review-relevance metrics are inapplicable because their labels do not identify review targets. These results are observations on synthetic fixtures and remain subject to owner review.

## Reproduction and disposition

From the workspace root, use the existing Python runtime and the exact cached model for the active generation:

```powershell
python -B -m scripts.evaluate_m3g
python -B -m unittest discover -s tests -p test_m3g_regressions.py
```

The wrapper uses the original M3F dataset and evaluator, writing intermediate results in a temporary workspace directory. The final machine evidence includes baseline and after summaries, independently versioned fixtures, the historical exclusion trace, and timings. Index opening took **0.293 s** and cached model loading took **15.361 s**. For the six warm historical calls, mean retrieval including query embedding was **15.082 ms**, evidence interpretation **67.729 ms**, group assignment and sorting **0.031 ms**, and the complete request **97.046 ms**. The reproduced baseline complete-request mean was **243.870 ms** with the same reused-index and model boundaries. Stage instrumentation is available for the post-fix run. Timing varies with the host and these limited runs do not establish a speedup. Archived timings used different boundaries.

The 5 new test methods, 9 evaluator tests, and 12 FAISS/SQLite integration tests passed. Both full modes ran 274 tests with 273 passes and the existing Windows symlink skip. Blocking Ruff, syntax, dependency compatibility and advisory scans, Git diff checks, and eligible-file secret scanning passed. Advisory Ruff reported eight existing findings. The 46 protected hashes, frozen dataset, both baseline archives, original M3F report, historical FAISS report, and active generation artifacts verified.

**Next milestone:** Obtain the owner decisions in the duration table before applying a new requirement interpretation. Rerun the same frozen gates after the decision, and treat the missing C11 excerpt as a separate retrieval-coverage investigation. Keep ADR-012 proposed until that review is complete.
