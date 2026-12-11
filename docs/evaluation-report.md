# Historical matching evaluation

## Objective and provenance

Preserve the original matching result as a regression reference before changing retrieval, eligibility, ranking, or conversation behavior. Milestone 0 audited commit `f2b7eb0c6bea56fb6df0656e273245332aef6f67`. Milestone 1B checked that HEAD matched that commit and preserved the [evaluation output](evidence/baseline/evaluation.txt) and [dependency snapshot](evidence/baseline/dependencies.txt) byte for byte. The [manifest](evidence/baseline/manifest.json) records artifact hashes, observed index metadata, source-derived settings, and unknowns. The saved output contains no run date or commit identifier.

## Historical implementation and synthetic dataset

The baseline ingests TXT, PDF, and DOCX resumes, extracts resume sections and metadata, then embeds section-level chunks into a local Chroma collection. The corpus contains 36 synthetic candidates (34 TXT, one PDF, and one DOCX). The [golden dataset](../evaluation_data/golden_dataset.json) covers six roles with three or four expected candidate names per job. Its labels are binary positives. It has no graded judgments, explicit hard negatives, or no-qualified-candidate cases. [Ingestion source](../resume_rag.py), [parser source](../resume_parser.py)

The [evaluator](../evaluation.py) calls the [direct matcher](../job_matcher.py). The baseline evaluator source queries up to 50 chunks and defaults to a 10-candidate shortlist. The matcher aggregates retrieved chunks by resume path and combines semantic relevance (50%), skill overlap (35%), and experience (15%). It treats every detected skill as mandatory, evaluates minimum experience when extracted, sorts eligible candidates before other candidates, and orders each group by score. The conversational agent reranks after the matcher returns its shortlist, so this evaluation describes the direct matching path. [Conversational agent source](../matching_agent.py)

## Historical measured results

The original ingestion summary reported 36 files discovered, 36 processed, zero failures, and 180 indexed chunks. Those ingestion counts came with the Milestone 0 baseline brief. The preserved evaluation output contains the six matching runs and their aggregate results.

| Aggregate measurement | Saved value |
| --- | ---: |
| Jobs evaluated | 6 |
| Top-1 hit rate | 1.000 |
| Top-3 hit rate | 1.000 |
| Top-5 recall | 1.000 |
| Top-10 recall | 1.000 |
| Mean matching latency | 2.315 s |

Top-1 and top-3 hit rates give each job credit when at least one expected candidate appears within the cutoff. Recall averages the fraction of expected candidates found within each cutoff. The 100% hit and recall results apply only to these six synthetic jobs. The evaluation cannot establish real-world hiring accuracy, fairness, or suitability for automated decisions.

| Job | Expected candidates | Top-1 hit | Top-3 hit | Recall@5 | Recall@10 | Saved latency |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| Python backend | 3 | Yes | Yes | 1.000 | 1.000 | 8.179 s |
| Java backend | 3 | Yes | Yes | 1.000 | 1.000 | 1.123 s |
| Full stack | 4 | Yes | Yes | 1.000 | 1.000 | 1.159 s |
| Machine learning | 3 | Yes | Yes | 1.000 | 1.000 | 1.129 s |
| DevOps platform | 3 | Yes | Yes | 1.000 | 1.000 | 1.166 s |
| Data engineer | 3 | Yes | Yes | 1.000 | 1.000 | 1.136 s |

All six jobs completed successfully. The first job took 8.179 s, while the other five took 1.123–1.166 s. The evaluator timed the full matcher call with `perf_counter`, including any initialization within that call. The saved run has one timing per job and no controlled cold/warm trials or stage timings. Its first-request gap cannot quantify the contribution of model startup, cache state, or job complexity.

## Independent Milestone 0 verification

- The read/parse/chunk path processed all 36 fixtures and produced 180 chunks. The PDF parser issued a recovery warning and still extracted text. The audit did not rebuild the index.
- Read-only inspection of the existing index found 180 embedding records across 36 resume paths in the 384-dimensional collection.
- The original brief reported 9/9 automated tests passing. The audit independently ran [all nine existing tests](../tests/test_matching_agent.py) with LangGraph and again with the fallback runner. Both runs passed. The suite substitutes a fixed matcher result, which limits its coverage to selected agent behavior and does not establish end-to-end retrieval, eligibility, or conversational reliability.
- A controlled matcher probe instantiated two embedding wrappers and two vector-store wrappers across two calls. The installed embedding wrapper constructs the model during initialization. The probe verified initialization behavior without measuring its wall-clock cost.

### Observed conversational and ranking failures

| Audit finding | Behavior reproduced with controlled fixtures |
| --- | --- |
| AG-01 | The word-count form `Compare the top three candidates` failed. The numeric form returned three candidates. |
| AG-02 | An individual rank explanation required a second candidate. A one-person shortlist prompted the user to search again. |
| AG-03 | Interview requests naming a candidate failed to resolve the name, including requests with additional instructions. |
| AG-04 | Interview questions covered only the first three matched mandatory skills in a fixture with five. |
| AG-05 | `Node.js` and `React.js` also produced a mandatory JavaScript requirement in explicit requirement examples. Incidental technology mentions could become mandatory. |
| AG-06 | After refinement, the report attributed a candidate's improvement from third to second to missing Docker evidence. |
| AG-07 | A three-person comparison explained only the top pair, restating ranks, total scores, and match counts without identifying the deciding evidence. |
| R-01 | The matcher used an optional skill as an eligibility gate and could truncate a candidate before the conversational agent reapplied eligibility. |

## Reproducibility and measurement limits

The baseline brief reports Python 3.11.9, which matched the audit environment. The audit environment was Windows. The exact historical operating system, run date, hardware, model revision, and cache state are unknown. The source specifies `sentence-transformers/all-MiniLM-L6-v2`, and the evaluator settings above describe the audited source and defaults. The saved output does not independently record the invocation or overrides. The dependency snapshot contains 142 version pins without package hashes or a cross-platform lock guarantee.

The preserved artifacts retain their original encoding and bytes. Compare each file's SHA-256 with the manifest to verify the copy. For a future authorized rerun, use the recorded source and corpus, provision a separate environment and isolated index, confirm the model revision and backend settings, then run the direct evaluator with recorded parameters. Record the commit, dependency lock, corpus and index hashes, hardware, cache state, and separate cold and warm trial results. Milestone 1B verified the documentation and evidence hashes without rerunning benchmarks.

Binary name-based positives do not show whether additional returned candidates were relevant, whether the strongest candidates were ordered well, or whether eligibility decisions were correct. The historical evaluator also does not cover no-match behavior, conversational state transitions, or explanation accuracy.

## Proposed evaluation improvements

- Retain the original six cases as a smoke baseline. Add held-out jobs with graded relevance, stable IDs, adjacent-role hard negatives, optional versus mandatory requirements, no-match cases, and difficult multi-turn prompts.
- Report candidate recall before reranking, Precision@k, a rank-sensitive measure such as nDCG@k, and eligibility false-positive and false-negative rates. Check whether explanations cite decisive, source-linked evidence.
- Measure repeated cold and warm runs with initialization, embedding, retrieval, and ranking timings. Use these baselines before setting latency targets.
- Require a measured gap and a held-out comparison before adopting an advanced retrieval method. Keep the [roadmap](development-roadmap.md) and [architecture decisions](engineering-decisions.md) aligned with the evidence.
