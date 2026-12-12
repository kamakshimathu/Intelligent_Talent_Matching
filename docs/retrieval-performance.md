# M5A retrieval performance and coverage baseline

M5A measures the existing synthetic application. The [raw baseline](evidence/m5a-baseline.json) records individual observations, environment, source hashes, query text, generation checksums, and depth results. M5B compares the [uncached and reusable encoder paths](evidence/m5b-performance.json). ADR-008 places latency targets after baseline review. [Engineering decisions](engineering-decisions.md)

## Search and resource ownership

1. A matcher call validates the request and builds its Policy 2.0 plan. A request with no assessable criteria can return before retrieval.
2. For a search that retrieves evidence, the matcher resolves the authorized index root and reads `CURRENT` once. It checks the selected generation's manifest, artifact hashes, vector size, SQLite schema and integrity, generation ID, counts, and stable identifiers.
3. The reader opens SQLite in read-only immutable mode, materializes metadata, reads the float32 matrix and constructs an in-memory FAISS `IndexFlatL2`. The SQLite connection closes after loading. The store retains the rows and native index for that call.
4. The matcher acquires the encoder revision declared by the validated generation, embeds the query, and requests distances across the stored rows. It orders ties by stable vector ID and takes the requested prefix.
5. Candidate aggregation deduplicates evidence by stable document and chunk identity. Evidence assessment and Policy 2.0 scoring run over the retrieved candidate pool. Ranking assigns the groups before the existing per-group and compatibility output limits apply. [Candidate ranking](candidate-ranking.md)

Search and refinement use this path when retrieval is needed. Comparisons, explanations, and interview questions consume the stored result. Ingestion is separate. It authorizes corpus reads, parses documents, creates section chunks, embeds them, and builds a replacement generation. No ingestion runs during a query. [FAISS migration](faiss-migration.md)

## Reproduction and timing boundaries

The archived M5A baseline was produced with the M5A source versions recorded in the artifact, using the existing Python 3.11 runtime, cached model and active synthetic index.

```powershell
python -B -m scripts.benchmark_retrieval
```

The runner starts three independent workers for the same historical Python query, then one worker for an initial Python query, three repeats, and three distinct jobs. Each call uses normal matcher initialization and default retrieval and shortlist limits. Instrumentation delegates to the existing functions and measures elapsed wall time. A first match begins after the worker's Python imports and input loading. Worker wall time additionally includes process launch, interpreter imports, input loading, and output. The encoder snapshot is already cached. OS disk-cache state is uncontrolled.

Inclusive phase totals contain their measured children. Exclusive totals subtract measured child time once and still include instrumentation overhead and any uninstrumented work inside that phase. The index-open remainder includes resolving the root and generation pointer. Generation validation includes manifest and artifact checks, SQLite materialization, vector-byte reading, and FAISS construction. The vector-read phase measures the byte read only. Float decoding and reshape remain in validation. Encoder initialization includes cache lookup, the embedding wrapper, and model construction. Query embedding times inference separately. Ranking includes the empty response initialization and the final ranking. Peak working set is a process high-water mark sampled after the call.

The depth diagnostic reuses one ranked list per query, passes the prefixes through the same matcher, and records actual chunk counts, full group membership and bounded output views separately. The diagnostic also reruns the agent-rendered wording at depth 40 when it differs from the raw job. Rule-level and passage judgments exist for C11. The six historical jobs have positive document relevance labels only. Scores, eligibility, and relevance judgments answer different questions.

## Measured latency

The 12 December 2026 run used Windows AMD64, Python 3.11.9, an Intel Core i7-13650HX with 20 logical cores, and 15.69 GiB of visible RAM. At startup 0.94 GiB was available. The CPU runtime used FAISS 1.16.1, NumPy 2.4.6, SQLite 3.45.1, PyTorch 2.15.0 and Sentence Transformers 6.3.0. The active generation had 36 synthetic documents and 180 chunks with 384-dimensional vectors. The cached model was `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Default retrieval was 40 chunks with 10 rows per group and a 10-row combined view. The merged M4 source was `07cfd76890b9b07371cb0ea76658875ba94b045a`, with the benchmark runner identified by its source hash.

| Matcher sample | Individual wall times in ms | n | Median | Min | Max |
| --- | --- | ---: | ---: | ---: | ---: |
| Independent first Python matches | 21,740.90, 17,555.40, 16,882.34 | 3 | 17,555.40 | 16,882.34 | 21,740.90 |
| Repeat worker's initial Python match | 16,719.44 | 1 | 16,719.44 | 16,719.44 | 16,719.44 |
| Same-process Python repeats | 374.43, 371.68, 405.92 | 3 | 374.43 | 371.68 | 405.92 |
| Same-process distinct jobs, full stack, DevOps, data engineering | 365.25, 324.35, 330.61 | 3 | 330.61 | 324.35 | 365.25 |

| Phase | Independent first-match median, ms | Same-query repeat median, ms |
| --- | ---: | ---: |
| Index open, inclusive | 356.49 | 11.29 |
| Index open, exclusive | 2.84 | 1.37 |
| Generation validation, inclusive | 354.26 | 9.52 |
| Artifact hashing, inclusive | 0.93 | 0.68 |
| SQLite metadata materialization and checks, inclusive | 6.69 | 6.28 |
| Vector byte read, inclusive | 0.42 | 0.55 |
| FAISS construction, inclusive | 0.39 | 0.42 |
| Encoder initialization, inclusive | 17,084.53 | 233.96 |
| Query inference, inclusive | 29.02 | 21.73 |
| Vector search, inclusive | 1.03 | 0.50 |
| Candidate aggregation, inclusive | 0.24 | 0.33 |
| Evidence assessment, summed per call | 70.42 | 95.35 |
| Scoring, summed per call | 4.57 | 5.06 |
| Ranking, inclusive | 0.048 | 0.036 |

Each of the 10 measured matcher calls opened the index, loaded the encoder, embedded once and searched once. Same-process repeats still constructed a new encoder and index on every call. The three standalone workers took 24.01, 19.84 and 19.07 seconds including process overhead. Peak working sets were 601.6–602.2 MiB in those workers and reached 707.9 MiB in the repeated worker. These observations cover one workstation, serial execution and a small synthetic corpus. They do not estimate concurrent capacity, latency percentiles or production service targets.

## Retrieval coverage

| Requested and returned chunks | Historical expected documents retrieved | Mean unique documents | Combined macro Recall@10 | Supported macro Recall@10 |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 19/19 | 14.83 | 90.28% | 9.72% |
| 40 | 19/19 | 24.33 | 72.22% | 9.72% |
| 50 | 19/19 | 26.67 | 61.11% | 9.72% |
| 60 | 19/19 | 28.83 | 61.11% | 9.72% |
| 80 | 19/19 | 32.83 | 56.94% | 9.72% |
| 100 | 19/19 | 35.17 | 56.94% | 9.72% |

These metrics use the raw historical queries and unchanged labels. The combined view includes unscored clarification previews from Java and ML. Across the four ranked jobs alone, combined macro Recall@10 was 100% at depth 40, 91.67% at 60, and 85.42% at 100. With six jobs and partial labels, this is evidence about this particular panel. The additional results at depth did not improve label discovery here and did change competition for bounded group output.

The agent's `_requirements_to_query` retained role titles for these six jobs while compressing full responsibilities and qualifiers into structured search terms. At depth 40, all 19 historical labels were still discovered with rendered input. Combined macro Recall@10 rose from 72.22% to 88.89%, driven by the Java and ML clarification previews. The supported metric stayed at 9.72%. This establishes query sensitivity and distinguishes R-03 from a demonstrated discovery failure on these labels. The broader effect of retaining descriptive role text remains open.

### C11

The frozen query is “Python required. 72 months overall required.” Its plan contains mandatory Python and a mandatory 72-month overall minimum. Emma Wilson's stable document ID begins `22c2764bddbc`, and the qualifying passage starts “Developed Python services and background workers”. The exact chunk ID is in the raw artifact. The same model and generation put that passage at rank **51**, matching the archived diagnostic. [Archived M3G.1 result](m3g1-scoped-assessment.md)

| Depth | Qualifying passage retrieved | Python disposition | Overall duration | Emma's group and group rank |
| ---: | --- | --- | --- | --- |
| 40 | No | Uncertain | Supported | Evidence review, #10 |
| 50 | No | Uncertain | Supported | Evidence review, #10 |
| 51 | Yes | Supported | Supported | Supported, #2 |
| 60 | Yes | Supported | Supported | Supported, #3 |

The document was already discovered at depth 40. The missing element was the qualifying passage, and the unchanged assessor supported Python when that passage appeared. C11 is an evidence retrieval gap in an already discovered candidate. The deeper prefix also changed competition within the supported group.

## Index lifecycle

The builder stages SQLite and raw vectors, validates the generation, then renames it into place. Activation revalidates the named generation and atomically replaces `CURRENT` using a flushed temporary file. A build interrupted before publication leaves the earlier selection in place. Failure after the generation directory is renamed can leave a complete unused generation. Previous directories remain available for validated rollback. Existing temporary-fixture tests exercise failed activation, rollback, corruption, and identity and count checks. [Generation lifecycle](faiss-migration.md#generation-lifecycle)

Each build snapshots the full corpus. Additions and removals take effect after a successful build and activation. A failed document ingest keeps the previous generation active. Older generations can retain removed records. There is no automatic cleanup or deletion propagation. Readers resolve one pointer and use one generation. Correct concurrent access assumes published directories stay immutable and available for the lifetime of readers. The current tests do not establish behavior under concurrent pointer replacement, cleanup, or operator activation stress.

## M5B resource ownership and failure handling

The query path retains one pinned encoder configuration per process. Its key covers model identity, exact revision, CPU device and the encoder's unchanged normalization setting. Loading and inference remain local. A lock serializes construction and inference across sessions and across old handles still held by in-flight requests. Publishing a replacement requires successful construction. A failed initialization propagates to the existing safe retrieval error and the next acquisition can retry. An inference failure evicts that instance if it still owns the slot. A fresh process begins with an empty slot. Legacy manifests without a pinned revision resolve and load the local default on each query. Corpus ingestion keeps its independent loader.

Each matcher call still opens one authorized generation and checks its manifest, paths, metadata and artifact hashes. Activation and rollback therefore take effect on the next open. A revision change replaces the encoder only after that generation validates. The temporary-index replacement test opens a snapshot, replaces its vector file under the same generation ID, and verifies that the snapshot can still search its in-memory vectors. The next matcher call rejects the modified generation before using the retained encoder. Restoring the original bytes recovers on the next call. This check supports retaining per-request validation. The cache owns encoder resources. Each session owns its conversation state.

Run the M5B comparison from the repository root with the same Python runtime and active synthetic generation.

```powershell
python -B -m scripts.benchmark_resource_reuse
```

The runner repeats the M5A query sequence and matcher timing boundaries for both paths, including three independent first matches, same-query repeats and distinct queries. It splits the encoder-acquisition span into construction and other acquisition time, preserving the total. The uncached path explicitly uses the same independent constructor. A separate correctness pass compares both paths exactly over all six historical jobs, including the query vectors, ordered chunk identities and distances, full assessed groups and candidate evidence, weighted contributions, scores, and public matcher results. Zero tolerance is appropriate for this comparison of the same pinned CPU encoder and input under the same process configuration.

### Controlled M5B results

The paired run used the M5A workstation configuration, dependency versions and active generation. The uncached column is a new control measured in this run. It uses the M5A boundaries with construction separately instrumented in both paths. Ranges are observed minima and maxima.

| Matcher sample | n per path | Uncached median, ms (min–max) | Reuse median, ms (min–max) | Median difference |
| --- | ---: | ---: | ---: | ---: |
| Independent first matches | 3 | 16,499.96 (15,176.27–18,700.57) | 17,354.74 (14,771.28–17,542.07) | 854.78 ms slower (5.2%) |
| Same-process identical queries | 3 | 340.66 (340.44–344.07) | 101.62 (95.24–105.46) | 239.04 ms faster (70.2%) |
| Same-process distinct queries | 3 | 299.81 (299.46–303.75) | 98.80 (96.86–103.85) | 201.01 ms faster (67.0%) |

The panel's initial match took 15,568.51 ms uncached and 17,549.31 ms with reuse. Each first match had one encoder construction, so the overlapping fresh-process ranges do not establish a startup improvement. Across all 10 matches per path, constructions fell from 10 to 4. The seven-call panel fell from seven constructions to one, and all six warm calls hit the retained encoder. An encoder acquisition on identical warm queries went from a median of 223.89 ms to 0.016 ms. Query inference still ran on every call. Peak working set reached 896.9 MiB in the uncached panel and 603.2 MiB with reuse. These are process high-water marks and do not estimate live allocation or production concurrency.

All six historical cases matched exactly across both paths at depth 40. Ordered document and chunk IDs, squared distances, relevance, sourced evidence, criterion assessments, group membership, weighted contributions, scores, and final ordering matched. The artifact retains the per-query match counts and digests. [M5B measurement and parity evidence](evidence/m5b-performance.json)

**Store reuse is deferred.** With encoder reuse, median index opening cost 7.95 ms for identical repeats and 11.77 ms for distinct queries. FAISS construction within that span was about 0.2 ms. Retaining an index would still require detecting an artifact replacement under the same generation ID and honoring active-pointer changes, rollback, and authorization. The small construction cost does not justify that added lifecycle for this corpus. The existing full validation remains in effect.

## M5C bounded candidate evidence

M5C adopts **single-gap expansion**. The default discovery depth stays at 40. A single search of the validated generation returns the discovery prefix and up to 40 additional ranks using the same query vector. Only candidates discovered in the prefix with exactly one assessable mandatory gap can receive supplemental evidence. Clarification requests skip expansion. Pass `expand_evidence=False` to `match_job_description` for a depth-only control.

The matcher visits up to 32 eligible documents in original discovery order. It considers only matching stable document IDs and source labels, deduplicates chunk IDs and equivalent section text, and favors excerpts that mention the outstanding criterion. Existing technology aliases, scoped activity and capability patterns, and duration cues guide selection. Original retrieval order breaks ties. The evidence assessor still decides attribution, negation, conflict and duration. Semantic score inputs remain the original chunks.

The limits are two extra chunks per document and 24 per request, further bounded by the existing retrieval budget. The default assessed input has at most 64 distinct chunks. Reassessment can revisit initial evidence, so the upper bound on chunk visits for a depth-40 request is 104. Diagnostics report requested and actual lookahead, eligible and considered candidates, assessed supplements, and truncation. Evidence stays within one validated generation. The search does not add candidates or make a second embedding call.

### Comparative evaluation

Run `python -B -m scripts.evaluate_m5c` with the existing Python 3.11 runtime, cached encoder and active generation. The correctness pass reuses one vector and ranked list per query across depth 40, depth 60, single-gap expansion and the broader all-gap experiment. It covers six original historical jobs, C11, the approved Java and ML contracts, 48 frozen controlled cases, and three targeted split, conflict and indirect-evidence fixtures. The timed pass independently runs each matcher path on four warmed queries in rotated order. [Comparative evidence](evidence/m5c-retrieval-coverage.json)

| Variant | Six-job combined Recall@10 | Supported Recall@10 | Warm median, ms (min–max) | C11 time, ms |
| --- | ---: | ---: | ---: | ---: |
| Depth 40 | 72.22% | 9.72% | 88.47 (66.30–104.72) | 66.30 |
| Depth 60 | 61.11% | 9.72% | 114.91 (81.79–124.53) | 81.79 |
| Depth 40 plus one-gap expansion | 72.22% | 9.72% | 92.62 (82.53–95.16) | 82.53 |
| Depth 40 plus all-gap expansion | 62.50% | 9.72% | 166.45 (100.06–181.35) | 100.06 |

Both expansion variants preserved initial discovery and semantic inputs, and repeated with identical output on the evaluated cases. Frozen controls recorded zero false mandatory support out of 41 negative assessments and zero contamination out of 44 supported assessments. The targeted cases recovered split evidence, kept indirect and training evidence uncertain, and surfaced a contradiction in the evidence-review group. No query exceeded the expansion budget or used extra embedding inference. The approved clarified Java and ML results had the same relevance at 10 under the adopted path as at depth 40. These historical labels measure synthetic relevance and remain separate from mandatory evidence support.

The broader experiment displaced John Doe from Python's combined output when his review rank moved from 9 to 18. Supplemental Python, FastAPI and other evidence moved peers such as Lena Muller and Ivan Petrov up the same group. Victor Hughes moved from review rank 7 to 11 on full stack, where new PostgreSQL and AWS evidence advanced a competing candidate. The narrower policy added no supplements to the six original historical jobs in this run, keeping each job's combined and supported Recall@10 unchanged. It also avoids the higher all-gap reassessment cost.

### Frozen C11

At depth 40, 20 candidates were discovered. Emma Wilson appeared at evidence-review rank 10 with uncertain Python and supported overall duration. Her qualifying passage remained at rank 51. A depth-51 control brought her to supported rank 2, and depth 60 brought her to supported rank 3 with 26 discovered candidates. The adopted path discovered the original 20 candidates, added eight supplemental chunks across five of them, and cited Emma's qualifying passage. She moved to supported rank 3. Her semantic component stayed at 42.65 and her total score moved from 31.06 to 89.88 after the mandatory Python evidence changed. The individual C11 request added 16.23 ms against depth 40 in this run.

### Index reliability

Temporary-root tests exercised a reader using an opened snapshot during publication, new readers observing the replacement, rollback, simultaneous validations followed by atomic activation, interrupted staging, and rejection of corrupted rollback targets. A new generation excluded a removed record while the retained generation still held it. Existing publication and rollback code satisfied these probes. Cleanup remains an operator maintenance procedure. [Retention and cleanup](faiss-migration.md#retention-and-cleanup)

This experiment does not measure production throughput or sustained concurrent load. The lookahead stays bounded and cannot recover a passage outside it or evidence for an undiscovered document. Multiple missing mandatory criteria remain a review case. M5D should stress activation and reader behavior on Windows and Linux, and expand the labeled passage panel before reconsidering broader evidence retrieval.
