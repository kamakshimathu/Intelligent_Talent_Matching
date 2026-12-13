# FAISS and SQLite migration

Milestone 2E.2 switches the local synthetic demonstration to FAISS CPU and
SQLite under ADR-011. ChromaDB, its LangChain adapter, and the obsolete
`langchain-community` fallbacks have been removed from the active application.
The historical ChromaDB directory and evaluation remain preserved.
[Architecture decision](engineering-decisions.md#adr-011--use-exact-faiss-cpu-retrieval-with-sqlite-evidence) ·
[Original security findings](security-review.md)

## Build and retrieval

```shell
python resume_rag.py --model-revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
python evaluation.py
```

Use the [Python 3.11 CPU installation guide](installation.md) to acquire the
approved `sentence-transformers/all-MiniLM-L6-v2` snapshot. The builder resolves the
cached snapshot and pins queries to that revision in the manifest.
The default generation root is `faiss_index/`. Use `--output` for an
operator-controlled local path. Keep generated indexes and model caches out of Git.

Retrieval uses FAISS `IndexFlatL2` over finite 384-dimensional float32 vectors.
The cached model includes its own normalization layer. The application
adds no normalization. Retrieval returns squared L2 distance and relevance
`1 / (1 + distance)`. Before truncation, ties use the ascending stable integer
identifier. Document IDs hash corpus-relative paths. Chunk IDs hash document
identity, section and ordinal. Unique 63-bit vector IDs order the rows and
their corresponding vector positions. SQLite preserves source, candidate and
section metadata and chunk text. Candidate weighting, eligibility and ranking
stay in the matcher. [FAISS distance documentation](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances)

The historical ingestion code did not set a distance override, and Chroma
documents squared L2 as its collection default. The archived run does not
record a model revision, and the historical index was not opened during the
migration. Exact FAISS distances and ordering need not be identical to the
archived retrieval results. [Chroma collection defaults](https://cookbook.chromadb.dev/core/collections/)

## Generation lifecycle

A staging directory contains a schema and generation manifest, SQLite
metadata and the little-endian float32 vector artifact. Validation checks
artifact hashes, schema, generation ID, counts, stable IDs and vector format.
Readers construct the FAISS index in memory from the checked matrix. The app
does not deserialize native FAISS index files or pickle objects.

After validation the build renames the staging directory to its generation ID
and atomically replaces the `CURRENT` pointer. A failed build or failed pointer
replacement leaves the previous selection available. To roll back, run
`python resume_rag.py --activate GENERATION` with the ID of a kept generation.
Both builds and rollback validate before selecting a generation. Serialize
operator writes. Concurrent activations can select the last successful writer.
On Windows an open handle, antivirus, or filesystem policy can prevent pointer
replacement. Keep prior generations while readers are active. This protocol
assumes local filesystem rename semantics and trusted operator access to the
generation directory. Artifact checksums detect accidental corruption and are
not an authentication mechanism.

### Retention and cleanup

A successful publication updates the active corpus snapshot. A document
removed from the new generation can still exist in retained generations,
and rolling back can make that older record visible again.

For cleanup, stop application readers and serialize or stop all builds and
activations. Use the authorized index root, resolve it, and record the
current generation ID and the generations required for rollback. Inspect a
dry-run list of direct child generation directories. Exclude `CURRENT`,
the active generation, the selected rollback generations, linked paths,
and any directory with an unexpected ID or mismatching manifest. Before
removing a retired directory, recheck the active pointer and the resolved
path. Resume readers after verifying that the active generation opens
successfully. Cleanup is operator-driven. Ordinary filesystem deletion
does not guarantee secure erasure of records or backups.

## Native dependency boundaries

The Python advisory scans cover package names and versions. Independently check
the SQLite version linked by the deployed Python build, the FAISS wheel and its
bundled native libraries, and platform updates. The backend uses fixed SQL and
bound parameters, opens only locally generated databases, and uses read-only
SQLite connections for queries. Do not import user-supplied generation
directories. [SQLite advisories](https://www.sqlite.org/cves.html) ·
[FAISS I/O trust boundary](https://github.com/facebookresearch/faiss/wiki/Index-IO,-cloning-and-hyper-parameter-tuning)

The verified Windows runtime used SQLite 3.45.1. The FAISS 1.16.1 wheel
bundled OpenBLAS 0.3.30 and Microsoft C++ and OpenMP runtime libraries.
SQLite publishes fixes newer than this build, including for cases that
require arbitrary SQL or a crafted database. The backend executes fixed
queries against application-generated databases and does not use full-text
search or load SQLite extensions. The initial hosted Linux run verified
native backend execution with Python 3.11.18, SQLite 3.46.1 and FAISS 1.16.1.
The Linux FAISS wheel reported OpenBLAS 0.3.15. The release review details
the associated advisories and the remaining deployment verification.
[FAISS wheel metadata](https://pypi.org/project/faiss-cpu/1.16.1/) ·
[OpenBLAS releases](https://github.com/OpenMathLib/OpenBLAS/releases) ·
[Final security release review](security-release-review.md)

## Dependency audit

The replacement Windows environment resolved and installed the application
and passed `pip check`. The inventory contains 103 distributions, including
the Python packaging tools. ChromaDB, langchain-chroma, langchain-community
and orjson are absent. The runtime retains the independent `meteorjson`
dependency used by LangGraph and LangSmith. PyPI reported zero advisories and
zero skipped packages for all 103 installed distributions, the 13 direct
runtime pins and the 41 lightweight CI pins. An interim scan of the unfinished
environment found advisories in Python's bootstrap pip 24.0. The new
verification environment was aligned with the previously verified pip 26.3.1
before the final scan. The historical environment was left intact.

## Isolated evaluation

On 11 December 2026, Windows Python 3.11.9 built and reopened generation
`564d7aca839f4da8aab73e8211086268` using cached model revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. The generation contains
36 documents, 180 chunks and 180 vectors. Its 180 chunk-text hashes and source
and section metadata matched a read-only run of the historical ingestion code
against the unchanged corpus. Neither the historical ChromaDB collection nor
its native index files were opened by application code.

| Synthetic metric | Historical ChromaDB | FAISS first pass | FAISS repeat pass |
| --- | ---: | ---: | ---: |
| Top-1 hit rate | 1.000 | 1.000 | 1.000 |
| Top-3 hit rate | 1.000 | 1.000 | 1.000 |
| Top-5 recall | 1.000 | 1.000 | 1.000 |
| Top-10 recall | 1.000 | 1.000 | 1.000 |
| Mean matcher latency | 2.315 s | 2.553 s | 0.256 s |

| Job | Historical | FAISS first pass | FAISS repeat pass |
| --- | ---: | ---: | ---: |
| Python backend | 8.179 s | 14.099 s | 0.262 s |
| Java backend | 1.123 s | 0.249 s | 0.259 s |
| Full stack | 1.159 s | 0.252 s | 0.256 s |
| Machine learning | 1.129 s | 0.233 s | 0.244 s |
| DevOps platform | 1.166 s | 0.229 s | 0.244 s |
| Data engineer | 1.136 s | 0.256 s | 0.269 s |

Each job preserved the archived top-five candidate order. The two FAISS
passes also matched each other across all six full shortlists. The archive
contains the historical top five for each job, which limits direct ordering
comparison to that depth. Retrieval used 50 chunks and shortlisted 10
candidates. The first job includes initial model load in the evaluation
process. The repeat pass reused the Python process while the matcher
reloaded the model and index per job. The historical environment and cache
state were not recorded, so these timings do not establish a speedup.
The [evaluation evidence](evidence/faiss-evaluation.json) includes both
per-job passes, the exact Windows package versions and the generation manifest.

The six-job benchmark measures labeled retrieval on the synthetic dataset.
Broader eligibility and ranking work remains in M3. Runtime reuse,
performance targets and production index lifecycle remain in M5.
