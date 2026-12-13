# V2 portfolio release verification

The source base was the M8 merge `d96889d413a6eee9e2fbfaf7778eabb435328b39`. M9 verified the Windows CPU setup for the local synthetic portfolio, with bounded Linux coverage. The model-loading correction is limited to accepting the pinned revision during ingestion and checking only the files requested by the documented CPU snapshot download. A cache without a `main` reference and a filtered snapshot with a cached repository listing exposed both failures during clean setup.

## Release checks

| Check | Result |
| --- | --- |
| Windows clean installation | Windows x64 build 26300, CPython 3.11.9. The isolated environment matched 101 application pins plus pip and setuptools. Torch 2.15.0+cpu reported no CUDA runtime. `pip check` passed. |
| Local encoder and fresh index | Anonymous download of MiniLM at `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Offline ingestion created generation `bdf002cbf0f94c2e9d74235b3b94dfa1` in the isolated checkout with 36 documents, 180 chunks, and 384 dimensions. |
| Clean application smoke | Matcher CLI, conversational CLI, and Streamlit startup passed. The real-encoder Streamlit AppTest exercised search, both evidence groups, source inspection, comparison, focused interviews, clarification and refinement, the evaluation view, and workspace reset. A local Chrome session also ran the example search and opened both shortlist groups. |
| Windows automated suites | 409 distinct tests. LangGraph and deterministic fallback each passed 408 with one local Windows symlink skip. Each ran all 11 Streamlit AppTests. The lightweight suites each passed 397 with 12 skips. |
| Retrieval and evaluation gates | All 15 existing FAISS/SQLite and lifecycle tests plus two new index-revision tests passed. The eight M6 release gate tests passed. The original index reproduced the archived six-job retrieval results and the C11 recovery at qualifying chunk rank 51. |
| Linux | Engineering and security checks passed at the M8 merge base. Hosted checks covered the lightweight suites and native FAISS/SQLite fixture integration. A separate Linux x64 wheel resolution checked FAISS and NumPy, and the official CPU Torch index listed the pinned wheel. Full Linux installation, encoder execution, and browser smoke remain unverified. |
| Engineering and archive integrity | Blocking Ruff and Python compilation passed. Advisory Ruff reported seven existing findings. The 46 protected hashes, 23 raw evaluation and dataset hashes, frozen M6 partitions, M5/M6 archives, and original active FAISS pointer and artifact bytes matched their references. |

The local verification supports publishing the portfolio preparation branch. Hosted checks for the new revision and any final merge or release remain separate. See the [Windows runtime inventory](../requirements-runtime-windows.txt), [machine-readable results](evidence/v2-release-verification.json), [hosted engineering run](https://github.com/kamakshimathu/Intelligent_Talent_Matching/actions/runs/49052156875), and [hosted security run](https://github.com/kamakshimathu/Intelligent_Talent_Matching/actions/runs/49052156722).

## Security, privacy, and scope

The advisory scan reported zero findings for 103 public runtime versions, 13 direct pins, 41 CI packages, and 30 scanner packages. The PyPI advisory service has no record for the CPU-local Torch version suffix. The runtime scan queried public version 2.15.0 for the independently verified 2.15.0+cpu wheel. This covers public Python package advisories. The Windows runtime inventory reported SQLite 3.45.1, FAISS 1.16.1, NumPy 2.4.6, and FAISS-bundled OpenBLAS 0.3.30. The hosted Linux SQLite and bundled OpenBLAS limitations remain in the [security release review](security-release-review.md).

Screenshots were taken from the actual M8B synthetic workspace and reviewed for credentials, contact details, private paths, user accounts, and logs. M8B covered Chrome and Edge desktop and narrow layouts, keyboard interaction, and browser accessibility trees. Spoken screen-reader output remains unverified. Docker is deferred. The demo uses bundled synthetic records and session-local conversation state. Real candidate uploads, untrusted parsing, production deployment, and external inference are outside this verification.

The archived benchmark reports warm median reductions of 70.2% for identical queries and 67.0% for distinct queries with exact output parity across six synthetic jobs. Cold-start improvements and production throughput remain unestablished. The M9 replay reproduced macro Recall@10 of 72.22% across both groups and 9.72% for the supported group. Evaluation labels are synthetic and lack independent human validation. The original held-out conversation result was 3/4. The separately recorded post-discovery correction verified 4/4. [Retrieval performance evidence](retrieval-performance.md) · [Evaluation methodology](evaluation-methodology.md)
