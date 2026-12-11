# Milestone 2F.1 security release review

**Local readiness is PASS WITH CONDITIONS.** The cumulative M2 changes were
reviewed on Windows against merged M1 commit
`c56df0cc6d108bd0339f1506c29d863ccbc43ae1` on 11–12 December 2026. The conditions
are hosted Windows and Linux verification, continued use of reviewed synthetic
records, and separate approval before publication, merge, or deployment.

## Cumulative controls

| Surface | Verified behavior | Remaining boundary |
| --- | --- | --- |
| Filesystem and model tools | File operations enforce root containment and deny traversal, links and writes. Provider use requires opt-in and one reviewed fixture. Strict arguments and per-request budgets apply before dispatch. | Local filesystem checks leave race and mount edge cases. The optional demo has mocked-provider coverage. |
| Privacy and presentation | Public results minimize source details and expose human-review status. Session and tool history stay scoped. CLI output escapes raw C0, DEL and C1 characters after redaction, while preserving newlines and tabs. | Pattern-based redaction leaves residual privacy risk. Use synthetic records only. |
| Documents and limits | Size, PDF and DOCX preflights, extracted-text limits, and bounded search and listing remain enforced before later processing. | The parsers run in process. Isolate workers and enforce CPU, memory, time and concurrency quotas before accepting untrusted uploads. |
| Retrieval and activation | Stable SQLite IDs map to checked float32 vector positions. The backend constructs an in-memory exact FAISS index, validates generation contents before activation, and retains an earlier generation for rollback. Controlled ranking and scoring checks passed. | Operator control of the generation root is required. Checksums detect corruption and cannot authenticate a directory modified by a local attacker. |

The review found no confirmed application regression in the covered paths.
SQLite uses fixed SQL, bound inputs, and application-generated files. The
application does not invoke a FAISS index deserializer or a pickle loader.

## Windows native library findings

| Component | Finding and release impact |
| --- | --- |
| **SQLite 3.45.1** | SQLite lists fixes in 3.54.0 for crafted SQL or views (CVE-2026-119371), FTS5 queries or corruption (CVE-2026-119373 and CVE-2026-119374), and a crafted database and WAL (CVE-2026-119375). The Windows library includes FTS5. The synthetic workflow uses fixed queries, ordinary tables and local database files, with no FTS queries. No reachable path was established in this workflow. This is a deployment blocker for accepting untrusted database generations or SQL. Use a maintained build with applicable fixes or vendor backports before expanding the trust boundary. [SQLite vulnerability records](https://www.sqlite.org/cves.html) |
| **FAISS CPU 1.16.1** | The upstream I/O documentation warns that native index loading trusts serialized data. M2 uses fresh `IndexFlatL2` instances over validated float32 matrices. CVE-2024-5998 concerns the separate LangChain FAISS pickle integration, which is absent from this runtime. No applicable vendor advisory was identified for this use of `IndexFlatL2`. [FAISS I/O guidance](https://github.com/facebookresearch/faiss/wiki/Index-IO,-cloning-and-hyper-parameter-tuning) · [FAISS advisory listing](https://github.com/facebookresearch/faiss/security/advisories) · [CVE-2024-5998](https://nvd.nist.gov/vuln/detail/CVE-2024-5998) |
| **OpenBLAS** | The FAISS wheel contains OpenBLAS 0.3.30. The NumPy DLL reports a PE version of 0.3.31.188.0. Upstream 0.3.31 reverted a partitioning optimization from 0.3.30. The release note identifies a correctness issue rather than a security advisory. The installed wheel passed the controlled exact-retrieval cases. No applicable native advisory was identified. Recheck the bundled build and math results when adopting future wheels. [OpenBLAS release record](https://github.com/OpenMathLib/OpenBLAS/releases/tag/v0.3.31) · [OpenBLAS advisories](https://github.com/OpenMathLib/OpenBLAS/security/advisories) |
| **Microsoft runtimes** | The FAISS wheel contains `msvcp140.dll` 14.40.33810.0 and `vcomp140.dll` 14.51.36231.0. NumPy includes the same Microsoft C++ DLL build. Review the wheel-provided binaries against Microsoft support guidance when choosing a deployment image. A system redistributable update alone cannot establish the version used by an application with app-local DLLs. [Microsoft supported redistributables](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) |

Python.org's Windows binary installers for the 3.11 series ended with 3.11.9.
The reviewed 3.11.18 source security release still selects SQLite 3.45.1 in
its default Windows build script. An interpreter patch-level update therefore
does not by itself resolve these SQLite findings. A maintained Python 3.11
distribution built against patched SQLite, or a vetted 3.11 source build
linked to patched SQLite, is a deployment option. Verify the actual loaded
version or vendor backports and rerun the backend tests. No alternate
interpreter was built or installed during this review.
[Python 3.11.18 release](https://www.python.org/downloads/release/python-31118/) ·
[Windows build dependency](https://github.com/python/cpython/blob/v3.11.18/PCbuild/get_externals.bat#L52)

## Hosted verification

The Windows and Linux Python 3.11 matrix imports FAISS and runs the real
FAISS and SQLite round-trip, consistency, and rollback cases in both execution
modes. FAISS is pinned in the lightweight profile, so a missing package fails
test discovery. The Linux symlink test fails if symlink creation is unavailable.
Junction and alternate data stream cases remain Windows-scoped. The matrix
now reports loaded Python, SQLite and FAISS versions, SQLite build information,
and the names, hashes and identifiable versions of bundled wheel libraries.
The Python dependency and Gitleaks gates run separately and block on findings
or scan failures.

The initial PR #2 run on 12 December 2026 passed Linux engineering and both
security jobs. Linux passed 107 tests with two expected Windows-specific skips
in each mode. The Windows LangGraph step passed 108 tests and reported one
error. Windows fallback and historical evidence checks were skipped after that
failure. All executed FAISS backend cases passed. Symlink tests passed on both
runners. The junction and alternate data stream cases passed on Windows.
[Engineering run](https://github.com/kamakshimathu/Intelligent_Talent_Matching/actions/runs/48867124899) ·
[Windows job](https://github.com/kamakshimathu/Intelligent_Talent_Matching/actions/runs/48867124899/job/150273362275) ·
[Security run](https://github.com/kamakshimathu/Intelligent_Talent_Matching/actions/runs/48867125025)

The Windows traceback ended at the publication snapshot's containment guard
while copying a regular UTF-16 fixture. The fixture supplied a temporary
root in its original spelling. The guard resolved the source and compared it
with that unresolved root. A local reproduction using two spellings of the
same directory produced the same exception. The hosted logs did not record
the runner's exact temporary-path spelling.

The scanner now resolves the root once and compares canonical paths. It
rejects anchored and parent-traversal entries and still rejects symlink
files and sources that resolve outside the root. Git file selection and
UTF-16 decoding are preserved. These checks inspect paths before opening
files. They depend on a trusted checkout and cannot prevent every concurrent
path replacement or detect all platform-specific filesystem indirection.
The corrected code is awaiting hosted verification.

Full Linux application verification is a separate deliverable.
Use a bounded Python 3.11 job with approved CPU runtime wheels, `pip check`,
native inventory and a full installed dependency audit. That job needs neither
model downloads nor an index rebuild. The active runtime constraints pin
direct packages. A platform-specific full runtime lock remains open.

### Hosted native inventory

| Runner | Python | SQLite | FAISS | NumPy | FAISS OpenBLAS |
| --- | --- | --- | --- | --- | --- |
| Windows | 3.11.9 | 3.45.1 | 1.16.1 | 2.4.6 | 0.3.30 |
| Linux | 3.11.18 | 3.46.1 | 1.16.1 | 2.4.6 | 0.3.15 |

- **Linux SQLite 3.46.1** falls below upstream fixes for CVE-2025-3277 and
  CVE-2025-29087 in `concat_ws()` (3.49.1), CVE-2025-6965 involving
  arbitrary SQL (3.50.2), and CVE-2026-119373 and CVE-2026-119375 involving
  FTS5 and a crafted database and WAL (3.54.0). Ubuntu documents fixes
  backported to packages that still report 3.46.1. The runner inventory
  does not establish which fixes its binary carries. This application
  supplies fixed SQL, uses no `concat_ws()` or FTS queries, and opens only
  its own immutable index generations. No reachable application path was
  established. [SQLite vendor advisory list](https://www.sqlite.org/cves.html) ·
  [Ubuntu backport record](https://ubuntu.com/security/CVE-2025-6965)
- **Linux FAISS OpenBLAS 0.3.15** is within the upstream affected range
  for CVE-2021-4048, an out-of-bounds read in LAPACK's `?LARRV` routines.
  Upstream identifies 0.3.18 as the first fixed release. No backport was
  verified in the wheel. The exercised `IndexFlatL2` path uses vector
  distance calculations. It does not request a LAPACK eigensolver. The
  presence of the affected version is confirmed. Application reachability
  remains unestablished. [OpenBLAS security policy](https://github.com/OpenMathLib/OpenBLAS/security) ·
  [CVE-2021-4048 affected versions](https://osv.dev/vulnerability/CVE-2021-4048) ·
  [FAISS distance search implementation](https://github.com/facebookresearch/faiss/wiki/Implementation-notes)

Neither native finding independently blocks source publication for the
reviewed synthetic demo. Full Linux deployment still requires verification
of supported native builds or applicable backports. Untrusted uploads also
require parser isolation and resource limits.

## Local evidence

The corrective Windows run passed all nine scanner tests and all twelve FAISS
and SQLite tests. LangGraph and fallback each passed 111 tests with one
platform-dependent symlink skip. Blocking Ruff, syntax, historical evidence
verification and `git diff --check` passed. The updated scanner reported
zero dependency advisories or skips across all four inventories and zero
suspected secrets in the working tree and reachable Git history.

Windows LangGraph and fallback each passed 108 of 109 tests. Both skipped
the symlink test because link creation was unavailable. The 12 real backend
cases passed separately. Blocking Ruff, syntax, dependency compatibility,
both workflow configuration checks, historical evidence verification and
`git diff --check` passed. Advisory Ruff reported nine existing diagnostics.

The 11 December 2026 PyPI scan ran with `pip-audit 2.10.1`.

| Surface | Distributions or pins | Findings | Skips |
| --- | ---: | ---: | ---: |
| Installed Windows replacement runtime | 103 | 0 | 0 |
| Direct runtime constraints | 13 | 0 | 0 |
| Lightweight CI and backend profile | 41 | 0 | 0 |
| Installed isolated scanner environment | 30 | 0 | 0 |

The first audit of the older local scanner environment reported 14 rows across
11 advisory identifiers in its pip 24.0 and setuptools 65.5.0. A fresh,
dedicated environment using pip 26.3.1 and setuptools 84.2.1 cleared the audit.
The security workflow now checks that installed scanner environment alongside
both Python pin sets. The installed application has no ChromaDB,
langchain-chroma, langchain-community or orjson dependency.

On 12 December 2026, Gitleaks 8.30.1 reported zero suspected secrets in
89 publication-visible working-tree files and reachable Git history.

The evaluator evidence records six synthetic jobs, exact installed package
versions, a cached model revision and the validated FAISS generation. All four
quality metrics recompute to 1.000 in both passes. The archived top-five
orders match for all six jobs, and the first and repeat FAISS passes agree
across the full shortlists. The historical record includes a first-job timing
but lacks controlled cold and warm settings. The evidence supports synthetic
retrieval regression checks. It cannot establish real-world hiring accuracy,
historical score equivalence or a latency improvement.
[FAISS evaluation and limitations](faiss-migration.md#isolated-evaluation)

Read-only checks verified both historical archives, both original baseline
files, the five historical ChromaDB artifacts, 36 synthetic resume files
including the three approved demo fixtures, and all 180 historical chunk-text
hashes. The benchmark evidence contains no machine-local paths. Generated
FAISS/SQLite files, historical local index files, duplicate baseline files,
virtual environments, scanner output, model cache and private environment
configuration are outside the cumulative publication set.
