# Milestone 2E security review

Review date **11 December 2026**. Base commit
`c56df0cc6d108bd0339f1506c29d863cc43ae1`. Publication readiness **FAIL**.
The dependency gate has confirmed findings with no verified compatible fixes.
The review covers the local synthetic demonstration.
The [FAISS migration record](faiss-migration.md) describes the subsequent
dependency remediation and replacement-backend verification.

## Combined review of M2A–M2D

| Boundary | Reviewed enforcement | Residual risk |
| --- | --- | --- |
| Filesystem and paths | Recruiting tools use a read-only root. Path-aware containment rejects traversal, links, junctions and detectable mount crossings. Document reads check regular-file type, link count, open-file identity and the approved fixture hash where required. | In-process checks leave filesystem races and platform-specific mount behavior. Trusted operator ingestion and index persistence have a separate lifecycle. |
| Model tools | The separately launched assistant requires explicit provider opt-in and trusted selection of one reviewed fixture. Its allowlist and strict argument validation gate dispatch. A fixed request scope limits listing, reads and search. Iteration, batch, call and output limits bound model tool use. | Mocked responses verify local enforcement. Live model behavior, provider retention and concurrent workloads remain unverified. |
| Privacy and oversight | Tool payloads, excerpts and diagnostics are minimized or redacted. Candidate output uses filename references and human-review labels. Session state and request tool history stay separate. | Pattern-based redaction can miss unrecognized data. Real candidate processing requires its own retention, deletion and access controls. |
| Input and parsing | Read limits apply before parser execution. PDF encryption and page checks, DOCX ZIP metadata validation, text limits, bounded search snippets and directory scans, and interactive input checks constrain work. | Parsers still run in process. PDF page discovery or extraction and ZIP directory parsing can consume resources before later checks. |

The cumulative review found no weakening of earlier filesystem, authorization,
privacy or size checks in the covered paths. The regressions assert that
forbidden model calls never dispatch, oversized inputs stop before parsing,
private values stay out of output and logs, and authorized operations succeed.
Separate request and session tests and controlled retrieval cases cover privacy,
scoring and order. M2D's read-only comparison recorded 36 documents, 180
unchanged chunk-text hashes and four unchanged ranking queries. M2E preserved
that implementation and exercised the automated suite without rerunning the benchmark.

**Confirmed rendering gap.** A harmless terminal reset sequence survives
`redact_text`. The optional file assistant CLI prints provider answer text
directly. Before enabling it in a shared terminal, strip terminal control
characters at the display boundary while preserving normal line breaks, and add
a mocked-provider output regression. This gap has no demonstrated impact on
filesystem authorization. Broader concurrency, filesystem race, parser worker
and live provider verification remain open.

## Dependency results and remediation

`pip-audit 2.10.1` queried PyPI for the installed runtime (145 distributions,
eight distinct advisories), the lightweight CI profile (39 pins, zero
findings), and direct runtime constraints (13 pins, four findings also present
in the runtime). No packages were skipped. The runtime inventory includes
auxiliary installed packages. Direct pins leave transitives outside their scan.
No fixed version was listed for any row, and no compatible remediation was
verified. Severity comes from the linked GitHub advisories where available.

| Package and affected inventory | PyPI ID | Advisory | Severity |
| --- | --- | --- | --- |
| `chromadb==1.5.9`, runtime and direct | PYSEC-2026-311 | [CVE-2026-45829](https://github.com/advisories/GHSA-f4j7-r4q5-qw2c) | Critical 9.3 |
| `chromadb==1.5.9`, runtime and direct | PYSEC-2026-3814 | [CVE-2026-45833](https://github.com/advisories/GHSA-36p7-vc44-83pf) | Critical 9.4 |
| `chromadb==1.5.9`, runtime and direct | PYSEC-2026-3815 | [CVE-2026-45831](https://github.com/advisories/GHSA-xph7-9rjv-w5fr) | High 8.8 |
| `chromadb==1.5.9`, runtime and direct | PYSEC-2026-3813 | [CVE-2026-45830](https://github.com/advisories/GHSA-2wm9-hf6c-p5cr) | High 8.8 |
| `orjson==3.13.0`, runtime | PYSEC-2026-4403 | [CVE-2026-111182](https://github.com/advisories/GHSA-8w9h-qcf8-jg86) | Unknown |
| `orjson==3.13.0`, runtime | PYSEC-2026-4404 | [CVE-2026-111186](https://github.com/advisories/GHSA-gxwc-9pfr-x84p) | Unknown |
| `orjson==3.13.0`, runtime | PYSEC-2026-4405 | [CVE-2026-111189](https://github.com/advisories/GHSA-xx49-6mph-j9xm) | Unknown |
| `orjson==3.13.0`, runtime | PYSEC-2026-4406 | [CVE-2026-120506](https://github.com/advisories/GHSA-x24x-6cph-g679) | Unknown |

For all four ChromaDB advisories, keep server endpoints unexposed and hold
publication while the direct-pin gate fails. The findings concern server
authorization, while this demo uses an embedded persistent client. This
review did not establish exploitability of that client. Evaluate a vendor
patch or compatible replacement with owner approval. Validate
`langchain-chroma` compatibility, persistent-index readability and ranking
with isolated synthetic fixtures.

For all four orjson advisories, hold deployed runtime use pending a supported
fix or a validated resolution that removes the affected package. The installed
ChromaDB metadata requires `orjson>=3.9.12`. Resolve and audit the candidate
runtime on Linux and Windows and verify serialization and retrieval before
adopting a replacement. The advisories describe native processing issues.
Application reachability remains unverified.

## Secret scan and publication gates

Local Gitleaks 8.30.1 reported zero suspected secrets in both the publication
working tree and reachable Git history. It included tracked examples, docs and
notebook text, including saved outputs. Image-embedded data, opaque binaries
and history absent from the clone remain outside this assurance.

The [engineering checks](engineering-checks.md#dependency-and-secret-scans)
describe repeatable commands and how findings and scan failures block CI.
Before M2F publication, agree on dependency remediation, re-audit the installed
runtime and both pinned inventories, and repeat the secret and dual-mode
quality checks. Hosted workflow execution remains pending. Keep the portfolio
demo synthetic-only with no untrusted public uploads. Isolated parser workers
with enforced resource quotas are prerequisites for accepting those uploads.
