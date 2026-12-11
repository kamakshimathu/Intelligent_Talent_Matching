# Engineering checks

## Supported runtime and dependency profiles

Use Python 3.11 on Windows or Linux. The initial quality gate runs on both platforms. Clean installs of the full application stack and the hosted matrix are tracked separately from local unit-test verification.

| Boundary | Dependencies |
| --- | --- |
| Conversational runtime | Python standard library, `langgraph` for graph execution, and `python-dotenv` for optional environment loading. The fallback runner also works without LangGraph. |
| Document ingestion | `pypdf`, `python-docx`, and `langchain-text-splitters`. `reportlab` is for generating synthetic PDF fixtures. |
| Retrieval and embeddings | `langchain-huggingface`, `sentence-transformers`, `langchain-chroma`, and `chromadb`. Keep `langchain-community` for the current compatibility imports. |
| Streamlit | `streamlit` and the conversational matching stack. |
| Optional external AI | `openai` and environment-based configuration for the separate file assistant. Approved policy requires explicit enablement. The quality gate makes no provider calls. |
| Development and tests | Ruff for static analysis. The existing suite uses standard-library `unittest` and substitutes a fixed matcher result at the agent-to-matcher boundary. The CI profile includes LangGraph and its dependencies to exercise both runners. |

### Application environment

In a Python 3.11 virtual environment, use the existing pip workflow and constrain direct package versions to the inspected local baseline:

```shell
python -m pip install -r requirements.txt -c constraints-runtime.txt
python -m pip check
```

`requirements.txt` remains the full runtime inventory. `constraints-runtime.txt` pins all direct dependencies. pip resolves their transitive dependencies for the target platform. The historical [dependency snapshot](evidence/baseline/dependencies.txt) is preserved evidence. It includes the original Windows environment and cannot serve as a Linux lock: for example, the inspected Torch package metadata declares CUDA and Triton dependencies on Linux that the Windows snapshot omits. A full transitive runtime lock and a verified Linux CPU/GPU installation policy remain open.

### Quality-check environment

Use a separate Python 3.11 virtual environment and run these commands from the repository root:

```shell
python -m pip install --no-deps --only-binary=:all: -r requirements-ci.txt
python -m pip check
python -B scripts/quality.py native
python -B scripts/quality.py syntax
python -m ruff check .
python -m ruff check . --select I,UP --exit-zero
python -B scripts/quality.py test graph
python -B scripts/quality.py test fallback
python -B scripts/quality.py evidence
```

`requirements-ci.txt` pins Ruff, the LangGraph dependency closure, and FAISS
CPU with NumPy. The backend tests build and reopen temporary generations with
synthetic vectors. They need no model, parser, OpenAI, or UI packages.
`--no-deps` limits installation to the pins, and `pip check` detects missing
or incompatible dependencies. Keep the LangGraph, FAISS, and NumPy versions
aligned with the runtime constraints. Review resolved metadata and platform
markers on Python 3.11 and check installation on both platforms.

## GitHub Actions

The [workflow](../.github/workflows/ci.yml) runs on relevant pull requests and pushes to `main`. It uses Python 3.11 on `ubuntu-latest` and `windows-latest`, a ten-minute timeout per job, read-only repository permissions, and no persistent checkout credentials. It pins checkout and Python setup actions to release commits. It checks dependency compatibility, syntax, Ruff, both test modes, and archived evidence. The native inventory reports the loaded SQLite source ID and feature flags, the FAISS version, and bundled FAISS and NumPy library names, hashes and versions where identifiable. Both hosted jobs passed for the engineering foundation. The cumulative M2 hosted results remain pending. [Foundation PR #1](https://github.com/kamakshimathu/Intelligent_Talent_Matching/pull/1)

## Blocking checks and advisory diagnostics

- Syntax compilation covers repository Python source, tests, and quality tooling without producing bytecode. Ruff blocks on `E4`, `E7`, `E9`, `F`, `B`, and `S` for import and statement errors, Pyflakes diagnostics, common bug patterns, and selected security patterns. The Ruff scan covers Python files. Notebook quality checks remain outside this gate.
- Ruff reports `I` import order and `UP` modernization diagnostics as advisory. The initial scan found five import-order and five modernization diagnostics in existing source. Address them in a scoped cleanup, then consider making those checks blocking. The current gate applies the same rules to existing and new code and leaves runtime behavior intact.
- The test runner disables dotenv loading and Hugging Face online mode, removes relevant credential variables, and verifies the requested mode before discovering tests. The fallback run blocks the LangGraph import. The original conversation tests mock the matcher. Filesystem and model-tool tests use temporary synthetic documents and a mocked OpenAI client. The backend cases exercise FAISS, SQLite, exact distance semantics and activation with small synthetic vectors.
- The evidence check reads the archived [manifest](evidence/baseline/manifest.json) and checks both archived files against the recorded SHA-256 values. The command needs no original untracked files and can run from any working directory.

## Filesystem security tests

Run `python -B scripts/quality.py test graph` and `python -B scripts/quality.py test fallback` to include the filesystem regressions in each mode. To run just those cases, use `python -B -m unittest discover -s tests -p test_filesystem_security.py`. The Windows job covers junctions and alternate data stream syntax. Symlink coverage is required on Linux and can skip on Windows if the runner lacks permission to create links.

Run `python -B -m unittest discover -s tests -p test_llm_tool_safety.py` for model-tool tests only. They inject mocked provider responses and use temporary synthetic files to verify argument validation, request scope, budgets, opt-in, and that forbidden operations never dispatch. The simulated unsafe responses exercise local enforcement. The tests do not measure how a live model responds to instructions embedded in documents.

Run `python -B -m unittest discover -s tests -p test_resource_limits.py -v` for
resource and input validation. The lightweight suite uses actual temporary text
and ZIP fixtures and mocks the optional PDF and DOCX parsers where necessary.
It exercises the real size, page-count, archive, text, search, and listing checks.

For the separate read-only corpus smoke check, use the full application
environment, which includes `pypdf`, `python-docx`, and the text splitter. The
following Python snippet checks discovery, real extraction, section parsing, and
chunking without loading embeddings or opening the vector index:

```python
from fs_tools import RESUMES_ROOT, ReadOnlyFilesystem
from resume_parser import parse_resume
from resume_rag import create_resume_chunks, discover_resume_files

inventory = discover_resume_files()
assert inventory["success"] and len(inventory["files"]) == 36
reader = ReadOnlyFilesystem(RESUMES_ROOT)
chunk_count = 0
for item in inventory["files"]:
    result = reader.read_file(item["path"])
    assert result["success"]
    parsed = parse_resume(result["content"])
    assert parsed["sections"]
    chunk_count += len(create_resume_chunks(parsed, item["path"]))
assert chunk_count == 180
```

The M2D integration checks also used `pypdf.PdfWriter` and
`docx.Document` to create temporary synthetic PDFs and DOCX files in the full
environment. Small configured limits exercised page count, ZIP expansion, ZIP
entry count, and extracted text. The checks verified valid DOCX extraction and
sanitized rejection of malformed files and encrypted PDFs. No fixture changes or
new parser dependencies were needed.

## Dependency and secret scans

Use a fresh Python 3.11 environment for the pinned `pip-audit` tool and its
packaging tools.
Run these PowerShell commands from the repository root. The runtime path is
the installed application environment's package directory. On Linux the
equivalent path is typically `.venv/lib/python3.11/site-packages`.

```powershell
py -3.11 -m venv .venv/security-checks
& ./.venv/security-checks/Scripts/python.exe -m pip install --only-binary=:all: -r requirements-security.txt
& ./.venv/security-checks/Scripts/python.exe -m pip check
& ./.venv/security-checks/Scripts/python.exe -B scripts/security_checks.py dependencies runtime ci direct scanner --site-packages .venv/Lib/site-packages
& ./.venv/security-checks/Scripts/python.exe -B scripts/security_checks.py secrets --gitleaks gitleaks
```

For the secret scan, put Gitleaks 8.30.1 on PATH or supply its executable path
with `--gitleaks`. Check the release archive against the upstream
[SHA-256 list](https://github.com/gitleaks/gitleaks/releases/expanded_assets/v8.30.1)
before extraction. Use a full clone and fetch the refs relevant to the review.
Both scanners return 0 for a completed scan without findings, 1 for findings,
and 2 for an execution or coverage failure. Both nonzero statuses block the
security workflow. Ruff's advisory diagnostics remain informational.

The dependency check queries public PyPI advisories using package names and
versions. It reads installed distributions for the runtime, the pinned
lightweight unit-test profile for CI, exact direct pins for the runtime
constraints, and the installed scanner environment. The direct scan cannot
assess resolved transitives. Hosted CI checks both pinned profiles and the
installed scanner environment. Run the full installed runtime scan separately.
The project has no full platform-specific runtime locks.
[Final security release review](security-release-review.md)

The secret scan runs locally against tracked and non-ignored untracked files
and reachable history. This covers checked-in configuration examples,
documentation and text stored in notebook outputs. UTF-16 working-tree
snapshots with a byte-order mark are converted to UTF-8 in temporary storage.
Reports expose only redacted finding metadata. The default rules run without
repository allowlists. Pattern matches cannot establish the absence of secrets
in images, opaque binaries, ignored local files or refs unavailable to the clone.

The separate [security workflow](../.github/workflows/security.yml) checks
pull requests and pushes to `main` and supports manual runs. It uses read-only
repository permissions and a full checkout for history. It installs the
scanners without application packages or models. The existing Linux and Windows
quality matrix continues to run independently.

## Deferred checks

The [roadmap](development-roadmap.md) tracks the full platform-specific dependency locks, production integration-level security checks, and evaluation gates around ranking and retrieval.
