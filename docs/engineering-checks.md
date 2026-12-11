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
python -B scripts/quality.py syntax
python -m ruff check .
python -m ruff check . --select I,UP --exit-zero
python -B scripts/quality.py test graph
python -B scripts/quality.py test fallback
python -B scripts/quality.py evidence
```

`requirements-ci.txt` pins Ruff and the LangGraph dependency closure, keeping model, index, file-parser, OpenAI, and UI packages out of the unit-test job. `--no-deps` limits installation to the pins, and `pip check` detects missing or incompatible dependencies. Maintain its LangGraph version alongside the runtime constraints. When changing the test dependency profile, review resolved metadata and platform markers on Python 3.11 and check installation on both platforms. Update the active files and keep the historical snapshot immutable.

## GitHub Actions

The [workflow](../.github/workflows/ci.yml) runs on relevant pull requests and pushes to `main`. It uses Python 3.11 on `ubuntu-latest` and `windows-latest`, a ten-minute timeout per job, read-only repository permissions, and no persistent checkout credentials. It pins the checkout and Python setup actions to release commits and caches pip downloads by the CI requirements file. The workflow checks installed dependency compatibility, syntax, Ruff, both test modes, and archived evidence. Hosted execution is pending.

## Blocking checks and advisory diagnostics

- Syntax compilation covers repository Python source, tests, and quality tooling without producing bytecode. Ruff blocks on `E4`, `E7`, `E9`, `F`, `B`, and `S` for import and statement errors, Pyflakes diagnostics, common bug patterns, and selected security patterns. The Ruff scan covers Python files. Notebook quality checks remain outside this gate.
- Ruff reports `I` import order and `UP` modernization diagnostics as advisory. The initial scan found five import-order and five modernization diagnostics in existing source. Address them in a scoped cleanup, then consider making those checks blocking. The current gate applies the same rules to existing and new code and leaves runtime behavior intact.
- The test runner disables dotenv loading and Hugging Face online mode, removes relevant credential variables, and verifies the requested mode before discovering tests. The fallback run blocks the LangGraph import to exercise the application's normal import-failure branch. The nine tests mock the matcher, so passing on both paths establishes the covered conversation behavior only. Parsing, vector retrieval, ranking, real index behavior, and the full application require later integration tests.
- The evidence check reads the archived [manifest](evidence/baseline/manifest.json) and checks both archived files against the recorded SHA-256 values. The command needs no original untracked files and can run from any working directory.

## Deferred checks

The [roadmap](development-roadmap.md) tracks the full platform-specific dependency lock, dependency vulnerability and secret scanning, integration-level security checks, and evaluation gates around ranking and retrieval. The current Ruff security rules inspect source patterns. Dependency vulnerabilities and secret history require separate checks.
