# Intelligent Talent Matching V2

Intelligent Talent Matching is an evidence-driven recruitment-assistance workspace for a synthetic portfolio demonstration. Search local resumes, inspect the text behind each assessment, compare shortlisted candidates, and prepare focused interviews. The core application runs locally after setup and requires no API key or paid subscription.

![Streamlit overview with synthetic search examples, a Start a search action, and explanations of the two evidence groups](docs/images/overview.png)

## What it demonstrates

- **Local retrieval.** The verified synthetic corpus has 36 candidate documents and 180 indexed chunks. MiniLM produces 384-dimensional embeddings. FAISS CPU performs exact squared-L2 search, and SQLite stores source and chunk metadata.
- **Evidence-first matching.** The matcher interprets mandatory and optional criteria, assesses cited passages, and ranks candidates deterministically. Bounded encoder reuse and single-gap evidence expansion improve the local workflow while preserving the original discovery and semantic-scoring inputs.
- **Stateful review.** LangGraph and a deterministic fallback share the same orchestration. The seven-section Streamlit workspace supports search, source inspection, comparison, focused interviews, refinement, and evaluation. A pending or unsuccessful update preserves the last successful search.
- **Engineering verification.** Cross-platform engineering and security workflows cover the lightweight profile. The M8 baseline contained 407 distinct automated tests. M9 added two pinned-model ingestion regressions. The M6 extension contains 48 scenarios and 58 isolated synthetic fixture documents.

## Architecture and scoring

The ingestion CLI parses the trusted synthetic corpus, chunks by section, embeds locally, and publishes a validated FAISS/SQLite generation. The matcher consumes structured requirements, opens the selected generation for each search, and keeps eligibility and ranking under deterministic application control. Streamlit and both CLI surfaces use that same matcher. [Architecture diagrams](docs/agent_architecture.md)

Accepted Policy 2.0 weights are **50% mandatory alignment**, **15% optional alignment**, **20% experience**, and **15% semantic relevance**. When a component is inapplicable, its weight is redistributed across the applicable components. Mandatory evidence review is independent of the numerical score. **Supported evidence** means the retrieved evidence supports the mandatory criteria. **Evidence review** identifies criteria that need further review, including missing, uncertain, conflicting, or insufficient evidence. Scores express heuristic textual alignment. Hiring decisions remain with a human reviewer. [Policy 2.0](docs/scoring-policy.md) · [Engineering decisions](docs/engineering-decisions.md)

## Quick start

Use Python 3.11 and the [Windows x64 CPU installation guide](docs/installation.md) to create a clean environment, install the pinned dependencies, and acquire the exact MiniLM snapshot. With that environment active and the model cached:

```shell
python resume_rag.py --model-revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
python -m streamlit run app.py --server.address 127.0.0.1
```

Open the local address printed by Streamlit, normally `http://127.0.0.1:8501`. In **Overview**, load the **Python backend** example and submit it on **Search**. Review both shortlist groups, open a candidate's evidence, and compare two returned candidates. The [three-to-five-minute demo](docs/demo-walkthrough.md) includes narration and a clarification example.

## Evaluation and performance

| Evidence | Archived observation |
| --- | --- |
| [M5 encoder reuse](docs/retrieval-performance.md#m5b-resource-ownership-and-failure-handling) | Warm median latency fell **70.2%** for identical queries and **67.0%** for distinct queries on the measured workstation. Matching output was exactly equal across six historical synthetic jobs. Fresh-process improvement and production throughput remain unestablished. |
| [M5 retrieval and C11](docs/retrieval-performance.md#m5c-bounded-candidate-evidence) | Historical combined macro Recall@10 was **72.22%** and supported macro Recall@10 was **9.72%**. Single-gap expansion supplied C11's qualifying passage at retrieval rank 51 while retaining the discovery pool. |
| [M6 correctness and clarification](docs/evaluation-methodology.md#m6c-post-discovery-regression-verification) | Frozen controls found **0/41** false mandatory support, **0/44** supported-group contamination, and **5/5** clarification checks. The 48 new synthetic scenarios split into 30 development and 18 held-out. Original held-out conversation success was **3/4**. Post-discovery correction verification was **4/4**. |

These results describe small, synthetic panels with machine-authored judgments. The original held-out artifact is preserved, and the correction replay measures a known regression. Independent human validation and real-world hiring performance remain unestablished. [Evaluation methodology](docs/evaluation-methodology.md)

## Security and responsible use

The portfolio demonstration uses the included synthetic data. The recruiter interface has no real candidate upload or raw resume browser. Read boundaries, redaction, and resource limits remain in force. Conversation state stays in memory for the current session. The **separate OpenAI file-assistant demo** requires explicit enablement and credentials and is limited to approved synthetic fixtures. Standard searches need neither that integration nor an external inference call. [Security release review](docs/security-release-review.md)

## Verification and roadmap

Run both engineering modes with `python -B scripts/quality.py test graph` and `python -B scripts/quality.py test fallback`. Streamlit AppTests use the pinned runtime. Lightweight CI explicitly skips them when Streamlit is absent. The [release verification](docs/release-verification.md) describes the fresh Windows installation and isolated index, Linux coverage, security checks, and remaining limits.

See the [application guide](docs/application-guide.md), [engineering checks](docs/engineering-checks.md), and [V2 release notes](docs/release-notes-v2.md). M7 retrieval and optional LLM experiments are deferred to V3. Broader retrieval coverage, independent evaluation, narrated accessibility review, and production trust-boundary hardening remain future work.
