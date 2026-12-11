
# Intelligent Talent Matching

> An explainable AI-powered talent-matching system combining retrieval-augmented generation, semantic search, deterministic validation and conversational agentic workflows.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_AI-1C3C3C)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)
![FAISS CPU](https://img.shields.io/badge/FAISS_CPU-Exact_Vector_Search-F4A261)
![OpenAI](https://img.shields.io/badge/OpenAI-API-412991?logo=openai&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![RAG](https://img.shields.io/badge/Architecture-RAG-5271FF)
![Status](https://img.shields.io/badge/Status-Active_Development-blue)

## Overview

Matching unstructured candidate profiles against complex job requirements involves more than semantic similarity or a single LLM-generated recommendation.

A reliable matching system needs to retrieve relevant evidence, identify explicit requirements, validate candidate eligibility, produce explainable rankings and support iterative refinement.

Intelligent Talent Matching explores these challenges through a hybrid matching architecture that combines probabilistic semantic retrieval with deterministic business rules.

The system deliberately separates retrieval, validation, scoring and conversational orchestration, ensuring that candidate rankings remain inspectable rather than being delegated entirely to a language model.

## Engineering Highlights

| Capability | Implementation |
|------------|----------------|
| Document ingestion | PDF, DOCX, TXT and Markdown |
| Document processing | Deterministic parsing and section-aware chunking |
| Embedding model | all-MiniLM-L6-v2 |
| Retrieval | Exact FAISS CPU search with local SQLite evidence |
| Retrieval | Semantic similarity and candidate-level aggregation |
| Requirement validation | Deterministic skills and experience checks |
| Ranking | Explainable weighted scoring |
| Agent orchestration | LangGraph stateful workflows |
| Model integration | Optional OpenAI API and function calling |
| Evaluation | Manually curated golden dataset |
| User interface | Streamlit and command-line interfaces |

### Project at a Glance

| Metric | Current Scope |
|--------|---------------|
| Synthetic candidate profiles | 36 |
| Sample job descriptions | 6 |
| Supported document formats | 4 |
| Ranking dimensions | 3 |
| Evaluation metrics | 5 |
| Existing agent test methods | 9 |

These figures describe the current repository scope rather than real-world hiring accuracy or production performance.

## Table of Contents

- [Problem Statement](#problem-statement)
- [System Architecture](#system-architecture)
- [Core Capabilities](#core-capabilities)
- [Technology Stack](#technology-stack)
- [Retrieval and Matching Pipeline](#retrieval-and-matching-pipeline)
- [Explainable Ranking](#explainable-ranking)
- [Agentic Workflow](#agentic-workflow)
- [Engineering Decisions](#engineering-decisions)
- [Evaluation Framework](#evaluation-framework)
- [Security and Responsible AI](#security-and-responsible-ai)
- [Getting Started](#getting-started)
- [Example Workflows](#example-workflows)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [Technical Documentation](#technical-documentation)
- [Limitations and Future Development](#limitations-and-future-development)

## Problem Statement

Conventional resume-matching approaches often rely on keyword filtering or opaque AI-generated scores.

Keyword matching can miss semantically relevant experience, while purely LLM-driven ranking can introduce inconsistent reasoning, unsupported conclusions and difficulty reproducing results.

This project investigates an alternative approach:

- Retrieve relevant evidence from unstructured candidate documents.
- Preserve contextual information during document processing.
- Validate explicit requirements independently of semantic similarity.
- Aggregate retrieved evidence at the candidate level.
- Produce transparent, inspectable ranking signals.
- Support conversational refinement without sacrificing deterministic validation.
- Measure retrieval behaviour against a controlled evaluation dataset.

The system presents résumé evidence for human review. Reviewers make the final hiring decision.

## System Architecture

The system separates document ingestion, retrieval, business validation, scoring and agent orchestration into distinct components.

```mermaid
flowchart TD
    A[Candidate Documents]
    B[Document Processing]
    C[Resume Metadata Extraction]
    D[Section-Aware Chunking]
    E[Local Embedding Model]
    F[(FAISS vectors and SQLite evidence)]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F

    G[Job Description]
    H[Requirement Extraction]
    I[Semantic Retrieval]
    J[Candidate Aggregation]
    K[Deterministic Validation]
    L[Explainable Ranking]
    M[LangGraph Agent]
    N[Streamlit UI]
    O[CLI]

    G --> H
    H --> I
    F --> I
    I --> J
    H --> K
    J --> K
    K --> L
    L --> M
    M --> N
    M --> O
```

### Architectural Responsibilities

| Component | Responsibility |
|-----------|----------------|
| Document tools | Reading, inspecting and processing supported file formats |
| Resume parser | Deterministic metadata and section extraction |
| Ingestion pipeline | Chunking, embedding and vector-index construction |
| Vector store | Persistent storage and semantic retrieval |
| Matching engine | Candidate aggregation, validation and scoring |
| LangGraph agent | Intent routing and conversational state management |
| Evaluation engine | Measuring retrieval quality and matching latency |
| Presentation layer | Streamlit and command-line interaction |

The matching engine remains independently executable without the conversational interface.

This separation makes the core ranking behaviour easier to inspect, test and evaluate.

## Core Capabilities

### Multi-Format Document Processing

The ingestion pipeline supports:

- PDF documents.
- Microsoft Word documents.
- Plain-text files.
- Markdown files.

The deterministic parser extracts candidate information including:

- Candidate name.
- Technical skills.
- Estimated years of experience.
- Education.
- Professional experience.
- Projects.
- Certifications and other recognised resume sections.

### Section-Aware Document Chunking

Rather than treating each resume as a single unstructured text block, the pipeline preserves logical document sections before generating embeddings.

Recognised sections are retained as contextual units, with larger sections divided into smaller chunks where required.

This improves the interpretability of retrieved evidence.

### Semantic Retrieval

The retrieval layer uses locally generated Sentence Transformers embeddings.
FAISS CPU searches the 384-dimensional vectors with exact squared L2 distance.
SQLite stores the source and section evidence for each vector.

The system can retrieve relevant resume evidence based on semantic similarity between job requirements and candidate experience.

Local embedding generation removes the requirement for external embedding API credentials.

### Deterministic Requirement Validation

Semantic relevance alone is not sufficient to establish candidate eligibility.

The matching engine independently evaluates recognised requirements such as:

- Explicit technical skills.
- Minimum years of experience.
- Must-have versus optional requirements.
- Known skill aliases.

Candidates that fail identified mandatory requirements remain visible, with their failed conditions explicitly represented.

### Explainable Candidate Ranking

Candidate-level ranking combines multiple inspectable signals rather than relying on a single AI-generated score.

The system exposes:

- Matched skills.
- Missing mandatory requirements.
- Relevant resume excerpts.
- Experience-related signals.
- Semantic similarity.
- Deterministic ranking explanations.

### Conversational Agentic Workflows

The LangGraph-based agent supports:

- Initial candidate searches.
- Multi-turn requirement refinement.
- Candidate comparisons.
- Ranking explanations.
- Candidate-specific interview questions.
- Structured matching reports.

Conversation state is maintained between interactions.

### Optional LLM Integration

OpenAI function calling is available in the separate synthetic file demo. Each request uses an explicitly selected resume and read-only tools. See [model-directed tool safety](docs/agent_architecture.md#model-directed-tool-safety) for the access policy and execution limits.

Core indexing, deterministic matching and supported fallback workflows can run without an OpenAI API key.

## Technology Stack

| Category | Technologies |
|----------|--------------|
| Language | Python |
| Agent orchestration | LangGraph |
| AI tooling | LangChain |
| Model integration | OpenAI API |
| Embedding generation | Sentence Transformers |
| Embedding model | all-MiniLM-L6-v2 |
| Vector search and metadata | FAISS CPU and SQLite |
| Retrieval architecture | RAG and semantic search |
| Document processing | PyPDF, python-docx |
| User interface | Streamlit |
| Evaluation | Python-based golden-dataset evaluation |
| Testing | unittest, pytest-compatible tests |
| Configuration | python-dotenv |

## Retrieval and Matching Pipeline

### 1. Document Ingestion

Supported resume files are read and converted into structured textual representations.

The parser extracts metadata and identifies logical sections before the documents enter the embedding pipeline.

### 2. Section-Aware Chunking

Resume sections are retained where possible to preserve meaningful boundaries.

Oversized sections are split into smaller chunks.

Each chunk maintains its association with the original candidate document.

### 3. Embedding Generation

The ingestion pipeline uses the local embedding model:

```text
sentence-transformers/all-MiniLM-L6-v2
```

Resume chunks are embedded locally and persisted as float32 vectors with
corpus-relative SQLite metadata.

### 4. Requirement Extraction

A job description is analysed to identify relevant matching criteria.

Recognised requirements are subsequently used by the deterministic matching engine.

### 5. Semantic Retrieval

Relevant resume chunks are retrieved from the vector index using semantic similarity.

This retrieves evidence rather than immediately assigning a final candidate ranking.

### 6. Candidate Aggregation

Retrieved chunks are grouped by their source resume.

This converts document-level evidence into candidate-level matching signals.

### 7. Eligibility Validation

The engine applies deterministic checks against recognised mandatory skills and minimum experience requirements.

Eligibility is tracked separately from the numerical matching score.

### 8. Candidate Ranking

Candidates are ranked using a weighted combination of semantic relevance, skills and experience.

Eligible candidates are prioritised ahead of candidates that fail mandatory conditions.

```mermaid
flowchart LR
    A[Job Description] --> B[Requirement Extraction]
    B --> C[Semantic Retrieval]
    C --> D[Relevant Resume Chunks]
    D --> E[Candidate Aggregation]
    E --> F[Requirement Validation]
    F --> G[Weighted Scoring]
    G --> H[Explainable Results]
```

## Explainable Ranking

The ranking engine uses a transparent heuristic rather than a trained hiring prediction model.

### Scoring Model

```text
match_score =
    0.50 * semantic_score
  + 0.35 * skill_score
  + 0.15 * experience_score
```

| Ranking Signal | Weight | Purpose |
|----------------|--------|---------|
| Semantic similarity | 50% | Measures contextual relevance to the job description |
| Skill alignment | 35% | Measures alignment with recognised technical requirements |
| Experience | 15% | Represents experience-related matching signals |

### Eligibility Versus Relevance

A high semantic score does not automatically establish eligibility.

For example, a candidate may have substantial experience in related backend technologies while missing a mandatory programming language.

The matching architecture distinguishes these two questions:

1. How relevant is the candidate's profile?
2. Does the candidate satisfy the recognised mandatory requirements?

```mermaid
flowchart TD
    A[Retrieved Candidate]
    B[Semantic Relevance]
    C[Skill Alignment]
    D[Experience Signal]
    E[Weighted Match Score]
    F[Mandatory Requirement Checks]
    G{Eligible?}
    H[Eligible Candidate Ranking]
    I[Ineligible Candidate Ranking]
    J[Explainable Results]

    A --> B
    A --> C
    A --> D
    B --> E
    C --> E
    D --> E
    A --> F
    F --> G
    G -->|Yes| H
    G -->|No| I
    E --> H
    E --> I
    H --> J
    I --> J
```

The numerical score is a configurable engineering heuristic, not a probability of candidate suitability or hiring success.

## Agentic Workflow

The conversational layer uses LangGraph to coordinate stateful candidate exploration.

Rather than replacing the matching engine, the agent orchestrates interactions around deterministic retrieval and ranking.

### Supported Agent Operations

| Operation | Behaviour |
|-----------|-----------|
| Search | Execute a candidate search against current requirements |
| Refine | Update requirements and rerun matching |
| Compare | Compare previously retrieved candidates |
| Explain | Describe ranking signals and eligibility results |
| Interview questions | Generate candidate-specific screening questions |
| Exit | Complete the conversational workflow |

### Agent State Machine

```mermaid
flowchart TD
    START([Start])
    Intent{Identify Intent}
    ParseJD[Parse Job Description]
    Requirements[Extract or Update Requirements]
    Search[Search Resume Index]
    Rank[Rank Candidates]
    Analyse[Analyse Results]
    Report[Generate Report]
    Compare[Compare Candidates]
    Explain[Explain Rankings]
    Questions[Generate Interview Questions]
    Feedback[User Feedback]
    END([End])

    START --> Intent
    Intent -->|Search| ParseJD
    ParseJD --> Requirements
    Intent -->|Refine| Requirements
    Requirements --> Search
    Search --> Rank
    Rank --> Analyse
    Analyse --> Report
    Intent -->|Compare| Compare
    Intent -->|Explain| Explain
    Intent -->|Interview Questions| Questions
    Compare --> Feedback
    Explain --> Feedback
    Questions --> Feedback
    Report --> Feedback
    Feedback -->|Continue| Intent
    Feedback -->|Finish| END
    Intent -->|Exit| END
```

The agent maintains conversation state, allowing subsequent interactions to build upon previous matching results.

The assistant exposes read-only filesystem tools for authorized documents:

- list_files
- read_file
- search_in_file

The Streamlit and matching-agent tools resolve paths under the repository's resume directory. The separate OpenAI file demonstration reads only reviewed synthetic fixtures with matching content hashes. The [filesystem access policy](docs/agent_architecture.md#filesystem-access) describes the roots and known limitations.

[Agent Architecture Documentation](docs/agent_architecture.md)

## Engineering Decisions

### 1. Hybrid Matching Instead of LLM-Only Ranking

A language model can interpret natural language but may produce inconsistent or unsupported ranking decisions.

This system combines:

- Probabilistic semantic retrieval.
- Deterministic skill matching.
- Explicit eligibility validation.
- Transparent scoring.

This provides a clearer boundary between AI-assisted interpretation and application-level business rules.

The current hybrid matching implementation should not be confused with hybrid vector and lexical retrieval. BM25 and reciprocal-rank fusion are potential future extensions.

### 2. Section-Aware Chunking Instead of Uniform Splitting

Resume documents contain structured information such as skills, experience, education and projects.

Preserving these boundaries helps retain contextual meaning during retrieval.

Uniform text splitting is simpler but can separate technical evidence from the surrounding professional context.

The implementation uses section-aware processing before subdividing larger sections.

### 3. Local Embeddings Instead of External Embedding APIs

The project uses locally generated embeddings.

Benefits include:

- No external embedding API credentials required.
- Reduced dependency on third-party embedding services.
- Reusable local vector indexes.
- Greater control over the document-ingestion pipeline.

Trade-offs include model download requirements, local computational overhead and cold-start latency.

### 4. Candidate Aggregation Instead of Chunk-Level Ranking

Vector search retrieves individual document chunks.

However, the application needs to compare candidates rather than isolated paragraphs.

The matching engine aggregates retrieved evidence by candidate before calculating ranking signals.

### 5. Explicit Eligibility Checks

A candidate's overall relevance and mandatory requirement satisfaction represent different concepts.

Separating them prevents high semantic similarity from automatically overriding recognised mandatory criteria.

This also makes failed requirements visible to the user.

### 6. Inspectable Scoring Instead of Black-Box Predictions

The ranking model uses explicit weighted signals.

This makes ranking behaviour easier to inspect and modify during experimentation.

The weights are heuristic and have not been trained or validated against real hiring outcomes.

### 7. Stateful Orchestration Instead of Independent Prompts

Conversational refinement requires knowledge of previous searches and candidate results.

LangGraph maintains workflow state and supports different interaction paths without requiring every operation to be implemented as an independent LLM prompt.

### 8. Optional Language Model Dependency

Core document indexing and matching functionality can execute without external language-model access.

This provides a deterministic fallback path and makes the central matching behaviour more reproducible.

## Evaluation Framework

The project includes a manually curated golden dataset for evaluating matching behaviour against expected candidate sets.

The evaluation pipeline executes representative job descriptions through the matching engine and compares retrieved candidates with the expected results.

```mermaid
flowchart LR
    A[Golden Dataset]
    B[Job Descriptions]
    C[Expected Candidates]
    D[Matching Engine]
    E[Actual Rankings]
    F[Evaluation Metrics]
    G[Evaluation Report]

    A --> B
    A --> C
    B --> D
    D --> E
    E --> F
    C --> F
    F --> G
```

### Evaluation Metrics

| Metric | Description |
|--------|-------------|
| Top-1 hit rate | Fraction of jobs where the highest-ranked candidate is expected |
| Top-3 hit rate | Fraction of jobs with at least one expected candidate in the top three |
| Top-5 recall | Average proportion of expected candidates retrieved within five results |
| Top-10 recall | Average proportion of expected candidates retrieved within ten results |
| Average matching latency | Mean wall-clock matching execution time |

### Evaluation Dataset

The repository includes synthetic job descriptions across multiple engineering domains:

- Full-stack engineering.
- Python backend engineering.
- Java backend engineering.
- Data engineering.
- Machine learning.
- DevOps and platform engineering.

Expected candidate sets are manually defined in:

[evaluation_data/golden_dataset.json](evaluation_data/golden_dataset.json)

### Running the Evaluation

Build the resume index:

```bash
python resume_rag.py
```

Execute the evaluation:

```bash
python evaluation.py
```

The evaluation script reports aggregate metrics and individual job-level matching results.

Measured evaluation values are generated by the implementation rather than hardcoded.

### Evaluation Boundaries

The dataset is synthetic and manually curated.

These metrics are intended to support controlled regression testing and retrieval experiments.

They do not establish real-world recruitment accuracy, fairness or predictive hiring performance.

## Security and Responsible AI

The architecture deliberately distinguishes probabilistic AI operations from deterministic application decisions.

| Concern | Current Approach |
|---------|------------------|
| Ranking transparency | Explicit scoring weights and matching signals |
| Unsupported recommendations | Deterministic requirement validation |
| Evidence traceability | Relevant resume excerpts |
| External embedding dependency | Local embedding generation |
| API credentials | Environment-based configuration |
| Reproducibility | Synthetic documents and golden-dataset evaluation |
| Mandatory requirements | Independently tracked eligibility |
| LLM availability | Optional integration and deterministic fallback |

### Responsible AI Boundaries

This project uses synthetic candidate documents for controlled engineering experimentation.

It is not intended to serve as an autonomous recruitment decision system.

The current implementation does not establish:

- Real-world fairness or bias mitigation.
- Regulatory compliance for employment decisions.
- Production-grade personal-data protection.
- Comprehensive prompt-injection resistance.
- Production identity and access management.
- Validated automated hiring decisions.

Any real-world deployment would require additional security, privacy, accessibility, fairness and human-review controls.

## Getting Started

### Prerequisites

- Git.
- Python 3.11.
- pip.
- Internet access for the initial dependency and embedding-model downloads.

An OpenAI API key is optional for the supported deterministic matching workflows.

### 1. Clone the Repository

```bash
git clone https://github.com/kamakshimathu/Intelligent_Talent_Matching.git

cd Intelligent_Talent_Matching
```

### 2. Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv

.\.venv\Scripts\Activate.ps1
```

macOS or Linux:

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt -c constraints-runtime.txt
```

### 4. Configure Optional OpenAI Integration

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

macOS or Linux:

```bash
cp .env.example .env
```

The synthetic file demo requires `OPENAI_FILE_DEMO_ENABLED=1` and a nonblank `OPENAI_API_KEY` in the local environment or `.env`. It creates an OpenAI client only after opt-in, credential, and document-selection checks pass. To run an explicitly scoped query:

```shell
python llm_file_assistant.py --document resume_john_doe.txt "Which technical skills are listed?"
```

Never commit API credentials or private environment configuration.

Enabled inference sends the redacted query and selected synthetic evidence to the configured provider. Keep real candidate information out of the demo. See [privacy and human review](docs/agent_architecture.md#privacy-and-human-review) for data handling and retention.

### 5. Build the Resume Index

```bash
python resume_rag.py
```

This reads the synthetic corpus and builds a validated generation under
`faiss_index/`. It uses a locally cached
`sentence-transformers/all-MiniLM-L6-v2` snapshot. If the snapshot is missing,
obtain the approved revision in the local Hugging Face cache before building.

Rebuild after changing the corpus. The build activates a complete generation
after validation. Use `python resume_rag.py --activate GENERATION` to select
an earlier validated generation. See [index operation and security boundaries](docs/faiss-migration.md).

### 6. Execute a Matching Query

```bash
python job_matcher.py "Senior backend engineer with 5+ years experience in Python, FastAPI, AWS and PostgreSQL"
```

The matching engine retrieves candidate evidence, validates recognised requirements and produces ranked results.

### 7. Start the Conversational Agent

```bash
python matching_agent.py
```

Alternatively, execute a one-shot query:

```bash
python matching_agent.py "Find candidates with React and 3+ years experience"
```

### 8. Launch the Streamlit Application

```bash
streamlit run app.py
```

Open the local URL provided by Streamlit.

The interface supports conversational candidate exploration and access to the exposed tool demonstrations.

### Optional Offline Execution

After the embedding model has been downloaded and cached, Hugging Face offline mode can be enabled.

Windows PowerShell:

```powershell
$env:HF_HUB_OFFLINE = "1"
```

macOS or Linux:

```bash
export HF_HUB_OFFLINE=1
```

Offline execution depends on the required model files already being available locally.

## Example Workflows

### Candidate Search

Example input:

```text
Find backend engineers with Python, PostgreSQL and AWS
experience, with a minimum of five years of experience.
```

The matching workflow retrieves relevant evidence, applies recognised requirements and produces candidate rankings.

### Requirement Refinement

```text
Make AWS optional and prioritise PostgreSQL experience.
```

The agent maintains conversational state and updates the active requirements.

### Candidate Comparison

```text
Compare the top three candidates.
```

The conversational workflow compares previously retrieved candidates using available matching evidence.

### Ranking Explanation

```text
Explain why the highest-ranked candidate was selected.
```

The agent provides explanations based on the ranking signals and requirement checks.

### Interview Question Generation

```text
Generate screening questions for the top candidate.
```

The agent supports candidate-specific interview preparation based on the available profile information.

These prompts illustrate the intended interaction patterns. Actual responses depend on the indexed documents, recognised requirements and active agent configuration.

## Testing

The repository includes automated unit tests for conversational matching behaviour.

### Existing Test Coverage

The current agent test suite covers:

- Requirement extraction during search.
- Multi-turn requirement refinement.
- Candidate comparison.
- Ranking explanations.
- Candidate-specific interview questions.
- Conversation exit behaviour.
- Optional requirement handling.
- Filesystem tool exposure.
- Unknown tool dispatch handling.

### Run Unit Tests

```bash
python -m unittest tests.test_matching_agent -v
```

The existing suite uses a mocked matcher. For the pinned quality-check environment, Linux and Windows CI configuration, and commands that exercise LangGraph and fallback separately, see [Engineering checks](docs/engineering-checks.md).

The test module is also compatible with pytest environments:

```bash
pytest tests/test_matching_agent.py
```

Install pytest separately if it is not available in your environment.

### Run Retrieval Evaluation

```bash
python resume_rag.py

python evaluation.py
```

Unit tests and retrieval evaluation serve different purposes.

Unit tests validate defined application behaviour, while the evaluation framework measures matching results against the controlled golden dataset.

## Project Structure

```text
Intelligent_Talent_Matching/
├── app.py
├── fs_tools.py
├── llm_file_assistant.py
├── resume_parser.py
├── resume_rag.py
├── job_matcher.py
├── matching_agent.py
├── evaluation.py
├── generate_sample_docs.py
├── requirements.txt
├── .env.example
├── .gitignore
│
├── docs/
│   └── agent_architecture.md
│
├── evaluation_data/
│   └── golden_dataset.json
│
├── job_descriptions/
│   ├── data_engineer.txt
│   ├── devops_platform.txt
│   ├── full_stack.txt
│   ├── java_backend.txt
│   ├── machine_learning.txt
│   └── python_backend.txt
│
├── notebooks/
│   └── rag_experiments.ipynb
│
├── resumes/
│   └── Synthetic candidate documents
│
└── tests/
    └── test_matching_agent.py
```

### Module Responsibilities

| Module | Responsibility |
|--------|----------------|
| app.py | Streamlit conversational interface |
| fs_tools.py | Structured filesystem tools |
| llm_file_assistant.py | Optional OpenAI function-calling demonstration |
| resume_parser.py | Deterministic resume metadata extraction |
| resume_rag.py | Document ingestion, chunking, embeddings and indexing |
| job_matcher.py | Retrieval, candidate aggregation, eligibility and ranking |
| matching_agent.py | LangGraph conversational orchestration |
| evaluation.py | Golden-dataset matching evaluation |
| generate_sample_docs.py | Synthetic document generation |

Generated artifacts such as local environment configuration, Python caches and the persisted vector index should remain outside version control.

## Technical Documentation

| Resource | Description |
|----------|-------------|
| [Agent Architecture](docs/agent_architecture.md) | LangGraph state machine and conversational workflow |
| [Matching Engine](job_matcher.py) | Candidate retrieval and deterministic ranking |
| [Ingestion Pipeline](resume_rag.py) | Document processing and vector-index construction |
| [Resume Parser](resume_parser.py) | Metadata and section extraction |
| [Evaluation Framework](evaluation.py) | Retrieval-quality and latency measurements |
| [Golden Dataset](evaluation_data/golden_dataset.json) | Expected candidate sets |
| [RAG Experiments](notebooks/rag_experiments.ipynb) | Retrieval experimentation notebook |
| [Agent Tests](tests/test_matching_agent.py) | Automated conversational workflow tests |

## Limitations and Future Development

This repository is an actively evolving applied AI engineering project.

### Current Limitations

- The document corpus and evaluation dataset are synthetic.
- Skill recognition depends on a defined alias list.
- Mandatory requirement detection is wording-dependent.
- Experience extraction is approximate.
- Image-only PDF documents are not processed through OCR.
- The ranking weights are heuristic rather than learned.
- Local embedding-model initialisation can introduce cold-start latency.
- Lexical retrieval, reciprocal-rank fusion and cross-encoder reranking are not currently implemented.
- The evaluation dataset does not establish real-world hiring accuracy or fairness.
- The Streamlit interface is a lightweight demonstration rather than a production application.
- Production security, privacy and compliance controls require further development.

### Development Roadmap

#### Retrieval and Ranking

- [ ] Add BM25 lexical retrieval.
- [ ] Implement vector and lexical retrieval fusion.
- [ ] Explore reciprocal-rank fusion.
- [ ] Evaluate cross-encoder reranking.
- [ ] Improve ambiguous requirement extraction.

#### Evaluation and Reliability

- [ ] Expand the golden dataset with more challenging near-miss cases.
- [ ] Publish reproducible baseline evaluation results.
- [ ] Compare retrieval strategies against the same evaluation dataset.
- [ ] Expand parser, ingestion and matching test coverage.
- [ ] Verify the GitHub Actions workflow on hosted Linux and Windows runners.
- [ ] Improve dependency reproducibility.

#### AI Safety and Observability

- [ ] Strengthen filesystem tool boundaries.
- [ ] Introduce adversarial document and prompt-injection tests.
- [ ] Explore structured model-output validation.
- [ ] Add workflow tracing and operational metrics.
- [ ] Investigate fairness and bias evaluation approaches.

#### Application Experience

- [ ] Improve the candidate comparison interface.
- [ ] Introduce structured score breakdowns and evidence views.
- [ ] Containerise the application.
- [ ] Explore a hosted demonstration using synthetic data.

These items represent potential development directions rather than claims of existing functionality.

## Author

**Kamakshi Mathu**

Senior Software Engineer specialising in full-stack development, backend architecture, applied AI and intelligent automation.

[GitHub](https://github.com/kamakshimathu) · [LinkedIn](https://www.linkedin.com/in/kamakshi-mathu)
