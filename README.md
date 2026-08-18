# Intelligent Talent Matching

Status: Active Development

An evolving AI talent-matching system for matching job descriptions against a
synthetic resume corpus. The project combines RAG, section-aware resume parsing,
local embeddings, ChromaDB retrieval, deterministic must-have validation,
explainable ranking, evaluation against a golden dataset, and a LangGraph-based
conversational workflow.

The core idea is deliberately hybrid: probabilistic retrieval finds relevant
resume evidence, while deterministic validation checks explicit requirements
such as skills and minimum experience. Candidate scores are not delegated to a
single LLM call.

## Problem Statement

Resume matching is easy to demo with a chatbot, but harder to make inspectable.
A useful matching system needs to retrieve relevant evidence from unstructured
profiles, normalize candidate-level signals, enforce hard requirements, and
explain why one candidate ranked above another.

This repository explores that shape of system on a controlled synthetic dataset.
It is not production hiring software and should not be treated as a validated
decision system.

## Why This Architecture Exists

The architecture separates responsibilities that are often collapsed into one
prompt:

- File tools read and inspect resume files in multiple formats.
- The parser extracts stable metadata and resume sections deterministically.
- Section-aware chunks preserve resume structure before embedding.
- ChromaDB stores local vector embeddings for semantic retrieval.
- The matcher aggregates retrieved chunks back to candidates.
- Deterministic rules validate must-have skills and experience.
- Explainable scoring keeps semantic, skill, and experience signals visible.
- The LangGraph agent adds multi-turn refinement, comparison, ranking
  explanations, and interview-question generation without replacing the
  deterministic matcher.

This makes the system easier to test, debug, and extend than a single-step LLM
ranking prompt.

## Current Capabilities

- Reads `.txt`, `.md`, `.pdf`, and `.docx` resume files.
- Parses candidate name, skills, estimated years of experience, education, and
  logical resume sections.
- Creates section-aware chunks and splits only large sections.
- Uses `sentence-transformers/all-MiniLM-L6-v2` embeddings.
- Persists a local ChromaDB resume index.
- Retrieves semantically relevant resume sections for a job description.
- Performs exact skill matching with a known skill alias list.
- Applies must-have validation for identified skills and minimum experience.
- Produces candidate-level rankings with matched skills, failed requirements,
  relevant excerpts, and deterministic reasoning.
- Evaluates matching behavior against a manually curated golden dataset.
- Provides a LangGraph conversational agent for searching, refining
  requirements, comparing candidates, explaining rankings, and generating
  screening questions.
- Includes a lightweight Streamlit chat UI.

## Architecture Overview

```text
Resume files
  -> fs_tools.py
  -> resume_parser.py
  -> section-aware chunks
  -> local embedding model
  -> ChromaDB vector store
  -> semantic retrieval
  -> candidate aggregation
  -> deterministic skill and experience validation
  -> explainable candidate ranking
  -> LangGraph conversational workflow / CLI / Streamlit UI
```

The persisted vector store is a generated local artifact. Rebuild it with
`resume_rag.py` after changing the sample resumes.

## Key Design Decisions

**Section-aware chunking**

Resumes already contain meaningful sections such as summary, skills,
experience, projects, education, and certifications. Preserving those sections
before splitting gives retrieval results that are easier to inspect.

**Local embeddings**

The RAG pipeline uses a local Sentence Transformers model. No OpenAI API key is
required to build the resume index or run deterministic matching.

**Candidate aggregation**

Vector search returns chunks, but the product surface needs candidates. The
matcher groups retrieved chunks by resume before scoring.

**Hybrid matching**

Semantic search is useful for fuzzy relevance, but explicit technologies matter
for role fit. The matcher combines vector retrieval with exact skill checks and
minimum-experience validation.

**Explainable heuristic scoring**

The score is a readable heuristic, not a trained model:

```text
match_score =
  0.50 * semantic_score
+ 0.35 * skill_score
+ 0.15 * experience_score
```

Eligibility is tracked separately from the numeric score. Candidates that fail
must-have checks are not silently discarded, but eligible candidates rank ahead
of ineligible candidates.

**LLM use is optional**

The `llm_file_assistant.py` demo requires an OpenAI API key for function
calling. The RAG matcher and the deterministic fallback path in the LangGraph
agent can run without one.

## Evaluation Approach

`evaluation.py` runs each job description in `evaluation_data/golden_dataset.json`
through the matcher and computes:

- Top-1 hit rate
- Top-3 hit rate
- Top-5 recall
- Top-10 recall
- Average matching latency

The golden dataset is manually curated from the synthetic resumes. These metrics
are useful regression checks for this controlled corpus, but they should not be
interpreted as real-world hiring accuracy.

Run:

```powershell
python evaluation.py
```

## Project Structure

```text
Intelligent_Talent_Matching/
  app.py                              Streamlit chat UI
  fs_tools.py                         Structured file read/list/write/search tools
  llm_file_assistant.py               Optional OpenAI function-calling file assistant
  resume_parser.py                    Deterministic resume metadata and section parser
  resume_rag.py                       Resume ingestion, chunking, embeddings, Chroma persistence
  job_matcher.py                      Hybrid retrieval, validation, and candidate ranking
  matching_agent.py                   LangGraph conversational matching workflow
  evaluation.py                       Golden dataset evaluation script
  generate_sample_docs.py             Regenerates sample PDF/DOCX resumes
  requirements.txt                    Python dependencies
  docs/agent_architecture.md          LangGraph state-machine documentation
  evaluation_data/golden_dataset.json Expected strong matches for evaluation jobs
  job_descriptions/                   Synthetic job descriptions
  notebooks/rag_experiments.ipynb     Experiment notebook
  resumes/                            Synthetic demo resumes
  tests/                              Unit tests for the matching agent
```

Generated local artifacts such as `.env`, `__pycache__/`, `.pytest_cache/`, and
`chroma_db/` should not be committed.

## Setup / Local Run

These commands assume Windows PowerShell from the repository directory.

1. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Optional: configure OpenAI credentials for the file-assistant demo:

   ```powershell
   Copy-Item .env.example .env
   ```

   Then edit `.env` locally. Do not commit it.

4. Build or rebuild the resume index:

   ```powershell
   python resume_rag.py
   ```

5. Run a matching query:

   ```powershell
   python job_matcher.py "Senior backend engineer with 5+ years experience in Python, FastAPI, AWS, PostgreSQL and Kubernetes"
   ```

6. Run the conversational agent:

   ```powershell
   python matching_agent.py
   ```

   One-shot mode is also supported:

   ```powershell
   python matching_agent.py "Find candidates with React and 3+ years experience"
   ```

7. Run the Streamlit UI:

   ```powershell
   streamlit run app.py
   ```

If the embedding model is already cached and you are working offline, this can
avoid Hugging Face network retries:

```powershell
$env:HF_HUB_OFFLINE = "1"
```

## Testing

Run the unit tests:

```powershell
python -m unittest tests.test_matching_agent -v
```

The same test file is pytest-compatible:

```powershell
pytest tests/test_matching_agent.py
```

Run the evaluation suite after the ChromaDB index exists:

```powershell
python resume_rag.py
python evaluation.py
```

## Current Limitations

- The resume and job-description data are synthetic and controlled.
- Skill extraction uses a fixed alias list.
- Must-have detection is deterministic and wording-dependent.
- Experience extraction is approximate.
- There is no OCR for image-only PDFs.
- There is no BM25, reciprocal-rank fusion, or cross-encoder reranking yet.
- The heuristic score is not trained on hiring outcomes.
- Local embedding model cold-start can add noticeable latency.
- Fairness, bias, privacy, and compliance controls are not production-ready.

## What I'm Exploring Next

- Adding lexical retrieval and reciprocal-rank fusion alongside vector search.
- Trying cross-encoder reranking for final candidate ordering.
- Expanding the golden dataset with harder near-miss cases.
- Improving requirement parsing for ambiguous job descriptions.
- Adding richer evaluation reports for failed must-have checks.
- Separating demo data generation from core runtime dependencies.
