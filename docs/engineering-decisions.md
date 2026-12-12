# Engineering decisions

The engineering owner accepted these policies on 11 December 2026. Implementation and verification are tracked in the [development roadmap](development-roadmap.md).

## ADR-001 — Support Python 3.11

- **Status** Accepted
- **Decision date** 11 December 2026
- **Context** The baseline used Python 3.11.9, and the repository lacks a declared supported runtime.
- **Approved decision** Python 3.11 is the supported runtime.
- **Rationale** A defined runtime gives developers and CI a common compatibility target.
- **Architectural implications** Setup, dependency resolution, tooling, and packaging must support Python 3.11.
- **Relevant milestones** M1, M9.
- **Future verification** Confirm the interpreter version and run the documented checks from a clean Python 3.11 environment.

## ADR-002 — Support Linux and Windows in CI

- **Status** Accepted
- **Decision date** 11 December 2026
- **Context** Development began on Windows and the original CI target was Linux. Path handling and dependency behavior can differ by platform.
- **Approved decision** CI must support both Linux and Windows.
- **Rationale** Test both supported platforms, including platform-specific filesystem behavior.
- **Architectural implications** Use a two-platform CI matrix with reproducible setup and tests that respect platform semantics.
- **Relevant milestones** M1, M2, M9.
- **Future verification** Require successful Python 3.11 jobs on Linux and Windows, including relevant filesystem policy tests on each platform.

## ADR-003 — Keep the OpenAI file assistant separate and restricted

- **Status** Accepted
- **Decision date** 11 December 2026
- **Context** The optional file assistant has its own tool loop. The audit found that tool dispatch lacks filesystem authorization boundaries.
- **Approved decision** Keep the OpenAI file assistant as a separate, restricted demonstration.
- **Rationale** A dedicated demonstration can show tool calling while keeping document permissions outside the matching workflow.
- **Architectural implications** Maintain a separate entry point. Use synthetic inputs, authorize tools and paths in application code, bound data returned to the provider, and default to read-only operations.
- **Relevant milestones** M2, M7, M9.
- **Future verification** With a mocked provider, verify that the matching workflow does not invoke this assistant and that assistant tools respect path, operation, and output limits.

## ADR-004 — Require explicit enablement for external AI

- **Status** Accepted
- **Decision date** 11 December 2026
- **Context** Core matching has a local path. External AI introduces additional data transfer, credential, and cost considerations.
- **Approved decision** External AI calls are optional and must be explicitly enabled.
- **Rationale** Users can run local workflows without accidentally transmitting data or incurring provider charges.
- **Architectural implications** Provider access defaults to off. Require explicit enablement and the applicable approval before sending data. Preserve deterministic local operation when external AI is disabled or unavailable.
- **Relevant milestones** M2, M7, M9.
- **Future verification** Confirm zero provider calls by default and test approved opt-in, unavailable provider, and disabled-provider behavior through a mock boundary.

## ADR-005 — Clarify ambiguous mandatory skills

- **Status** Accepted
- **Decision date** 11 December 2026
- **Context** The baseline turns incidental or overlapping skill mentions into mandatory criteria.
- **Approved decision** Clarify ambiguous skill requirements before enforcing them as mandatory.
- **Rationale** Clarification reduces unwarranted exclusions and records what the user intended.
- **Architectural implications** Represent unresolved criteria explicitly in the shared requirements contract. Eligibility may enforce a clarified criterion after confirmation.
- **Relevant milestones** M3, M4, M6.
- **Future verification** Test incidental mentions, overlapping aliases, negation, and alternatives. Confirm that ambiguous criteria cannot exclude candidates before clarification.

## ADR-006 — Link skill evidence to its source and qualify confidence

- **Status** Accepted
- **Decision date** 11 December 2026
- **Context** The baseline reduces some evidence to skill matches and prose, obscuring provenance and uncertainty.
- **Approved decision** Candidate skill evidence must link to its source and include confidence and limitations. Present confidence as a calibrated probability only when validation supports that interpretation.
- **Rationale** Reviewers need to inspect the basis and strength of each skill claim, including gaps in the available evidence.
- **Architectural implications** Carry source references, an interpretable confidence description, and evidence limitations through the shared contract into reports. Preserve missing-evidence and confirmed-absence states.
- **Relevant milestones** M3, M4, M6, M8.
- **Future verification** Check that reviewers can locate source evidence, weak or missing evidence is qualified, and unvalidated confidence values are never presented as probabilities.

## ADR-007 — Group mandatory requirement gaps for evidence review

- **Status** Accepted
- **Decision date** 11 December 2026
- **Context** The baseline mixes candidates who satisfy mandatory requirements with candidates lacking supporting evidence in one shortlist.
- **Approved decision** Candidates missing mandatory requirements must appear in a separate evidence-review section.
- **Rationale** A dedicated section makes gaps visible while preserving an opportunity for a human reviewer to inspect them.
- **Architectural implications** Return structured eligibility outcomes and expose an evidence-review section in the result views. Explain each outstanding mandatory criterion and use the same eligibility contract across entry points.
- **Relevant milestones** M3, M4, M8.
- **Future verification** Test that every displayed candidate with a mandatory gap appears in the review section, with its criterion and evidence state visible.

## ADR-008 — Measure performance before setting latency targets

- **Status** Accepted
- **Decision date** 11 December 2026
- **Context** The saved timing covers six queries and has no controlled cold/warm protocol or component timings.
- **Approved decision** Measure performance baselines before establishing latency targets.
- **Rationale** Comparable measurements help choose targets that reflect the runtime, corpus, and expected workload.
- **Architectural implications** Instrument repeatable cold and warm runs, record the environment and workload, and capture stage timings before proposing numerical targets.
- **Relevant milestones** M5, M6, M7.
- **Future verification** Review reproducible measurements under documented conditions and trace each proposed target to the baseline evidence.

## ADR-009 — Reserve final hiring authority for human reviewers

- **Status** Accepted
- **Decision date** 11 December 2026
- **Context** The current implementation includes hiring-oriented labels derived from heuristic scores.
- **Approved decision** Final hiring authority remains exclusively with a human reviewer.
- **Rationale** Retrieval, screening, and eligibility evidence can inform a decision. A human reviewer must assess the evidence and make the final determination.
- **Architectural implications** Return evidence and review status. Remove autonomous hiring outcomes and avoid presenting relevance scores as hiring probabilities.
- **Relevant milestones** M2, M3, M8, M9.
- **Future verification** Inspect payloads, UI, traces, and exported reports for automatic hiring outcomes. Confirm the workflow leaves the final decision to the reviewer.

## ADR-010 — Require evaluation evidence for advanced retrieval

- **Status** Accepted
- **Decision date** 11 December 2026
- **Context** The current six-job evaluation provides limited evidence about retrieval trade-offs.
- **Approved decision** Implement advanced retrieval techniques only when evaluation evidence justifies them.
- **Rationale** Additional retrieval stages introduce operational and latency costs. A measured failure mode provides a basis for deciding whether the change adds value.
- **Architectural implications** Require a measured gap, a testable hypothesis, and a comparable held-out evaluation before adopting lexical retrieval, fusion, or reranking.
- **Relevant milestones** M5, M6, M7, M9.
- **Future verification** Review the experiment record for baseline comparison, quality and latency effects, eligibility regressions, and an explicit adoption or deferral decision.

## ADR-011 — Use exact FAISS CPU retrieval with SQLite evidence

- **Status** Accepted
- **Decision date** 11 December 2026
- **Context** The active ChromaDB dependency chain had unresolved advisories. The local synthetic corpus has 180 chunks and uses 384-dimensional MiniLM embeddings.
- **Approved decision** Use CPU FAISS `IndexFlatL2`, SQLite metadata, the existing embedding model, and the existing distance-to-relevance mapping. Keep execution local and preserve the historical ChromaDB artifacts.
- **Rationale** Exact search fits the current corpus. NumPy-only retrieval was considered. FAISS also supports future retrieval experiments if ADR-010's evidence requirement is met.
- **Architectural implications** Store portable float32 vectors and source-linked metadata in immutable generations. Validate before activation and reconstruct the native search index from validated vectors. Keep matching policy in the matcher. Persist evidence without pickle.
- **Relevant milestones** M2E.2, M2F, M5, M6.
- **Future verification** Verify the 36-document corpus, 180 chunks, score semantics, synthetic benchmark, native library scope, and security scans on Python 3.11. Validate activation and rollback on Windows and Linux.

## ADR-012 — Assess evidence before scoring requirement alignment

- **Status** Accepted on 13 December 2026 for the synthetic portfolio application under the engineering owner's delegated authority.
- **Context** Legacy keyword, metadata, and agent-side checks could credit negated skills, related technologies, and undocumented experience. Duplicate chunks could increase the semantic component.
- **Decision** Keep the matcher-owned evidence-first [scoring policy](scoring-policy.md) and the existing weights of 50% mandatory skills, 15% optional skills, 20% experience, and 15% semantic relevance. Redistribute weights over applicable components. Mandatory evidence-review grouping is independent of semantic relevance.
- **Rationale** Source-linked assessments allow reviewers to trace requirement gaps, inspect qualifications, and interpret component contributions.
- **Architectural implications** The agent, existing Streamlit report, and evaluator consume matcher output. Scores represent heuristic textual alignment. Human reviewers retain every hiring decision. This acceptance authorizes the synthetic demonstration only. Real candidate processing and production deployment remain outside the approved scope.
- **Evaluation evidence** M6 used small machine-authored synthetic panels without independent human annotations. The original held-out run identified a duration-clarification defect. M6C restored the saved explicit priority when an explicit scope correction resolved the ambiguity, verified the corrected turn after discovery, and preserved the original held-out result. The frozen controls remained at 0/41 false mandatory support, 0/44 supported-group contamination, and 5/5 clarification checks. [Original held-out result](evidence/m6b-held-out.json) · [Post-discovery verification](evidence/m6c-post-correction.json)
- **Remaining limitations** Free-text vocabulary and duration interpretation remain limited. Initial discovery, lookahead, and single-gap expansion bound evidence availability. Historical supported recall stays at 9.72% on the six-job panel. Independent hiring-quality validation and production-scale performance estimates remain open.
- **Relevant milestones** M3D–M3F and M6.
- **Future verification** Require independent annotations and broader retrieval, interpretation, and ranking validation for any future proposal beyond the synthetic application.
