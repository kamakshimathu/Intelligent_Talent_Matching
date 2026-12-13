# Intelligent Talent Matching development roadmap

This roadmap follows the Milestone 0 audit of commit `f2b7eb0`. Finding IDs retain their audit meaning. Each ID has one remediation owner below. Cross-milestone checks appear in the dependencies and acceptance criteria. The [engineering decisions](engineering-decisions.md) establish approved policies whose implementation remains tracked here.

## Audit finding ownership

| Milestone | Findings owned | Focus |
| --- | --- | --- |
| M0 | Audit of all findings | Historical evidence and initial verification |
| M1 | OPS-01, TEST-01 | Governance, reproducible environments, and test infrastructure |
| M2 | SEC-01, SEC-02, SEC-03, SEC-04 | Filesystem boundaries, model-mediated access, privacy, and input limits |
| M3 | AG-05, R-01, R-02 | Skill and experience evidence, eligibility, and shortlist ordering |
| M4 | AG-01, AG-02, AG-03, AG-04, AG-06, AG-07, AG-08, REL-02 | Candidate references, explanations, interview coverage, and failed turns |
| M5 | R-03, PERF-01, REL-01 | Retrieval coverage, runtime reuse, and index publication |
| M6 | EV-01, EV-02 | Labeled cases, metrics, provenance, and regression gates |
| M7 | No new audit finding | Deferred to V3 after portfolio release |
| M8 | UX-01 | Structured results, evidence inspection, error feedback, and accessibility |
| M9 | DOC-01 | Documentation accuracy and final release verification |

## M0 — Engineering audit and baseline verification (completed)

- **Objective** Establish a reference point for correctness, security, retrieval, and performance.
- **Audit findings** All IDs in the ownership table originated in M0.
- **Dependencies** Existing Python 3.11.9 environment, synthetic corpus, persisted index, and local baseline files.
- **In scope** Read-only source inspection, controlled regression probes, unit test runs, and read-only inspection of ingestion and persisted metadata.
- **Out of scope** Implementation, live provider calls, index rebuilds, and publication of candidate data.
- **Acceptance criteria** Inventory the architecture, reproduce the reported issues, and verify that baseline and index files remain unchanged.
- **Required test evidence** Nine existing tests passed in each execution mode. The read/parse/chunk pass yielded 36 documents and 180 chunks. Read-only metadata inspection found 180 persisted embedding records. Quality and latency figures came from the saved synthetic evaluation.
- **Documentation deliverables** Completed engineering audit and preserved `baseline-evaluation.txt` and `baseline-dependencies.txt`.

## M1 — Engineering foundation and governance (completed)

- **Objective** Establish repository instructions and the verification workflow for later milestones.
- **Audit findings** OPS-01, TEST-01.
- **Dependencies** M0 and the approved Python 3.11 and Linux/Windows policies. [PR #1](https://github.com/kamakshimathu/Intelligent_Talent_Matching/pull/1) merged at `c56df0cc6d108bd0339f1506c29d863ccbc43ae1`.
- **In scope** M1A established governance and audit ownership. M1B preserved the baseline and recorded the accepted architecture decisions. M1C adds direct application constraints, a pinned unit-test environment, Linux and Windows CI, Ruff, syntax checks, graph and fallback commands, and SHA-256 validation. Feature regressions belong to the milestones that fix them.
- **Out of scope** Functional changes, application test edits, index rebuilds, and deployment. Full runtime locks, dependency and secret scanning, and integration coverage remain follow-up work under OPS-01 and TEST-01.
- **Acceptance criteria** The documentation and evidence checks pass, the unit-test profile installs without model or index dependencies, and both hosted jobs pass under ADR-001 and ADR-002.
- **Required test evidence** Local Windows Python 3.11.9 verified installation of all 39 CI pins and passed `pip check`, syntax validation, blocking Ruff, 9/9 tests in each runner, and evidence verification. `actionlint` passed. The [PR #1 workflow](https://github.com/kamakshimathu/Intelligent_Talent_Matching/actions/runs/48820626789) passed on Windows and Linux.
- **Documentation deliverables** [Repository instructions](../AGENTS.md), this roadmap, the [baseline manifest](evidence/baseline/manifest.json), the [evaluation report](evaluation-report.md), the [decision record](engineering-decisions.md), and [engineering checks](engineering-checks.md).

## M2 — Security and privacy containment (merged)

M2A implements SEC-01's [read-only filesystem authorization boundary](agent_architecture.md#filesystem-access). M2B addresses SEC-02 with [single-document scope, strict argument validation, and execution budgets](agent_architecture.md#model-directed-tool-safety), verified against mocked provider responses. M2C addresses SEC-03 for the synthetic demo through [minimized outputs and provider payloads, sanitized diagnostics, session isolation, and human review](agent_architecture.md#privacy-and-human-review). M2D addresses SEC-04 with [bounded reads, parser preflight checks, bounded search and listing, and input validation](agent_architecture.md#local-resource-limits). The read-only historical corpus check preserved all 36 documents, section names, and 180 chunk-text hashes. Live-model behavior, production privacy controls, and parser-worker isolation remain open. Record deletion from the persistent index depends on M5.

- **Objective** Enforce least privilege and define data boundaries before any hosted demo or use of real candidate records.
- **Audit findings** SEC-01, SEC-02, SEC-03, SEC-04.
- **Dependencies** M1 governance and approved policies ADR-003, ADR-004, and ADR-009.
- **In scope** Keep the OpenAI file assistant separate and restricted. Authorize file operations at the filesystem boundary, default to read-only, require explicit enablement for external AI, bound tool outputs, redact diagnostics, and replace automated hiring labels with human review language. Define permitted data access, retention, and provider transfer for any approved deployment.
- **Out of scope** Public deployment, real candidate records, and live external AI calls without approval.
- **Acceptance criteria** Every exposed operation has positive and negative authorization coverage. Model outputs and document instructions cannot widen access. Unauthorized writes are denied, external AI is disabled by default, and invalid input produces bounded structured errors. Sensitive fixture fields stay out of traces, and final hiring authority stays with the human reviewer.
- **Required test evidence** Filesystem policy tests for scope and link boundaries, mocked-provider tests with untrusted document content, and privacy and authorization checks for exposed results.
- **Documentation deliverables** Data-flow and trust-boundary description, tool permission matrix, and synthetic-demo privacy policy.

M2E adds pinned dependency and secret scans and a separate blocking CI
workflow. The [combined security review](security-review.md) records
dependency advisories that block publication and the verification required
for M2F. The demo remains synthetic-only with no untrusted public uploads.
M2E defers parser worker isolation and OS quotas because the demo uses reviewed
fixtures. Isolated parsing with memory, CPU, wall-clock, and concurrency
limits is required before supporting untrusted uploads.

M2E.2 replaces the active ChromaDB dependency chain with local FAISS CPU
and SQLite under ADR-011. The [migration record](faiss-migration.md) describes
generation validation, dependency verification, and the isolated evaluation.
M2 merged through PR #2 at `7ade27829f822c8c595b8f1c12b701a5d97fac56`
after the Windows scanner compatibility fix and successful hosted quality and
security checks. The [release review](security-release-review.md) records the
native-library findings and separate deployment prerequisites. M5 retains
ownership of retrieval performance, runtime reuse, and broader index lifecycle work.

## M3 — Shared requirements, evidence, eligibility, and ranking correctness

- **Objective** Apply one deterministic candidate policy across the matcher, agent, and evaluator.
- **Audit findings** AG-05, R-01, R-02.
- **Dependencies** M1 and M2. ADR-005, ADR-006, and ADR-007 govern requirement ambiguity, evidence, and review grouping.
- **In scope** Introduce structured requirements and evidence, span-aware alias resolution, explicit unknown states, stable candidate IDs, dated experience rules, source references with confidence and limitations, and tie rules. Apply the shared policy before shortlist truncation and expose the separate evidence-review group.
- **Out of scope** New retrieval models, LLM ranking, and UI redesign.
- **Acceptance criteria** CLI and agent agree on eligibility and order for identical inputs. Optional skills never block eligibility or cause premature exclusion. Ambiguous criteria require clarification before becoming mandatory. Skill evidence is source-linked and qualified, and candidates missing mandatory requirements appear separately for evidence review.
- **Required test evidence** Real scoring and truncation exercised with controlled retrieval results, plus parser and requirements regressions for aliases, ambiguous criteria, tenure gaps, unknowns, and ties.
- **Documentation deliverables** Requirements and evidence schema, ranking order, eligibility policy, and worked examples with source references.

M3A implements the shared [structured requirements contract](requirements-contract.md).
The conversational agent passes the validated requirements to the matcher
separately from the retrieval text. Optional skills stay outside the mandatory
check. M3B adds span-aware alias
matching, localized priority cues, unresolved alternatives, and normalized
overall and skill-specific durations. M3C implements source-linked
[candidate evidence assessment](candidate-evidence.md), including separate
skill, overall duration and skill-specific duration observations based on
retrieved chunks. M3D implements [scoring policy 2.0](scoring-policy.md), which
uses this evidence for independent mandatory review and transparent component
scores. The policy is proposed pending evaluation and owner acceptance. M3E
implements [document-level aggregation and shared ranking](candidate-ranking.md)
across the full retrieved pool, with separate mandatory evidence groups and
bounded compatibility output. M3F records the [expanded functional evaluation](m3f-evaluation.md)
and keeps ADR-012 proposed. The controlled false-support and clarification gates
block publication. M3G [corrects the attribution and logical-scope defects](m3g-correctness-review.md)
and clears the controlled gates. M3G.1 implements [scoped activity and capability assessment](m3g1-scoped-assessment.md)
for the approved historical interpretations. The broader scoring policy in
ADR-012 remains proposed. M5 owns the observed C11 retrieval coverage gap.
M6 covers broader evaluation design, reviewed labels, and performance measurement.

## M4 — Conversational reliability and explainability

- **Objective** Resolve candidate requests consistently, explain decisions from recorded ranking factors, and recover from failed turns.
- **Audit findings** AG-01, AG-02, AG-03, AG-04, AG-06, AG-07, AG-08, REL-02.
- **Dependencies** M3 structured ranking and stable candidate IDs.
- **In scope** Shared candidate resolution, count and ordinal support, single-candidate and comparative explanations, rank-movement evidence, mandatory interview coverage, input validation, and preservation of the last successful shortlist after a failed refinement.
- **Out of scope** Generative interpretation, production tracing, and frontend redesign.
- **Acceptance criteria** Numeric and word-count comparisons select the same IDs. Single-candidate explanations work with a one-result shortlist. Named interview requests resolve with appended instructions and account for every mandatory criterion. Comparisons identify decisive rank factors. Movement explanations distinguish changes in candidate evidence from changes in the comparison set. Failed turns preserve the last successful requirements and shortlist.
- **Required test evidence** Regression cases for each owned conversation finding in LangGraph and fallback mode, plus invalid-input, dependency-failure, and retry cases.
- **Documentation deliverables** Supported interaction examples, ambiguity handling, and the contract for explanations and failed turns.

M4A adds [shared command parsing and candidate resolution](conversation.md)
for LangGraph and fallback. It selects from M3's returned groups by stable ID,
name, displayed rank, ordinal or bounded top count. M4B explains matcher-owned
ordering through recorded mandatory groups, scores, contributions and citations.
Refinement reports observed differences between returned snapshots and the
limits of attributing movement. M4C generates bounded interview questions from
recorded criterion assessments, honors recognized topic restrictions, and
reports mandatory coverage. M4D stages search and refinement updates atomically,
keeps clarification separate, and preserves the active result on failed turns.
Valid zero-result searches replace the active shortlist.

## M5 — Retrieval performance and index reliability

- **Objective** Make retrieval measurable and keep a working index available during rebuilds and failures.
- **Audit findings** R-03, PERF-01, REL-01.
- **Dependencies** M3 for stable IDs and query contracts. Confirm approval for an isolated rebuild, hardware and concurrency profiles, and the benchmark protocol. Coordinate the protocol with M6 without waiting for its full evaluation suite.
- **In scope** Retain meaningful role text, measure candidate coverage by retrieval depth, reuse model and versioned store resources, validate collection identity, and stage index publication with rollback. Measure a performance baseline before establishing latency targets under ADR-008.
- **Out of scope** Replacing the historical index, adding BM25 or reranking, and asserting improvements from unmatched timings.
- **Acceptance criteria** Sequential queries use one model initialization per intended process lifetime. Report cold and warm timings and candidate recall by depth under a fixed configuration. Identical inputs produce stable chunk IDs. A failed build leaves the prior index queryable and a concurrent reader sees a complete index version.
- **Required test evidence** Constructor lifecycle and invalidation checks, fixed-corpus retrieval probes, cold and warm latency measurements, and isolated index integration tests for interrupted builds, wrong collection or model, and concurrent reads.
- **Documentation deliverables** Index manifest, isolated rebuild and rollback instructions, and performance measurement protocol. The M3G.1 diagnostic found the qualifying C11 passage at chunk rank 51 with a test retrieval depth of 40. Retain that case as a coverage probe.

M5A establishes the [offline performance and retrieval coverage baseline](retrieval-performance.md).
It reproduces C11 as a passage retrieval gap in an already discovered document.
M5B retains one pinned query encoder per process and keeps full index
validation on each request. M5C adopts bounded single-gap expansion after
recovering C11 with unchanged discovery, semantic scoring, and historical
per-job recall. The depth-only controls remain reproducible, and the
index lifecycle probes use temporary roots.

## M6 — Evaluation engineering

- **Objective** Measure retrieval, relevance ranking, eligibility, and conversation independently with reproducible quality gates.
- **Audit findings** EV-01, EV-02.
- **Dependencies** M3 policy definitions and M4 conversation contracts. Use M5's benchmark protocol and index manifest for comparable final runs. Label design can begin before M5 is complete.
- **In scope** Preserve the six original cases. Add graded relevance, hard negatives, no-match jobs, eligibility judgments, and multi-turn scenarios. Produce machine-readable runs with commit, dependencies, model revision and settings, corpus and index identity, and timings.
- **Out of scope** Real-world hiring accuracy or fairness claims and tuning against held-out cases.
- **Acceptance criteria** Hand-calculated fixtures validate retrieval recall, precision, ranking-sensitive measures, and eligibility error rates. Per-case results identify the failing layer. A deliberate regression fails an approved CI gate, and a clean rerun reproduces deterministic fixture metrics.
- **Required test evidence** Metric unit tests, dataset validation, baseline and candidate run artifacts, and a check that the gate detects a seeded regression.
- **Documentation deliverables** Labeling guide, metric definitions, benchmark methodology, and provenance-backed synthetic evaluation reports.

M6A establishes the [frozen synthetic evaluation extension and layered metrics](evaluation-methodology.md).
The extension separates development and held-out families and checks dataset
integrity, hand-calculated metrics, and deterministic oracle observations.
M6B records application observations and release gates in the
[evaluation methodology](evaluation-methodology.md#m6b-application-evaluation).
M6C completes EV-01 and EV-02 within the synthetic demonstration scope. It
corrects the confirmed scope-clarification defect, preserves the original
held-out result, and verifies the correction with the frozen dataset under a
post-discovery protocol. ADR-012 is accepted for the synthetic portfolio
application after the local correctness gates passed. The remaining limits
include machine-authored judgments without independent human labels, small
synthetic panels, limited requirements and duration interpretation, bounded
discovery and lookahead, single-gap expansion, and low historical supported
recall. Production-scale performance and hiring quality remain unestablished.
M8 completed the Streamlit workspace. M9 prepares the portfolio release
with M7 deferred to V3.

## M7 — Advanced retrieval and optional validated LLM integration

**Deferred to V3 after the portfolio release.** Advanced lexical retrieval,
fusion, reranking, and optional validated LLM experiments are future work.
Measured evaluation gaps must justify each experiment. Deterministic matching
retains authority for eligibility, scoring, and ranking under ADR-010 and
the portfolio-scoped ADR-012 policy. The deferral does not block M8 or the M9
release.

- **Objective** Test targeted improvements when a measured gap justifies their complexity and cost.
- **Audit findings** No new finding. Experiments may address residual gaps evidenced by R-03, EV-01, and EV-02.
- **Dependencies** M2 security controls, M3 deterministic contract, and M5/M6 baseline evidence. ADR-010 gates advanced retrieval on evaluation evidence. Under ADR-004, any external AI calls require explicit enablement and separate approval.
- **In scope** If warranted, test a retrieval change such as lexical search, fusion, or reranking against a documented failure mode. Optional LLM interpretation may propose schema-validated requirements or synthesize grounded evidence while deterministic code retains eligibility and ranking authority.
- **Out of scope** Introducing techniques for portfolio keywords, autonomous decision-making, and unapproved network calls or data transfer.
- **Acceptance criteria** Each experiment declares the gap, target metric, comparison conditions, and allowable latency or cost before implementation. Adopt it only if it meets approved thresholds without eligibility or security regressions. Close the milestone with a documented deferral when the evidence does not justify a change.
- **Required test evidence** Held-out comparisons with the same corpus and conditions for retrieval experiments. Mocked-provider validation of malformed output, groundedness, and deterministic fallback for any approved LLM path.
- **Documentation deliverables** Experiment record, adoption or deferral decision, and any approved model and data-handling contract.

## M8 — Professional application experience

- **Objective** Make shortlist results, evidence, comparisons, and errors usable in Streamlit.
- **Audit findings** UX-01.
- **Dependencies** M2 privacy rules, M3/M4 structured contracts, and M6 closure.
- **In scope** Consistent session rendering, structured scores and eligibility, a separate evidence-review section under ADR-007, source-linked skill evidence under ADR-006, comparisons, actionable error feedback, and a redacted execution trace for synthetic data.
- **Out of scope** Production hiring workflows, real candidate uploads, and ranking-rule changes.
- **Acceptance criteria** Current and historical responses render consistently across reruns. Users can inspect evidence and compare selected candidates by keyboard. Narrow layouts remain readable. Independent sessions preserve their own state, and dependency failures present recoverable error feedback.
- **Required test evidence** Streamlit smoke and session checks, manual keyboard and narrow-layout checks, and a review of trace and error redaction.
- **Documentation deliverables** Demo walkthrough, accessibility checks, and instructions for interpreting scores, evidence, and errors.

M8 is complete after local release verification. The [Streamlit recruitment workspace](application-guide.md) includes structured search, compact evidence and comparison views, interview preparation, and session and evaluation views. M8B verified the polished workspace in Chrome and Edge at desktop and narrow widths, and records the remaining screen-reader limitation. M7 remains deferred to V3. M9 is next for the final README, clean-install documentation, packaging, and portfolio release.

## M9 — Final verification and portfolio release

- **Objective** Verify the portfolio release from a clean checkout and align all public claims with observed behavior.
- **Audit findings** DOC-01. Verify closure or explicitly record deferral of all milestone work before release.
- **Dependencies** M1–M6 and M8 release criteria. The recorded M7 deferral satisfies the milestone disposition for M9. Publishing, hosting, and any external service use require explicit authorization.
- **In scope** Clean Windows and Linux verification, release packaging and a synthetic-only container smoke check where approved, reconciliation of architecture diagrams and prompts, and review of published artifacts and traces.
- **Out of scope** Real candidate data, autonomous hiring, and new feature development.
- **Acceptance criteria** Documented commands and prompts work from a clean environment. CI and synthetic evaluation meet the agreed gates. Release artifacts pass privacy and secret review. Claims about retrieval, ranking, and latency link to the corresponding evidence.
- **Required test evidence** Clean setup and CLI/UI smoke logs, final evaluation and benchmark artifacts, and release and privacy review results.
- **Documentation deliverables** Updated README and architecture guide, final evaluation report, supported configuration, and release checklist.

M9 completes the [portfolio documentation and release verification](release-verification.md). A clean Windows CPU environment acquired the pinned encoder and built an isolated synthetic generation offline. The release record distinguishes that full run from bounded Linux checks. Docker and M7 remain deferred.

## Owner decisions and unresolved dependencies

- **M9** The [installation guide](installation.md) records the verified Windows CPU pins and the scope of Linux verification. A full Linux application run, a release format, and any hosting remain separate follow-up decisions.
- **M2 and M7** Specify the restricted demonstration's allowed operations and data. For any proposed external AI use, approve the provider, permitted data, and cost limits separately.
- **M5 and M6** Approve isolated index rebuilds, benchmark hardware and concurrency, label ownership, and quality gates. Review measured performance before approving latency targets. Preserve the historical baseline while collecting new evidence.
