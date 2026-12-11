# Engineering instructions

These instructions apply throughout Intelligent Talent Matching. Follow the approved scope in [the development roadmap](docs/development-roadmap.md) and the policies in [the engineering decisions](docs/engineering-decisions.md).

## Engineering principles

- Prioritize correctness, security, and reproducibility ahead of feature delivery. Prefer simple, maintainable designs and reuse existing contracts where they meet the requirements.
- Keep business rules deterministic. Authority for eligibility and ranking belongs to application code. LLMs may assist with interpretation or synthesis only within an approved scope.
- Use one shared contract for requirements, evidence, eligibility, and ranking across the CLI, agent, UI, and evaluation. Apply final eligibility and ranking to the retrieved candidate pool before truncating the shortlist.
- Clarify ambiguous skill requirements before enforcing them as mandatory. Show candidates missing mandatory requirements in a separate evidence-review section.
- Preserve stable candidate IDs. Link each skill claim to its source and report confidence and limitations. Distinguish missing or uncertain evidence from confirmed absence of a capability. Present confidence as a calibrated probability only when validation supports it.
- Describe match scores as heuristic relevance signals. Never present them as probabilities of hiring success.

## Security and privacy

- Treat user input, candidate documents, and model output as untrusted data. Enforce filesystem authorization in application code independently of model output.
- Default assistant operations to read-only. Require explicit authorization for writes and check the approved destination before writing.
- Keep credentials, secrets, private paths, and sensitive candidate information out of logs and reports. Use synthetic candidate records for portfolio demonstrations.
- Keep the OpenAI file assistant separate and restricted to demonstration use. External AI calls are optional and require explicit enablement and approval. Final hiring authority remains exclusively with a human reviewer.

## Development workflow

1. Inspect the existing implementation and identify affected modules and architectural boundaries. Present a concise implementation plan before editing.
2. Implement only the approved milestone scope. Avoid unrelated refactoring and preserve existing valid behavior and tests.
3. Add regression tests for confirmed defects and update documentation to describe implemented behavior.
4. Run relevant checks and report actual outcomes, including skipped or blocked checks and the boundaries covered by mocks. Reserve claims of success for behavior exercised by suitable checks.
5. Obtain explicit approval before committing, pushing, merging, or creating a pull request.

## Testing standards

- Prefer observable behavior over implementation details. Label unit, integration, regression, evaluation, and manual acceptance evidence so readers can see what was verified.
- Mock external providers and expensive resources at their boundaries. Exercise the business logic under test directly.
- Preserve LangGraph and fallback execution parity. Cover failure paths, invalid inputs, and security policy enforcement.
- Report measured results. Never fabricate evaluation metrics or benchmark gains.

## Retrieval and evaluation

- Preserve `baseline-evaluation.txt`, `baseline-dependencies.txt`, and the [archived baseline evidence](docs/evidence/baseline/manifest.json). Record the source commit, dependency versions, model configuration, dataset and index configuration, and measurement method for new runs.
- Add challenging cases before claiming ranking gains. Measure retrieval quality separately from eligibility correctness, compare performance under equivalent conditions, and measure performance baselines before setting latency targets.
- Require a measured retrieval gap and a testable hypothesis before adding an advanced retrieval method.

## Environment and index safety

- Use Python 3.11 as the supported runtime. CI must support Linux and Windows.
- Obtain approval before installing or upgrading dependencies. Preserve existing ChromaDB artifacts unless the task explicitly authorizes an isolated rebuild.
- Stage and validate a replacement index before retiring a functioning index. Keep the prior index available if validation or publication fails.
