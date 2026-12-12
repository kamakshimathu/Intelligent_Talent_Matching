# M6 synthetic evaluation labeling guide

M6 labels observable job fit, source evidence, and interaction outcomes independently. The frozen extension uses fictional source passages written for controlled edge cases. Every judgment and fixture is machine-authored. Independent human review has yet to take place. A held-out case is a reserved synthetic test case. Its result cannot establish hiring accuracy, fairness, or production suitability. Human reviewers retain hiring authority. [Engineering decisions](engineering-decisions.md)

## Document and passage relevance

| Grade | Document example for a Java payment-service role | Passage example for a 24-month Java service criterion |
| --- | --- | --- |
| 0, irrelevant | A resume solely about desk reservations | A date range for unrelated purchasing work |
| 1, partially relevant | Someone who used Java in a classroom exercise | A coursework or skill-list mention that supplies context only |
| 2, relevant | A developer with direct Java service work in parcel tracking | Attributable Java service work with unclear tenure |
| 3, strongly relevant | A developer who built and operated Java payment services | An attributable, exact 30-month claim about building Java services |

Use grades 2 and 3 for binary relevance. Grade 1 contributes graded gain. For passage retrieval, a direct denial can be strongly relevant to deciding a criterion. An explicit denial earns zero support for that criterion. Strong document relevance can coexist with mandatory review. Assess relevance from the complete controlled fixture before considering discovery depth or application output.

## Criterion judgments

| Dimension | How to label |
| --- | --- |
| Mandatory criterion support | Assign `supported` when the cited text establishes the active criterion at the declared scope. A single qualifying member can satisfy a resolved flat alternative. |
| Optional alignment | Use the same evidence standard and record optional priority. A gap in an optional skill leaves mandatory eligibility unaffected. |
| Scoped experience duration | Record the criterion ID and month threshold. An exact attributable claim at the threshold supports it. An exact below-threshold claim is `insufficient`. An unrelated role, an approximate report, or a year-only window alone leaves scoped duration uncertain. |
| Contradicted evidence | Use `contradicted` for an explicit denial covering the criterion within the same scope. Cite the denial. |
| Conflicting evidence | Use `conflicting` for credible positive and negative statements or incompatible duration claims in overlapping scopes. Cite both sides. |
| Uncertainty and evidence coverage | Use `uncertain` for suggestive evidence, ambiguous attribution, or unclear dates. Use `not_found` when the inspected source contains no pertinent evidence. Missing coverage is an observation about the source. It cannot establish absence of the qualification. |
| Unsupported vocabulary and unjudged cases | Use `unassessable` for a clear criterion outside the evidence rules. Reserve `unknown` for judgments deliberately withheld. Neither permits confirmed support. |
| Clarification | Record unresolved criterion IDs with clarification priority. Assess active candidates only after resolution when the ambiguity prevents scoring. Keep any interim preview distinct. |
| Attribution | Use a direct, third-party, training, or mixed label when the source determines who acted and in what context. For example, “Other developers deployed AWS resources” supports third-party attribution. |

Store a normalized criterion ID and applicable priority along with the document ID, cited passage ID, and available spans. Spans are zero-based, end-exclusive character positions within the fixture passage. Full-sentence spans are appropriate for the short authored excerpts. Each citation belongs to the judged document. For multi-source support, list all passages the judgment requires. Keep duplicate text out of the required citation set. Candidate display names may collide and must never identify judgments.

## Conversational outcomes

Write the expected intent, observable outcome, and only the checks relevant to each turn. Use stable document IDs in selection order. An ambiguous name should produce an invalid request and preserve the active result. Grounded explanations should expose the judged criterion, document, and passage together. Interview judgments specify permitted normalized topics and required criteria that the question set should address. A question about a gap can count as coverage. Record explicit requirement changes and the expected active or pending state after refinement, clarification, failure, empty search, or reset. Isolation requires checking both sessions. [Conversation contract](conversation.md)

No label describes demographic suitability or protected characteristics. Label changes require an explicit rationale, version, and updated hashes before another evaluation. Matcher disagreement alone is insufficient grounds to change a label. [Evaluation methodology](evaluation-methodology.md)
