# M3G.1 scoped activity and capability assessment

**Publication verdict: PASS WITH CONDITIONS.** The scoped support and evidence-review gates passed. Publish this milestone as a synthetic demonstration with the assessment limitations below. Keep ADR-012 proposed pending broader validation and owner acceptance. Carry C11 retrieval coverage into M5.

## Requirements and scoring

The [requirements contract](requirements-contract.md) now distinguishes technologies, professional activities, capabilities, and activity-specific duration. It preserves wording, provenance and priority in the same versioned schema. [Evidence rules](candidate-evidence.md) require attributable actions in professional context. Scoped exact duration claims are accepted as self-reports. Qualifying role dates establish only potential upper bounds, with overlapping months counted once.

An unresolved interpretation requires clarification. An unsupported assessment rule yields `unassessable` and zero credit. It remains in the relevant [Policy 2.0](scoring-policy.md) denominator and sends a mandatory criterion to evidence review while other criteria can still contribute. The initial rules cover Java service development, model production deployment and reliable API design. Other capabilities in the approved historical contracts remain visible as unassessable optional criteria. The score measures confirmed textual alignment in retrieved evidence. Final hiring authority remains exclusively with a human reviewer.

## Evaluation and acceptance

The [follow-up artifact](evidence/m3g1-evaluation.json) records model and index provenance, frozen metrics, per-candidate citations and full group ranks. The replay used the existing synthetic FAISS/SQLite generation and cached local encoder. It reproduced the frozen 60 scenarios and six original jobs, with the isolated M2 comparator completing all 66 cases. The approved Java and ML contracts were evaluated against both the original chunks and chunks retrieved with the clarified query. No cutoff, scoring weight or frozen label changed.

| Acceptance measure | Frozen replay | New controlled panel |
| --- | ---: | ---: |
| False mandatory support | 0/41 negative assessments | 0/6 negative fixtures |
| Supported-group contamination | 0/44 returned supported results | 0 false entries among 3 supported results |
| Explicit clarification | 5/5 targeted cases | Covered in focused tests |
| Evidence-review assignment | 40/40 expected review results | 6/6 expected review cases |
| Scoped assessment correctness | Legacy scope | 9/9 dispositions and 9/9 group assignments |
| Ranking and identity | 5/5 targeted cases, 60/60 chunk-order checks | Covered in focused tests |

All 19 original historical label instances were retrieved. Across the six original jobs, combined Hit@10 was 66.67% and macro Recall@10 was 61.11%. Supported Hit@10 was 33.33% and macro Recall@10 was 9.72%. Across the two clarified jobs, combined Hit@10 was 100% and macro Recall@10 was 83.33%. Supported Hit@10 was 50% and macro Recall@10 was 16.67%. The same-chunk and live clarified runs had identical label coverage at 10. Historical labels measure synthetic relevance. Mandatory assessment measures what the retrieved source supports, so these are different tests.

## Candidate review and omissions

Each clarified run retrieved all three labeled documents per job. Java uses a mandatory 60-month Java service-building threshold and reliable API design. ML uses a mandatory 48-month production-model threshold. The original text and the approved structured technology and optional criteria are recorded in the JSON.

| Synthetic document | Original group rank | Clarified group rank, same chunks / live | Live disposition |
| --- | ---: | --- | --- |
| Tom Anderson | Clarification 15 | Review 1 / 1 | Four technologies supported. Scoped duration and reliable API design evidence absent. |
| Miguel Torres | Clarification 18 | Review 2 / 2 | Four technologies supported. Scoped duration and reliable API design evidence absent. |
| Victor Hughes | Clarification 14 | Review 5 / 5 | Java and AWS uncertain. Scoped duration and reliable API design evidence absent. |
| Ivan Petrov | Clarification 11 | Supported 1 / 1 | Four technologies supported. The cited professional summary directly reports 72 months productionizing models. |
| Lena Muller | Clarification 13 | Review 1 / 1 | AWS uncertain. The career total and model-related work do not establish the scoped duration. |
| David Okafor | Clarification 22 | Review 19 / 15 | All four technologies uncertain and scoped duration absent. Both review ranks exceed the 10-result limit. |

The seven original combined omissions are the six clarification-preview ranks above and John Doe in the Python job. John ranked 12th in evidence review, beyond the existing 10-result limit. C11 is a separate retrieval miss. Emma Wilson's qualifying Python passage ranked 51st with a test depth of 40. A read-only diagnostic through rank 51 recovered the passage and placed her second in the supported group. M5 owns the depth investigation.

The limited phrase grammar can miss legitimate paraphrases, complex qualifications and evidence split across chunks. A reported activity or reliability practice still requires human verification. The evaluation uses synthetic documents, bounded retrieval and a narrow controlled panel.

## Reproduction

Use the existing Python 3.11 runtime, cached model and active FAISS generation. The runner writes only the new follow-up report. The focused tests use synthetic input and mock retrieval at the matcher boundary.

```powershell
python -B -m scripts.evaluate_m3g1
python -B -m unittest discover -s tests -p test_m3g1_professional_requirements.py
```
