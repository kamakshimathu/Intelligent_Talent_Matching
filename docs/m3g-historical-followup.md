# M3G historical requirement follow-up

**Publication readiness is FAIL.** The proposed interpretations resolve the wording for this evaluation. Engineering-owner acceptance and a way to assess the exact mandatory activity durations are still pending. The controlled gates pass. The C11 retrieval limitation belongs in M5 and does not independently block M3.

## Verified source and proposed requirements

The runner compared the original evaluation queries with the job descriptions at M2 commit `7ade27829f822c8c595b8f1c12b701a5d97fac56`. The full verified text and separate proposed queries are in the [follow-up evidence](evidence/m3g-historical-followup.json) and [scenario definitions](../evaluation_data/m3g_clarified_historical.json).

| Job | Verified requirement wording | Proposed structured requirements |
| --- | --- | --- |
| Java backend | “We need a senior backend engineer with 5+ years experience building Java services.” | Mandatory Java, Spring Boot, AWS, PostgreSQL, reliable API design, and **60 months building Java services**. Optional cloud operations, testing, and resilient service design. |
| Machine learning | “We are hiring a machine learning engineer with 4+ years experience taking models to production.” | Mandatory Python, PyTorch, Docker, AWS, and **48 months taking machine learning models to production**. Optional model serving, embeddings, and evaluation workflows. |

The shared model can record a literal activity label and its floor, but duration evidence is keyed to recognized technology aliases and existing scopes. Java tenure alone cannot establish Java service-building tenure. Career, Python, or academic ML tenure cannot establish production model delivery tenure. Reliable API design and the six optional capabilities also lack exact evidence semantics. The evaluation preserves the activity floors and reliable API design as unresolved mandatory criteria. It preserves the optional capabilities in the scenario record outside the scored projection. The original wording is retained, and no broader technology, duration, or capability substitutes for these criteria. The generic ML heading does not add a separate mandatory skill to the proposed interpretation. The evaluation requires no production parser, scoring, or ranking correction.

## Historical views and candidate evidence

All six expected Java and ML documents carry positive **historical relevance** labels. They were retrieved in both original and clarified runs. Java and ML each had 27 documents in the original pool and 26 in the live clarified pool. Reusing the original chunks with the clarified requirement contract produced the original preview positions. All runs had zero supported and zero evidence-review results because the request-level gate withheld scoring. The combined view contains the first 10 clarification previews. Ivan entered at position 10 after re-embedding the clarified query. He gained no mandatory-support credit.

| Historical candidate | Stable document ID | Modeled mandatory evidence in clarified live run | Duration context and clarified live view |
| --- | --- | --- | --- |
| Victor Hughes | `8318be06bb4fff2ecb489b3a6df27b81c4f020b8fd8d0cd4b5d5c369bf1235f7` | Spring Boot and PostgreSQL supported. Java and AWS uncertain. | Four years in a mixed Java/React summary does not quantify Java service-building tenure. Preview position 14, outside all returned views. |
| Tom Anderson | `862e3cb8b36b28008a3f0017ffc63cfa32f329e9a901f54e7989855d5ef4dfb4` | All four technologies supported. | Java maintenance and Spring Boot API work are cited. The Java role-associated upper bound is 48 months, and the six-year summary combines Java and AWS. Preview position 15, outside all returned views. |
| Miguel Torres | `8be2fce4d66f1133f3ff8c198d65628642c5d1e63075697a0cb0aad6559f31d7` | All four technologies supported. | Java payment systems and Spring Boot APIs are cited. The Java role-associated upper bound is 72 months, with no establishment of 60 months building Java services. Preview position 18, outside all returned views. |
| Ivan Petrov | `58150efd9640f026b77c4b17cecb1922f989d0dc642ed7c2d330d879e33cd090` | All four technologies supported. | A PyTorch deployment to AWS is cited. Its production activity duration is unestablished. Clarification and combined view position 10. |
| Lena Muller | `6a52b2b0c5e2244d365e7b1e039db4b9dd44fb0225c8252a410f4279cd6482ab` | Python, PyTorch, and Docker supported. AWS uncertain. | The evidence includes a 60-month overall claim, embedding deployment work and classifier implementation. A 48-month PyTorch role upper bound does not establish model production tenure. Preview position 12, outside all returned views. |
| David Okafor | `ac28704ae64a37b27537df270c83b67f6f1c82d917264366dced2b0e851564cf` | All four technologies uncertain in the retrieved chunks. | The inspected evidence provides technology mentions and no attributable production-model duration. Preview position 21, outside all returned views. |

The exact scoped duration is unresolved for every row. Reliable API design is also unresolved for all three Java rows. Evidence citations, scope, observations and view positions are recorded per candidate in the JSON.

## Python cutoff and C11

- **Historical Python backend:** John Doe ranked **12th of 26 assessed documents** and **12th in evidence review**, with an unrounded Policy 2.0 score of **22.85415596797264**. Python was supported. FastAPI, PostgreSQL, AWS, Docker and overall experience were uncertain. There were zero supported documents, and the 10-row review section was truncated before the flat compatibility view was formed. This is the expected review-group output limit. No corrective ranking change is indicated.
- **C11 corpus scenario:** Emma Wilson’s document ID is `22c2764bddbc9c82ca0a1b254b43cd9328b37e2219890b5fe05243adbb7d2b91`. Chunk `e3fe6e21c26b6c7685650e1a84564dd5271f847a9b87bdbfa21b2964e18be81d` contains “Developed Python services and background workers for payment reconciliation.” The mandatory `skill:python` criterion was uncertain at **40 chunks**, while the 72-month overall requirement was supported. The qualifying chunk ranked **51st** in a read-only index diagnostic. Matching the diagnostic prefix through rank 51 supported Python and placed Emma second in the supported group. The diagnostic is separate from the frozen evaluation. The original historical six jobs use **50 chunks**, a different configuration and query. Address this bounded-retrieval miss in M5. The available evidence does not establish a correctness defect inside M3 assessment or justify changing its default depth.

## Verification and release gates

The replay reproduced all 66 frozen cases and the isolated M2 comparison. False mandatory support was **0/41**, supported-group contamination **0/44**, explicit clarification **5/5**, ranking and identity **5/5**, chunk-order determinism **60/60**, and controlled evidence-review recall **40/40**. All **19/19** expected historical document instances were retrieved. The seven original omissions are explained: six clarification preview cutoffs and John’s review cutoff. Original combined Recall@10 remains **61.11%**, and supported Recall@10 remains **9.72%**. The proposed rerun does not require perfect supported recall for documents lacking evidence.

Keep ADR-012 proposed and Policy 2.0 fixed. Seek engineering-owner acceptance of the proposed historical interpretations and a decision on representation and qualifying evidence for their activity durations before reconsidering publication.

Reproduce with the existing Python 3.11 runtime and cached model from the repository root:

```powershell
python -B -m scripts.review_m3g_history
python -B -m unittest discover -s tests -p test_m3g_historical_followup.py
```
