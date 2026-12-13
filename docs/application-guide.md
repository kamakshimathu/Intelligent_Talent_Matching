# Intelligent Talent Matching workspace

Use the [Python 3.11 installation guide](installation.md) to prepare the pinned runtime, encoder, and synthetic FAISS generation. Start from the repository root:

```powershell
python -m streamlit run app.py
```

The workspace is a synthetic-only portfolio demonstration. Use the bundled examples and synthetic job descriptions. Searches use the cached local encoder. Conversation state lives in the current session, and **Reset workspace** clears it. The recruiter interface provides no uploads, raw resume browser, filesystem tools, or remote inference.

## Search and review

1. Choose an example on **Overview** or enter a multiline description on **Search**. Examples populate the editor. Select **Search synthetic resumes** to run it.
2. Review the mandatory and optional requirements, alternatives, and minimum durations. Try `React and PostgreSQL required. AWS optional.` or `AWS or Azure required. Docker optional.`
3. Open **Shortlist**. The evidence-group tabs preserve returned ordering. Assessed and evidence-group counts cover the retrieved pool. Returned counts reflect the display limit. A separate discovery count appears when provided by the matcher.
4. Select **Inspect evidence** for displayed rank, group rank, score, criteria, and citations. Read the excerpt and its source label first. **Technical source details** expands the full stable chunk ID and available offsets.

**Supported evidence** means the retrieved evidence satisfies the mandatory criteria. **Evidence review** means one or more mandatory criteria need further review. Missing evidence describes coverage of the source. Component scores are on a 0–100 scale, effective weights are percentages, and contributions are points. An unavailable score stays unavailable. Alignment is a heuristic, and humans make hiring decisions. [Scoring policy](scoring-policy.md) · [Evidence assessments](candidate-evidence.md)

## Compare, interview, and refine

**Compare** uses stable selection IDs. Labels include displayed rank and a short identifier so duplicate names stay distinguishable. The readable order explanation preserves the existing group-precedence and score rationale. When rounded display scores match, the explanation identifies the role of unrounded values. **Exact ranking details** retains the original numeric explanation, and **Compare score components and contributions** aligns like measurements. **Stack candidate details** places one candidate below the other.

**Interviews** lets you request one to seven questions for a candidate and optionally specify topics such as `Python and AWS`. Results label hypothetical follow-ups and show citations, actual question counts, and mandatory criteria covered or uncovered. The generator may return fewer questions than requested. Compare and Interviews use the current shortlist.

Use **Refine or clarify requirements** on Search or speak naturally on **Assistant**. Start with `Experience with Python and AWS, 3 years preferred.` and reply `Change to 36 months of overall experience.` Pending proposals and active requirements are shown separately. Candidate views retain the previous successful search while clarification is pending or a refinement fails. Long assistant responses open under **Read full response** and preserve the complete redacted content. If the index is unavailable, verify the local synthetic index and retry. A valid empty search replaces the previous shortlist with an empty result. [Conversation contract](conversation.md) · [FAISS diagnostics](faiss-migration.md)

## Evaluation and accessibility

**Evaluation** displays published M5 and M6 synthetic results separately from current session activity. Original held-out and post-discovery results are labeled individually. Latency applies to the measured workstation workload. The archived evidence provides no independent hiring-quality validation. [Evaluation methodology](evaluation-methodology.md) · [Retrieval performance](retrieval-performance.md)

The workspace uses native keyboard controls, descriptive labels, text evidence statuses, and stacked comparison. Streamlit provides the skip-to-content link and focus styling. Narrow screens use the collapsible sidebar. Stable source IDs and detailed assessment groups require scrolling on small screens. This interface has no accessibility certification.

Local Chrome and Edge checks used 1440 px desktop and 390 px narrow viewports with the cached encoder and active synthetic generation. Both showed three complete candidate cards in the desktop shortlist viewport. The browser checks covered sidebar navigation, candidate selectors, citation and report disclosures, stacked comparison, and wrapped source identifiers. Keyboard checks covered Tab focus and activation of search, interview generation, and workspace reset in both browsers. The measured caption-to-canvas contrast was 4.59:1. The tested views showed no page-level horizontal overflow.

The browser accessibility trees exposed headings, widget names, and disclosure controls. Windows Narrator was installed, but spoken screen-reader output was unavailable to the headless review setup. A narrated walkthrough and broader assistive-technology and browser coverage remain open.

## Test environments

Run the Streamlit AppTest suite with the pinned application runtime:

```powershell
python -m unittest discover -s tests -p test_streamlit_app.py
```

The full engineering suites run AppTest in both execution modes when Streamlit is installed. The lightweight CI environment explicitly skips those tests and continues to run the presentation, backend, and security checks. AppTest uses controlled retrieval fixtures. The separate browser acceptance check uses the cached encoder and active synthetic index.
