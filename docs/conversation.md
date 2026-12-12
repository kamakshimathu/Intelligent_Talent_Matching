# Conversational requests

The Streamlit and CLI agent accept the same deterministic commands in
LangGraph and fallback mode.

| Intent | Example | Behavior |
| --- | --- | --- |
| Search | `Find a backend engineer with Python and AWS.` | Starts a new search using the shared M3 requirements contract. A descriptive job posting can mention interview or comparison responsibilities. |
| Refine | `Make AWS optional instead.` | Proposes an update to the pending requirements, if present, or to the active requirements. Name the requirement to change. |
| Compare | `Compare the top three candidates.` or `Compare candidate 2 with candidate 4.` | Compares the specified rows. A bare comparison uses up to the first three returned rows and needs at least two distinct candidates. |
| Explain ranking or evidence review | `Explain candidate 3's ranking.`, `Why does John require evidence review?` or `Why did candidate 1 rank above candidate 2?` | Explains the selected candidate's recorded assessment or the order of the selected candidates. |
| Interview questions | `Generate five interview questions for John Doe focusing on Python.` | Resolves John Doe and uses his recorded Python assessment for a validation or review question, with distinct technical follow-ups within the requested topic. |
| Exit | `exit` | Ends the CLI conversation or returns the goodbye response in the UI. |

References resolve against the [authoritative returned candidate groups](candidate-ranking.md),
including evidence-review rows. Use a full stable candidate ID, an exact name,
a unique partial name, or a displayed rank such as `#2`, `candidate two` or
`the second candidate`. Names containing digits retain their full text.
Use a comma, `and`, `with` or `versus` between comparison references, and
double-quote names containing separators. Repeated references collapse to one
candidate. Unknown, ambiguous or out-of-range references produce a message
without selecting a substitute. A named ranking request uses the selected
candidate's actual displayed rank even if the request assumes a different one.
Comparison output uses document labels in place of local source paths.

Written counts and ordinals are supported through thirty, the maximum possible
combined size of the three default returned groups. A top-N request must fit
the rows currently returned. Interview requests accept one candidate and a
count from one to seven. A request with no candidate uses the first returned
row. The existing 10,000-character default input limit applies before parsing.

## Interview questions and coverage

`Give me three technical questions for candidate 2 about AWS and Docker`,
`Ask Emma about her PostgreSQL experience`, and
`Generate questions about the candidate's production ML experience` use the
same candidate resolver. The generator recognizes normalized technology
aliases and scoped subjects from the requirements and evidence vocabulary.
Use commas or “and” to request multiple topics. Unknown or ambiguous topics
are disclosed. A recognized topic outside the recorded criteria gets a general
hypothetical question, independent of the candidate's experience.

Without a topic restriction, questions prioritize mandatory evidence gaps,
conflicting or uncertain evidence, attributable duration checks, supported
mandatory criteria, then optional criteria. Conflicting duration claims enter
the conflict category. Ties within a category follow the matcher's criterion
order. A duration question keeps the criterion's original scope and threshold.
An alternative group counts once. A focused question about one branch uses
that branch's assessment. Source citations identify the redacted document
label, chunk, and offsets where available.

The default target is five questions. The unrestricted request uses one prompt
per criterion. A focused request can include distinct, hypothetical follow-ups
within the recognized topics. The report gives the requested target, actual
count, uncovered topics where relevant, and covered and uncovered mandatory
criteria. The session plan retains the full normalized IDs. A narrow scope can
yield fewer questions. Coverage records what the questions address. Human
review establishes what the candidate can demonstrate.

## What determines the reported order

Individual explanations show the displayed rank, group rank, mandatory review
status, and recorded weighted score contributions. They distinguish supported,
missing, uncertain, conflicting, contradicted, and below-threshold evidence.
Optional criteria and recorded experience are shown separately when present.
Selected excerpts include the document label, stable chunk ID and available
source offsets. These excerpts are redacted and bounded. A saved result without
the structured assessment can still show its recorded rank and displayed score.

For comparisons, the explanation follows the order already returned by the
matcher. Mandatory evidence groups take precedence. Within a group, a recorded
score precedes an unavailable score, and higher unrounded scores precede lower
ones. Exact ties and pairs of unavailable scores use ascending stable candidate
ID. An ID supplies deterministic ordering only. Rounded scores can look equal
even when the stored values differ. The reported weighted point differences
come from the stored Policy 2.0 contributions. Scores measure heuristic textual
alignment and review remains with a human.

## Movement after refinement

A refinement compares its successful ranked result with the previous successful
ranked snapshot. Stable IDs connect the rows even when display names repeat.
The report shows changes to requirements, groups, criterion assessments,
weighted contributions, scores, ranks, and returned membership. A row can move
with the same score as other candidates enter or leave the returned set. A row
that no longer appears has only left the bounded returned results. The snapshots
cannot isolate which single factor caused a rank change. The report shows up to
five change summaries, and the session keeps the remaining summaries.

## Active results, clarification, and failed turns

Each search or refinement stages its requirements, candidate assessments,
ranking and report. A completed search makes them active together. A search
with zero retrieved candidates also succeeds and replaces the old shortlist
with an empty result. An unavailable index, retrieval error, or unusable
retrieved rows leave the previous successful search active. The response
uses a bounded diagnostic and says when prior results remain available.

An unresolved request stores pending requirements separately. The
clarification response describes the pending criteria. Candidate tools
continue to use the last successful search and identify that scope while
clarification is pending. A follow-up refinement resolves the pending proposal.
A successful new search supersedes it, while a failed attempt preserves it.
For a duration correction, use an existing requirement form such as
`Change to 36 months of overall experience.`

Each turn starts with fresh comparison, explanation, interview, movement,
clarification and error fields. Earlier transcript messages remain visible
as history. Invalid input produces a bounded response. In Streamlit,
**Reset conversation** clears the active results, pending requirements and
transcript for that session. Conversation state lives in memory.

The command grammar covers the documented forms. Indirect references such as
“the other one” need an explicit name, rank or ID. Multi-action requests should
be issued separately. The deterministic interview generator uses a fixed set
of evidence-aware and technical templates. Movement analysis depends on
successful returned snapshots available in the current session.
