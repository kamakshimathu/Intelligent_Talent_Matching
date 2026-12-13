# Application architecture

## System overview

```mermaid
flowchart LR
    corpus["Trusted synthetic documents"] --> ingest["Read-only discovery, parsing and section-aware chunking"]
    ingest --> embed["Local MiniLM embeddings"]
    embed --> store["Validated FAISS CPU and SQLite generation"]
    input["Job description or conversational request"] --> agent["Requirements and deterministic workflow"]
    agent --> match["Authoritative matcher"]
    input -->|Matcher CLI| match
    store --> match
    match --> evidence["Assessment, Policy 2.0 and deterministic ranking"]
    evidence --> output["Streamlit and CLI"]
```

Ingestion runs separately from the reviewer workspace, using [the local setup](installation.md). The same matcher supplies evidence, eligibility-group decisions, and ordering to the CLI and Streamlit. [Scoring policy](scoring-policy.md) · [Candidate ranking](candidate-ranking.md)

## Retrieval and evidence

```mermaid
flowchart TD
    req["Structured requirements and rendered query"] --> index["Resolve and validate one active generation"]
    index --> encoder["Acquire its exact revision from the process-local encoder cache"]
    encoder --> search["Embed once and run exact FAISS CPU search"]
    search --> prefix["Initial ranked discovery prefix"]
    prefix --> aggregate["Aggregate by stable document identity"]
    aggregate --> initial["Initial criterion assessment"]
    search --> tail["Bounded lookahead"]
    tail --> supplement["Same-document supplemental passages"]
    initial -->|One assessable mandatory gap| supplement
    initial --> final["Final evidence assessment"]
    supplement --> final
    prefix -->|Original semantic inputs| rank["Policy 2.0 and deterministic group ranking"]
    final --> rank
    rank --> output["Supported evidence and evidence-review views"]
```

Only discovered candidates can receive supplemental passages. The lookahead is bounded, and supplementation does not replace the original semantic-scoring inputs. Per-search validation and the single-generation snapshot stay in force. [Retrieval performance](retrieval-performance.md)

## Conversation and recovery

```mermaid
flowchart TD
    turn["Request and session state"] --> intent["Intent routing in LangGraph or deterministic fallback"]
    intent -->|Search or refine| decision["Propose structured requirements and evaluate"]
    decision -->|Successful, including empty| active["Commit last successful requirements and ranking"]
    decision -->|Ambiguous| pending["Save pending clarification separately"]
    decision -->|Failure| recover["Report recoverable error and preserve active results"]
    pending -->|Explicit follow-up| decision
    intent -->|Compare, explain or interview| inspect["Use the last successful returned results"]
    active --> inspect
    intent -->|Exit| finish["End conversation"]
```

The Streamlit session or CLI process owns its conversation state. Read-only candidate actions use the active snapshot, including during clarification. [Conversation contract](conversation.md)

## Trust boundaries

```mermaid
flowchart LR
    corpus["Trusted synthetic corpus"] --> files["Restricted local read policy"]
    files --> ingest["Explicit ingestion command"]
    cache["Local model cache"] --> ingest
    ingest --> generation["Validated generated index"]
    cache --> matcher["Deterministic local matcher"]
    generation --> matcher
    matcher --> safe["Redacted public results"]
    safe --> session["In-memory session state"]
    fixture["Approved synthetic fixtures"] --> restricted["Separate scoped and budgeted file demo"]
    enable["Explicit enablement and credentials"] --> restricted
    restricted --> external["Optional OpenAI API"]
```

## Filesystem access

The recruiting assistant exposes read-only tools through
`available_agent_tools()` and `call_filesystem_tool()`:

- `list_files`
- `read_file`
- `search_in_file`

The matching-agent filesystem dispatcher uses the repository's `resumes/`
directory as its root. The Streamlit workspace presents bounded candidate evidence.
Dispatcher paths are relative to the root regardless of
the process working directory. Use `.` to list the root. Absolute inputs must
identify a permitted path within the applicable root. Results report
root-relative paths and errors carry stable codes without echoing inputs or
internal exceptions.

The separate OpenAI file demo uses the same read policy with a catalog of three
reviewed synthetic fixtures. The [model-directed policy](#model-directed-tool-safety)
further restricts access per request. The matching workflow and its ranking rules
remain deterministic.

Trusted ingestion accepts an operator-configured corpus root and can discover
and parse supported resumes there. It retains the source paths required for
index metadata. The ingestion command owns the index output operation. Assistant
tools cannot invoke it, create output files, or overwrite documents. There is no
assistant write mode.

The read policy rejects parent traversal, paths outside the configured root,
symlinks, junctions and other detectable reparse points, detectable mount
crossings, and multiply linked files. Reads compare the opened file's identity
with the checked file before parsing. Checks and opens are separate filesystem
operations. They cannot guarantee protection against hostile concurrent
replacement, in-place data modification, or same-device mounts. Keep the
document root and its ancestors under trusted ownership and run the assistant
with least-privilege filesystem permissions.

## Model-directed tool safety

The application exposes `list_files`, `read_file`, and `search_in_file` from a
fixed schema. The CLI requires one exact catalog filename via `--document`. That
selection is application input separate from the natural-language prompt.
`list_files` returns at most the selected filename. Reads and searches must name
that same file. Each executed operation goes through the M2A filesystem policy,
which checks the approved fixture's content hash. Adding a file to the root or
altering an approved file does not authorize its contents.

Local validation checks the tool name, JSON object, unique keys, required fields,
allowed fields, string types, and request scope before filesystem dispatch.
Malformed, unknown, out-of-scope, and write requests receive structured denials.
Model arguments cannot configure roots, permissions, or budgets. Provider
history retains tool-call pairing without replaying denied arguments.

The system message distinguishes application instructions from tool results.
Tool responses label excerpts and snippets as untrusted document data and include
the source filename. Permissions apply even if the model follows instructions
from a document. A model can still produce misleading text or quote information
from the selected fixture. One request cannot retrieve another fixture through
these tools. An operator can explicitly select a different fixture for another
request, and the provider may retain data across requests according to its own
policies. Use synthetic inputs and leave privacy and retention controls to M2C.

| Per-query limit | Default |
| --- | --- |
| Provider responses | 4 |
| Requested calls across the query | 6, including denied and repeated calls |
| Requested calls in one provider response | 3 |
| Raw JSON arguments per call | 1,024 UTF-8 bytes |
| Provider-visible tool payload | 2,048 UTF-8 bytes, including JSON escapes |
| Returned document data | Up to 1,000 excerpt characters or three search snippets |

Trusted application code sets the limits. Oversized batches stop before any
call in the batch runs. Identical normalized requests receive a denial and do
not execute again. Calls on the final permitted response do not execute if
there is no remaining response to consume their results. Oversized payloads
become a compact error. Provider failures stop the request, and the CLI disables
SDK retries. These limits cover model-directed execution and returned data.
[Local resource limits](#local-resource-limits) are enforced independently.

External AI is disabled by default. The demo requires
`OPENAI_FILE_DEMO_ENABLED=1`, a nonblank `OPENAI_API_KEY`, and a valid document
selection before initializing the client. See [engineering checks](engineering-checks.md#filesystem-security-tests)
for mocked-provider verification.

## Privacy and human review

The portfolio demo uses synthetic data. Ingestion and retrieval process the source
documents and retain the existing source paths in index metadata. Before
publishing results to the CLI, Streamlit, or agent state, the matcher projects
each source to a document filename, omits contact-heavy header chunks, and
returns bounded evidence excerpts. The recruiting filesystem tools return
redacted previews rather than their full ingestion inputs. A filename is a
source label and may be ambiguous if different documents have the same name.

The shared display filter targets common contact details, private path patterns,
and known credentials and provider configuration values. The file demo applies
it to user prompts, provider-visible excerpts, search text before snippet
selection, and displayed answers. Routine diagnostics report fixed operation
and error categories or counters. The file demo suppresses OpenAI SDK and HTTP
diagnostics around client calls. Application errors and ingestion summaries use
sanitized messages. These are targeted filters. Personal details in free-form
text, unfamiliar credential formats, or host-level diagnostic capture may need
additional controls.

| Data | Actual retention |
| --- | --- |
| Source résumés | Remain on disk until managed by the operator. |
| FAISS generation | SQLite retains synthetic chunk text, candidate metadata, and corpus-relative source references. Session reset has no effect on persisted evidence. Record removal across index versions depends on the index lifecycle in M5. |
| Streamlit | Session-local state holds one redacted transcript and minimized candidate results. The cached agent holds the compiled workflow. Reset replaces the current session state, including shortlist and history. No persistent transcript store is configured. |
| File demo | Tool messages and document scope are local to one query. Another query starts a new transcript. Application state does not govern provider retention. |
| Logs | The app creates no diagnostic log file. Host and terminal capture are managed externally and may retain displayed messages. |
| Provider transfer | Explicitly enabled external inference sends the redacted query, selected synthetic evidence, and tool messages to the configured provider. Provider retention, training and deletion depend on the applicable configuration and terms. Local reset does not delete external data. |

The evidence review distinguishes missing skill evidence, a recorded experience
duration below the stated minimum, and absent or zero-valued experience metadata
requiring verification. These are statements about the available résumé and
metadata. The existing evidence score, eligibility flags, and ordering stay
intact. The application leaves the hiring decision to the human reviewer.

Production use would require authentication and per-user authorization, a
controlled source and index lifecycle, verified deletion and retention
procedures, deployment-level logging controls, and review of any external data
transfer. This synthetic demo does not provide those production controls.

## Local resource limits

The application uses immutable `ResourceLimits` defaults in
[resource_limits.py](../resource_limits.py). Trusted application code may
supply a different validated configuration. Prompts, document text, and tool
arguments cannot raise these limits. All eight starting limits were retained
after checking the 36-file synthetic corpus.

| Boundary | Local default |
| --- | --- |
| Bytes per authorized document | 10 MiB |
| PDF pages before extraction | 100 |
| DOCX archive size and entry count | 25 MiB of declared expanded content and 1,000 entries |
| Extracted text before résumé section parsing | 200,000 characters, including page or paragraph separators |
| Literal search keyword and results | 500 characters and 50 returned matches. Recruiting previews and the model keep a maximum of three. |
| Search context | Up to 240 characters per side. Recruiting previews and the model use up to 60. |
| Directory scan | 500 entries, including entries excluded by filters |
| Filesystem argument and interactive query | 4,096 path characters and 10,000 query characters |
| Direct matcher request | 1–1,000 candidates and retrieval chunks. Ranking and scoring within the accepted range retain their existing behavior. |

Reads check the opened file's identity and size, then take a snapshot of at most
the byte limit plus one. An oversized snapshot is rejected before parsing.
Reviewed demo fixtures are still hashed before parsing. Text files require valid
UTF-8. Empty files, out-of-budget inputs, invalid arguments, and malformed
documents return distinct sanitized error codes. PDFs are checked for encryption
and page count before page-text extraction. DOCX ZIP metadata is checked before
the document parser runs. The package must have its standard parts, unique entry
names, and unencrypted stored or deflated entries.

Search counts all literal matches in the bounded text and constructs snippets
only for the first permitted matches. The result includes the total count and a
`truncated` flag. Line numbers use incremental scanning. A directory scan stops
at the first entry beyond its limit. It returns a structured
`resource_limit_exceeded` result with the entry limit and `truncated: true`
instead of returning partial results or allowing partial ingestion. In-budget
listings remain sorted and root-relative.

The checks run in the application process. A PDF reader may traverse or expand
objects while discovering pages, and a single page extraction may allocate
substantial memory before the text check runs. DOCX limits assess declared entry
sizes, and the ZIP library reads the central directory before the entry-count
check. M2E retains these guards for the local portfolio demo using reviewed
synthetic records and defers subprocess isolation and OS-level CPU and memory
quotas. Untrusted public uploads remain outside the demo scope. Before enabling
them, require isolated parser workers and enforce memory, CPU, wall-clock, and
concurrency limits. The existing guards leave residual denial-of-service risk.
