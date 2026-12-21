# TaskPilot AI — Agentic AI & Multi-Step Workflow Automation

TaskPilot AI takes a goal in plain language and carries it out as an autonomous agent:

1. It **plans** the goal into subtasks with dependencies.
2. It **decides which tool to call** at every step, through native LLM tool calling.
3. It **executes** step by step, saving its state to SQLite after every step.
4. It **recovers from errors**: retries, corrected arguments, a new strategy, or skipping the subtask.
5. It **pauses for a human** before sensitive actions such as sending an email.
6. It **finishes** with a report and a full record of what happened.

It is built on **LangGraph**, with a **Streamlit** dashboard, **SQLite** persistence and any **OpenAI-compatible LLM**. By default it runs a free local model through Ollama; Groq, OpenAI, Gemini and OpenRouter are configurable.

> **Nothing in the workflow is scripted.** Which tool to call, with what arguments and in what order is decided by the model at run time. Every tool result comes from a real execution: live web pages, real files and real PDFs. The only scripted model is the one used in the automated tests, so they run offline and deterministically.

---

## Contents
- [Quick start](#quick-start)
- [Architecture](#architecture)
- [Workflow](#workflow-execution)
- [Tools](#tools)
- [Error recovery](#error-recovery)
- [Human approval](#human-in-the-loop-approval)
- [Persistence & resume](#persistence--resume)
- [Dashboard](#dashboard)
- [The demonstration](#the-demonstration)
- [Tests](#tests)
- [Project structure](#project-structure)
- [Configuration](#configuration)

---

## Quick start

```bash
# 1. Python 3.11+ (built and tested on 3.12)
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

# 2. Configure the model
copy .env.example .env            # macOS/Linux: cp .env.example .env
```

**Option A: free local model (default).** Install [Ollama](https://ollama.com), then pull the model:

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

Or run Ollama in Docker with a GPU:

```bash
docker run -d --name taskpilot-ollama --gpus all -p 11434:11434 \
  -e OLLAMA_CONTEXT_LENGTH=12288 -v ollama:/root/.ollama ollama/ollama
docker exec taskpilot-ollama ollama pull qwen3:4b-instruct-2507-q4_K_M
```

**Option B: hosted model.** Set these in `.env`, for example:

```
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_...
```

The same works for `openai`, `gemini` and `openrouter`. A hosted 70B model plans and writes better and finishes much faster than a 4B local model.

```bash
# 3. Run the dashboard
streamlit run app.py              # opens http://localhost:8501

# 4. Run the tests (no model or internet needed)
pytest
```

In the dashboard, go to **Agent Workspace → ✨ Load demo objective → 🚀 Run agent**. You can watch the plan and the timeline fill in live. When the agent wants to send the email, open **Approvals** and approve or reject it.

---

## Architecture

```mermaid
flowchart LR
    subgraph UI["Streamlit dashboard"]
        WS[Agent Workspace]:::ui
        AP[Approval Center]:::ui
        DB[Dashboard / History / Errors / Reports]:::ui
    end
    subgraph Core["Agent core"]
        RUN[WorkflowRunner<br/>background threads]
        G[LangGraph StateGraph<br/>planner → scheduler → executor ⇄ tools<br/>approval · recovery · finalizer]
        REG[Tool registry<br/>Pydantic-validated schemas]
    end
    LLM[(LLM via OpenAI-compatible API<br/>Ollama · Groq · OpenAI · Gemini · OpenRouter)]
    subgraph Store["SQLite"]
        CK[(checkpoints.db<br/>LangGraph state)]
        APP[(taskpilot.db<br/>objectives · subtasks · tool_calls<br/>approvals · errors · events · artifacts)]
    end
    EXT[Web · workspace files · PDF reports · email outbox / SMTP]

    WS -- objective / resume / retry --> RUN
    AP -- approve / reject --> RUN
    RUN --> G
    G <--> LLM
    G --> REG --> EXT
    G -- after every node --> CK
    G -- audit log --> APP
    DB -- reads --> APP
    classDef ui fill:#1f2440,stroke:#7c8cff,color:#fff
```

| Layer | Files | Responsibility |
|---|---|---|
| UI | `app.py`, `ui/` | 7 pages, live views using `st.fragment`, approval buttons, downloads |
| Runner | `agent/runner.py` | starts, resumes, retries and cancels workflows in background threads; flags workflows interrupted by a restart |
| Graph | `agent/graph.py`, `agent/state.py`, `agent/prompts.py` | planning, scheduling, tool calling, recovery, approval interrupts |
| Tools | `tools/*.py` | 12 tools with Pydantic argument models; sandboxed file access; SSRF-safe web fetching |
| Storage | `database/` | the application's audit tables (the dashboard reads these) |
| State | `data/checkpoints.db` | the LangGraph `SqliteSaver` checkpoint after every node, which is what makes resume work |

## Workflow execution

```mermaid
flowchart TD
    S([objective]) --> P[planner<br/>LLM calls submit_plan<br/>validated: ids, deps, no cycles]
    P -- invalid plan --> P
    P --> SC{scheduler<br/>next ready subtask?}
    SC -- dependency failed --> SK[mark skipped] --> SC
    SC -- yes --> EX[executor<br/>LLM picks a tool]
    EX -- tool calls --> T[tools<br/>validate → run → retry transient errors]
    T --> EX
    T -- sensitive action --> AP[[approval<br/>interrupt: waits for a human]]
    AP -- approved: run it / rejected: tell the agent --> EX
    EX -- update_task_status: completed --> SC
    EX -- failed / step limit hit --> R[recovery<br/>LLM: retry with new plan · skip · abort]
    R -- retry or skip --> SC
    R -- abort --> F
    SC -- nothing left --> F[finalizer<br/>LLM summary + workflow record]
    F --> E([completed / partial / failed])
```

- **Planning.** The planner must call a `submit_plan` tool. Its output is validated by a Pydantic model: 2–12 tasks, ids `T1..`, every dependency must exist and point to an earlier task, no task may depend on itself. If the plan is invalid, the error is sent back to the model, for up to `MAX_PLAN_ATTEMPTS` tries.
- **Scheduling.** Subtasks run in dependency order. A subtask whose dependency failed is skipped, and that skip propagates down the chain. Independent subtasks still run. This is the conditional branching.
- **Execution.** Each subtask gets a fresh, focused context: the objective, the full plan, the results and files from earlier subtasks, and the current subtask. All 12 tool schemas are bound to the model, which chooses one or more tool calls per turn. A subtask ends when the model calls `update_task_status`.
- **Finalising.** The model writes a final summary. A Markdown workflow record (plan, results, files) is saved to `data/outputs/reports/`.

## Tools

| # | Tool | What it really does | Notes |
|---|---|---|---|
| 1 | `web_search` | searches the web: Tavily if `TAVILY_API_KEY` is set, otherwise keyless via `ddgs` (Bing → Yahoo → Google fallback) | transient failures are retried |
| 2 | `fetch_webpage` | downloads a page and extracts the readable text with BeautifulSoup | blocks localhost/private/metadata IPs; redirects re-checked; 2 MB cap |
| 3 | `calculator` | evaluates maths safely through an AST allow-list (`%`, `of`, `^`, `round`, `min/max`, `sqrt`…) | never calls `eval` |
| 4 | `list_documents` | lists files in the workspace or outputs folder | |
| 5 | `read_document` | reads `.txt .md .csv .json .html .pdf` from `data/workspace` or `data/outputs` | path traversal is blocked |
| 6 | `write_file` | saves text/Markdown/CSV/JSON/HTML to `data/outputs/files` | **overwriting an existing file needs approval** |
| 7 | `generate_report` | builds a professional **PDF** (ReportLab: title page, executive summary, sections, comparison table, sources) and a Markdown copy | table rows are validated against the columns |
| 8 | `summarize_text` | summarises long text with the configured LLM | the source text is treated as data, never as instructions |
| 9 | `draft_email` | writes an email draft (recipients, subject, body, attachments) to `data/outputs/emails` | attachments must be files the agent created |
| 10 | `send_email` | sends a draft by SMTP; **always needs human approval** | with no SMTP set, the approved email is saved as `.eml` in the outbox and labelled *not delivered* |
| 11 | `update_task_status` | the agent marks its subtask completed or failed, with a result | the task id is checked |
| 12 | `request_human_approval` | the agent asks a person before any action it considers important | uses the same approval flow as `send_email` |

Each tool has a Pydantic model with `extra="forbid"`. That model is the JSON schema the LLM sees, and it is also the validator that runs on the LLM's arguments before the tool executes.

## Error recovery

| Failure | What happens | Where |
|---|---|---|
| Invalid arguments: wrong names, types, bad email, unknown tool, broken JSON | the tool is **not executed**; the validation error goes back to the model as the tool result, and the model corrects itself on its next turn | `tools/base.py` `ToolRegistry.validate`, graph `tools` node |
| Transient tool failure: timeout, 5xx, search backend down, LLM error inside a tool | **automatic retry** with linear backoff, up to `MAX_TOOL_RETRIES`, and every attempt is logged | graph `_execute` |
| Permanent tool failure: 404, file missing, blocked URL | the error goes back to the model, which **chooses an alternative**, such as another URL, source or tool | executor prompt |
| Subtask failed, or the model gave up | the **recovery node** asks the LLM to choose: `retry` (with a revised description = a new strategy), `skip`, or `abort` the workflow. If the LLM fails here too, the fallback is: retry once, then skip | graph `recovery` |
| Endless tool calls on one subtask | **per-subtask step limit** (`MAX_STEPS_PER_TASK`), after which the subtask fails and goes to recovery | executor |
| Endless workflow | **global step limit** (`MAX_TOTAL_STEPS`) plus the LangGraph `recursion_limit` | scheduler |
| Repeated recovery | **recovery limit** per subtask (`MAX_TASK_RECOVERIES`) | recovery |
| The model replies in prose instead of calling a tool | one nudge; a second prose answer is accepted as the subtask result | executor |
| LLM provider down | retried; then the workflow fails cleanly with the reason saved | executor/planner |
| App crash or restart mid-run | the workflow is marked *interrupted* and resumes from the last checkpoint | runner |
| Manual control | **Errors & Recovery** page: *Retry failed* re-runs failed/skipped subtasks, and *Resume* continues interrupted runs | `ui/pages/errors.py` |

Every error is stored in the `errors` table with its type, attempt number and the recovery action taken. The Errors page shows them.

## Human-in-the-loop approval

```mermaid
sequenceDiagram
    participant A as Agent (LangGraph)
    participant DB as SQLite
    participant H as Human (Approvals page)
    A->>A: model calls send_email(draft_id)
    A->>DB: approvals row (pending) + status awaiting_approval
    A-->>A: interrupt() — graph state checkpointed, thread ends
    Note over A,H: the app can be closed and reopened here
    H->>DB: Approve / Reject + comment (audit trail)
    H->>A: Command(resume={approved, comment})
    alt approved
        A->>A: run send_email, log the result
    else rejected
        A->>A: ToolMessage "rejected_by_human: <comment>" — agent continues without it
    end
```

- **Always needs approval:** `send_email`. **Needs approval when overwriting:** `write_file`. The agent can also ask on its own through `request_human_approval`.
- An approval card shows the action, why it is sensitive, the exact arguments and, for email, a full preview with recipients, subject, body and attachments.
- Each decision is final: deciding twice is refused. The audit trail records the time, decision, decider, comment and action.
- Because the pause uses LangGraph's `interrupt()` with a SQLite checkpointer, **a pending approval survives an app restart.** This is covered by a test, and it was also verified with the real model by approving from a new process.

## Persistence & resume

- `data/checkpoints.db` holds the LangGraph state (plan, current subtask, messages, counters). It is written after every node.
- `data/taskpilot.db` holds the audit trail for the dashboard: objectives, subtasks (status, result, attempts, steps), every tool call (arguments, output, duration, attempt), approvals, errors, events, messages and artifacts.
- On startup the runner finds workflows that were still marked *running* and marks them **interrupted**. *Resume* continues from the last checkpoint without re-planning or redoing finished subtasks.

## Dashboard

| Page | Contents |
|---|---|
| **Dashboard** | KPIs (workflows, subtasks, tool calls and success rate, approvals, errors, reports), tool usage chart with tooltips and a table view, workflows by status, recent workflows |
| **Agent Workspace** | objective input, demo objective, Run / Resume / Retry failed / Cancel, **live** plan with dependencies, live execution timeline, final report, tool interaction log with arguments and outputs |
| **Approvals** | pending approval cards with Approve / Reject and a comment, email preview, audit trail |
| **Memory & History** | all workflows, plan and results, the agent's messages, the full event log, the checkpointed LangGraph state |
| **Errors & Recovery** | error KPIs, workflows needing attention with Resume / Retry, filterable error log with the recovery action |
| **Reports & Files** | PDF/Markdown reports, files, email drafts, outbox emails and workflow records, with preview and download |
| **Settings** | provider, model and endpoint, *Test connection*, agent limits, tool catalogue with JSON schemas |

## The demonstration

> *Research five AI companies, collect their services and important information, compare them, generate a professional report, save it, and prepare an email to demo.reviewer@example.com to share the report. Request human approval before sending any email.*

What the agent does (decided by the model at run time):
1. It plans about 6–8 subtasks: search → fetch company pages → compare → report → draft email → send.
2. It runs `web_search`, then `fetch_webpage` on the companies' real sites.
3. It writes the comparison and calls `generate_report`, which produces the PDF and Markdown files.
4. It calls `draft_email` with the PDF attached.
5. It calls `send_email`, and the workflow **pauses** with an approval card in **Approvals**.
6. **Approve:** the email goes out by SMTP, or to the outbox without SMTP. **Reject:** the agent records that the email was not sent. Either way, the final summary and workflow record are written.

**Verified with the real local model (qwen3 4B, 21 Dec 2026):** the run fetched 22 real web pages, hit search-engine
rate limits (7 transient errors; automatic retries; two LLM-chosen recovery strategies), ended *partial* on the first
attempt, then completed after **Retry failed** from the dashboard, a crash that was fixed and **Resume**d from the checkpoint, and
four human decisions: the agent's own approval request and `send_email` were approved (email saved to the outbox, as SMTP is not set),
and two later duplicate send requests were rejected with a comment, after which the agent finished without sending again.

| | |
|---|---|
| ![Dashboard](docs/screenshots/1-dashboard.png) | ![Workspace](docs/screenshots/2-agent-workspace.png) |
| ![Send-email approval](docs/screenshots/3-approval-send-email.png) | ![Audit trail](docs/screenshots/4-approval-audit-trail.png) |
| ![Errors](docs/screenshots/5-errors-recovery.png) | ![Memory](docs/screenshots/6-memory-history.png) |
| ![Reports](docs/screenshots/7-reports.png) | ![Settings](docs/screenshots/8-settings.png) |

## Tests

```bash
pytest          # 73 tests, about 5 s, no network or API key needed
```

`tests/test_agent.py` runs the real LangGraph graph with a scripted chat model. It covers:
- **Dynamic tool selection and multi-step execution:** results are passed between subtasks.
- **Plan validation:** invalid plans are corrected.
- **Invalid arguments and unknown tools:** sent back to the model and fixed.
- **Retries:** transient failures are retried, and the retry limit is respected.
- **Alternative strategy:** after a failure the model takes another approach.
- **Recovery:** retry with a revised description, abort, and conditional skipping of dependents.
- **Loop protection:** both the per-subtask and global step limits.
- **Prose nudge:** a prose-only reply gets one nudge.
- **Approval:** approve, reject, and a self-requested approval.
- **Restart:** an approval survives a restart, a crashed run resumes from its checkpoint, and stale runs are flagged.
- **Manual retry, LLM outage and a missing API key.**
- **End to end:** the full five-company demonstration.

`tests/test_tools.py` tests every tool directly. It covers:
- **Calculator:** maths, plus code injection blocked.
- **Files:** sandboxing, overwrite protection and file-name sanitising.
- **Reports:** the PDF contents and table validation.
- **Web:** search backend fallback, SSRF protection (including redirects), and text extraction with its error cases.
- **Email:** drafts, the outbox and SMTP.

## Project structure

```
taskpilot-ai/
├── app.py                 Streamlit entry (navigation)
├── config.py              settings from .env (provider, limits, paths)
├── agent/
│   ├── graph.py           LangGraph StateGraph: planner, scheduler, executor, tools, approval, recovery, finalizer
│   ├── runner.py          background execution, resume, retry, cancel, restart detection
│   ├── state.py           AgentState, Plan/PlanTask validation, RecoveryDecision
│   ├── prompts.py         planner / executor / recovery / final prompts
│   └── llm.py             provider-agnostic ChatOpenAI factory + connection test
├── tools/                 web, calculator, files, report, text, email_tools, control (+ base registry)
├── database/              SQLite schema (db.py) and queries (repository.py)
├── ui/                    common.py helpers, theme.css, pages/*.py
├── tests/                 conftest (scripted LLM), test_agent.py, test_tools.py
├── data/workspace/        input documents the agent can read (sample_brief.md)
├── data/outputs/          generated reports, files, emails (git-ignored)
└── docs/screenshots/
```

## Configuration

Every setting lives in `.env`; `.env.example` documents each one. The main ones:

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama`, `groq`, `openai`, `gemini`, `openrouter` |
| `LLM_MODEL` | provider default | e.g. `llama-3.3-70b-versatile` |
| `LLM_BASE_URL` | provider URL | any OpenAI-compatible endpoint |
| `MAX_TOTAL_STEPS` / `MAX_STEPS_PER_TASK` | 80 / 10 | loop protection |
| `MAX_TOOL_RETRIES` / `MAX_TASK_RECOVERIES` | 2 / 2 | error recovery |
| `TAVILY_API_KEY` | – | optional, better search |
| `SMTP_*` | – | optional, real email delivery |

**Limits worth knowing:**
- With a small local model (4B), plans and reports are simpler, and the demonstration takes several minutes on a 6 GB GPU. A hosted 70B model gives better results.
- Some company websites block automated fetching. The agent then tries another source.
- Without SMTP, approved emails are saved to the outbox, not delivered.
