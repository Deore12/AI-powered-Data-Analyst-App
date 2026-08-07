# AI-Powered Data Analyst

Upload a CSV, ask questions about it in plain English, and get back a clear
answer plus the actual SQL or pandas code that produced it. Built with
Streamlit + Groq (OpenAI-compatible API, running `openai/gpt-oss-120b`) + DuckDB.

## Setup

```bash
pip install -r requirements.txt
export GROQ_API_KEY=gsk_...
streamlit run app.py
```

Get a free Groq API key at [console.groq.com](https://console.groq.com) →
API Keys → Create API Key. Keys start with `gsk_`.

Then open the URL Streamlit prints (usually `http://localhost:8501`) and
upload a CSV — or use the included `sample_data.csv` to try it immediately.

## How it works

```
CSV upload
   │
   ▼
pandas DataFrame  ──registered as──►  DuckDB table `data`
   │
   ▼
User question ──► plan_query() [LLM call #1]
                     │
                     ├─ "reject"  → off-topic / unsafe → shown to user, nothing runs
                     │
                     └─ "query"   → SQL or pandas snippet
                                         │
                                         ▼
                                   sandbox.run_sql() / run_python()
                                   (validated + restricted execution)
                                         │
                                         ▼
                                   result (DataFrame / scalar)
                                         │
                                         ▼
                              explain_result() [LLM call #2]
                                         │
                                         ▼
                              human-readable answer + code shown in UI
```

Two small, structured LLM calls are used instead of one open-ended chat:

1. **`plan_query`** — given the table schema, a sample of rows, recent
   conversation, and the new question, the model returns strict JSON
   choosing SQL (preferred) or a short pandas snippet, or rejects the
   request with a reason.
2. **`explain_result`** — given the question and a preview of the executed
   result, the model writes a short, plain-language answer.

The LLM's output is **never trusted directly**. `sandbox.py` is the actual
safety boundary:

- **SQL** must be a single read-only `SELECT`/`WITH` statement. Anything
  containing `DROP`, `DELETE`, `ATTACH`, `PRAGMA`, `COPY`, multiple
  statements, etc. is rejected before it ever reaches DuckDB.
- **Python** runs with a stripped `__builtins__` (no `import`, `open`,
  `exec`, `eval`, `os`, `sys`, `subprocess`, network access, or file
  writes), only `pd`, `np`, `df`, and `last_result` in scope, and a
  wall-clock timeout so a runaway loop can't hang the app.

## Follow-up questions

The last result (DataFrame/Series/scalar) is kept in `st.session_state` and
exposed to the next turn as `last_result`, and the last few Q&A pairs are
included in the planning prompt. That's what makes things like *"show only
the top three results from the previous answer"* work without re-explaining
the whole question.

## Handling invalid / unsafe requests

- Non-data questions (chit-chat, requests to run system commands, delete
  files, browse the web, etc.) are caught by the planner and politely
  declined — no code is generated or run.
- Even if the planner is fooled or misbehaves, the sandbox's allow-list
  approach means destructive or file/network-touching code simply won't
  execute; the user sees a clear error instead of a silent failure.
- Uploads are capped by file size and row count to avoid loading something
  huge into memory.

## Example questions to try (with `sample_data.csv`)

- "What is the total revenue?"
- "Which product category performed best?"
- "Who are the top 5 customers by revenue?"
- "Are there any unusual outliers in revenue?"
- "Show only the top 3 results from the previous answer." (as a follow-up)
- "Break revenue down by region."
- "Delete all rows from the table" → will be politely rejected.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI, session state, chat flow |
| `llm_client.py` | Anthropic API calls: planning + answer generation |
| `sandbox.py` | Validated, restricted execution of generated SQL/Python |
| `requirements.txt` | Dependencies |
| `sample_data.csv` | Small demo dataset |

## Notes / possible extensions

- Swap `MODEL` in `llm_client.py` if you want a different Groq-hosted model
  (see console.groq.com/docs/models for the current list).
- To switch back to Anthropic's Claude models instead of Groq, change
  `get_client()` to use the `anthropic` SDK again (`pip install anthropic`)
  and read `ANTHROPIC_API_KEY` — the rest of the app (sandbox, prompts,
  parsing) doesn't need to change since both APIs return plain JSON text.
- The row/size caps in `app.py` (`MAX_ROWS`, `MAX_MB`) are conservative
  defaults — adjust for your environment.
- For multi-file analysis, register additional DuckDB tables and extend the
  schema block sent to `plan_query`.
