"""
llm_client.py
-------------
Thin wrapper around the Anthropic API used for two jobs:

1. plan_query()   -> turn a natural-language question (+ schema + history)
                      into either a DuckDB SQL query or a pandas snippet,
                      or a rejection if the request is off-topic/unsafe.
2. explain_result()-> turn the executed result into a short, human answer.

Keeping these as two small, structured calls (rather than one big freeform
chat) makes the app's behaviour easy to validate and keeps the sandbox in
sandbox.py as the real safety boundary -- the LLM is asked to behave, but
never trusted blindly.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, List, Optional

import pandas as pd
from openai import OpenAI

# Groq exposes an OpenAI-compatible endpoint, so we reuse the `openai` SDK
# and just point it at Groq's base URL. gpt-oss-120b is Groq's current
# general-purpose/reasoning model (llama-3.3-70b-versatile was deprecated).
MODEL = "openai/gpt-oss-120b"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

_client: Optional[OpenAI] = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Export/set it before running the app."
            )
        _client = OpenAI(api_key=api_key, base_url=GROQ_BASE_URL)
    return _client


@dataclass
class Plan:
    action: str                 # "query" or "reject"
    language: Optional[str] = None   # "sql" or "python"
    code: Optional[str] = None
    reason: Optional[str] = None     # populated when action == "reject"


def _schema_block(df: pd.DataFrame) -> str:
    lines = []
    for col in df.columns:
        lines.append(f"  - {col}: {df[col].dtype}")
    sample = df.head(5).to_csv(index=False)
    return (
        "Columns:\n" + "\n".join(lines) +
        f"\n\nRow count: {len(df)}\n\nSample rows (CSV):\n{sample}"
    )


PLAN_SYSTEM_PROMPT = """You are a data-analysis planning engine. You convert a user's \
natural-language question about a table into ONE of:
  - a read-only DuckDB SQL query against a table named `data`, or
  - a short pandas snippet that reads an existing dataframe called `df` \
(and optionally `last_result`, the result of the previous turn) and assigns \
its final answer to a variable called `result`.

Rules:
- Prefer SQL for aggregation / filtering / sorting / grouping questions.
- Prefer pandas only when the question needs something SQL can't express \
cleanly (e.g. outlier detection with z-scores, correlation matrices, rolling stats).
- The pandas snippet must NOT import anything, open files, use exec/eval, or \
touch the filesystem/network/os. Only pd, np, df, last_result are available.
- If the question is a follow-up ("top 3 of that", "now sort by X", "what about last year") \
use `last_result` if it is relevant, otherwise reformulate against `data`/`df` directly.
- If the request is NOT a data-analysis question (e.g. general chit-chat, asks you to \
run system commands, delete/modify files, access the network, write/execute arbitrary \
code, or asks for something the table cannot answer), respond with action "reject" and \
a brief, polite reason.
- Keep code minimal and correct. Do not include comments or markdown fences inside the code field.

Respond with ONLY a JSON object, no other text, matching this schema exactly:
{"action": "query" | "reject", "language": "sql" | "python" | null, "code": string | null, "reason": string | null}
"""


def _extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in model output: {text!r}")
    return json.loads(match.group(0))


def plan_query(question: str, df: pd.DataFrame, history: List[dict],
               has_last_result: bool) -> Plan:
    client = get_client()

    context = _schema_block(df)
    if has_last_result:
        context += "\n\n`last_result` is available from the previous answer."

    convo = ""
    if history:
        turns = []
        for h in history[-6:]:
            turns.append(f"Q: {h['question']}\nA: {h['answer']}")
        convo = "\nRecent conversation:\n" + "\n".join(turns) + "\n"

    user_msg = f"Table schema:\n{context}\n{convo}\nUser question: {question}"

    resp = client.chat.completions.create(
        model=MODEL,
        max_tokens=600,
        messages=[
            {"role": "system", "content": PLAN_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    )
    raw = resp.choices[0].message.content or ""
    data = _extract_json(raw)
    return Plan(
        action=data.get("action", "reject"),
        language=data.get("language"),
        code=data.get("code"),
        reason=data.get("reason"),
    )


ANSWER_SYSTEM_PROMPT = """You explain data-analysis results to a non-technical user \
in 1-4 concise sentences. Be direct and specific -- cite actual numbers from the result. \
Do not restate the code. Do not mention SQL, pandas, or dataframes. If the result looks \
empty or odd, say so plainly."""


def _result_preview(value: Any) -> str:
    if isinstance(value, pd.DataFrame):
        if value.empty:
            return "The result table is empty."
        preview = value.head(20).to_csv(index=False)
        extra = "" if len(value) <= 20 else f"\n(... {len(value) - 20} more rows)"
        return f"Result table ({len(value)} rows, columns: {list(value.columns)}):\n{preview}{extra}"
    if isinstance(value, pd.Series):
        return f"Result series:\n{value.head(20).to_csv()}"
    return f"Result value: {value!r}"


def explain_result(question: str, value: Any) -> str:
    client = get_client()
    user_msg = f"User question: {question}\n\n{_result_preview(value)}"
    resp = client.chat.completions.create(
        model=MODEL,
        max_tokens=300,
        messages=[
            {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
    )
    return (resp.choices[0].message.content or "").strip()
