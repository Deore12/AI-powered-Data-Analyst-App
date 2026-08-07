"""
AI-Powered Data Analyst
------------------------
Upload a CSV, ask questions about it in plain English, and get answers
backed by real code (SQL or pandas) that you can inspect and verify.

Run:
    export ANTHROPIC_API_KEY=sk-...
    streamlit run app.py
"""

import io

import duckdb
import pandas as pd
import streamlit as st

from llm_client import plan_query, explain_result
from sandbox import run_sql, run_python

st.set_page_config(page_title="AI Data Analyst", page_icon="📊", layout="wide")

# --------------------------------------------------------------------------
# Session state
# --------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []          # [{question, answer, code, language}]
if "df" not in st.session_state:
    st.session_state.df = None
if "con" not in st.session_state:
    st.session_state.con = None
if "last_result" not in st.session_state:
    st.session_state.last_result = None

MAX_ROWS = 2_000_000
MAX_MB = 200


def load_csv(uploaded_file) -> pd.DataFrame:
    raw = uploaded_file.getvalue()
    if len(raw) > MAX_MB * 1024 * 1024:
        raise ValueError(f"File too large (limit {MAX_MB} MB).")
    df = pd.read_csv(io.BytesIO(raw))
    if len(df) > MAX_ROWS:
        raise ValueError(f"Too many rows (limit {MAX_ROWS}).")
    # normalize column names a bit so SQL/pandas identifiers are predictable
    df.columns = [str(c).strip() for c in df.columns]
    return df


# --------------------------------------------------------------------------
# Sidebar: upload
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("1. Upload your data")
    uploaded = st.file_uploader("CSV file", type=["csv"])

    if uploaded is not None:
        try:
            df = load_csv(uploaded)
            if st.session_state.df is None or not df.equals(st.session_state.df):
                st.session_state.df = df
                st.session_state.con = duckdb.connect(database=":memory:")
                st.session_state.con.register("data", df)
                st.session_state.messages = []
                st.session_state.last_result = None
            st.success(f"Loaded **{uploaded.name}** — {len(df):,} rows × {len(df.columns)} cols")
            with st.expander("Preview"):
                st.dataframe(df.head(20), use_container_width=True)
            with st.expander("Schema"):
                st.dataframe(
                    pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str)}),
                    use_container_width=True, hide_index=True,
                )
        except Exception as e:
            st.error(f"Could not load file: {e}")

    st.divider()
    st.caption(
        "Ask things like:\n"
        "- What is the total revenue?\n"
        "- Which product category performed best?\n"
        "- Who are the top 10 customers?\n"
        "- Are there any unusual outliers?\n"
        "- Show only the top 3 of the previous answer."
    )
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.session_state.last_result = None
        st.rerun()

st.title("📊 AI-Powered Data Analyst")

if st.session_state.df is None:
    st.info("Upload a CSV in the sidebar to get started.")
    st.stop()

# --------------------------------------------------------------------------
# Conversation history
# --------------------------------------------------------------------------
for m in st.session_state.messages:
    with st.chat_message("user"):
        st.write(m["question"])
    with st.chat_message("assistant"):
        st.write(m["answer"])
        if m.get("code"):
            with st.expander(f"Generated {m['language']} code"):
                st.code(m["code"], language=m["language"])
        if isinstance(m.get("result_preview"), pd.DataFrame):
            with st.expander("Result table"):
                st.dataframe(m["result_preview"], use_container_width=True)

# --------------------------------------------------------------------------
# New question
# --------------------------------------------------------------------------
question = st.chat_input("Ask a question about your data...")

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                plan = plan_query(
                    question=question,
                    df=st.session_state.df,
                    history=st.session_state.messages,
                    has_last_result=st.session_state.last_result is not None,
                )
            except Exception as e:
                st.error(f"Couldn't reach the model: {e}")
                st.stop()

        if plan.action == "reject":
            answer = plan.reason or "I can't help with that request."
            st.warning(answer)
            st.session_state.messages.append({
                "question": question, "answer": answer,
                "code": None, "language": None, "result_preview": None,
            })
        else:
            code, lang = plan.code or "", (plan.language or "sql").lower()

            if lang == "sql":
                exec_result = run_sql(code, st.session_state.con)
            else:
                exec_result = run_python(code, st.session_state.df, st.session_state.last_result)

            if not exec_result.ok:
                answer = f"I generated an approach but couldn't run it safely: {exec_result.error}"
                st.error(answer)
                st.session_state.messages.append({
                    "question": question, "answer": answer,
                    "code": code, "language": lang, "result_preview": None,
                })
            else:
                value = exec_result.value
                with st.spinner("Writing the answer..."):
                    try:
                        answer = explain_result(question, value)
                    except Exception as e:
                        answer = "Here is the result (couldn't reach the model to summarize it)."
                        st.caption(str(e))

                st.write(answer)

                with st.expander(f"Generated {lang} code"):
                    st.code(code, language=lang)

                result_preview = None
                if isinstance(value, pd.DataFrame):
                    result_preview = value
                    with st.expander("Result table", expanded=True):
                        st.dataframe(value, use_container_width=True)
                elif isinstance(value, pd.Series):
                    result_preview = value.to_frame()
                    with st.expander("Result table", expanded=True):
                        st.dataframe(result_preview, use_container_width=True)
                else:
                    st.metric("Result", value)

                st.session_state.last_result = value
                st.session_state.messages.append({
                    "question": question, "answer": answer,
                    "code": code, "language": lang, "result_preview": result_preview,
                })
