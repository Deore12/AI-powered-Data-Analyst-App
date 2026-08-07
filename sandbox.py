"""
sandbox.py
----------
Defense-in-depth execution layer for LLM-generated code.

Two execution paths are supported:
  1. SQL  (preferred) -> run against an in-memory DuckDB table called `data`
  2. Python/Pandas     -> run in a heavily restricted exec() environment

Neither path trusts the LLM. Every piece of generated code is validated
against an allow/deny list *before* it is executed, and Python execution
runs with a stripped-down builtins dict and a wall-clock timeout.
"""

from __future__ import annotations

import re
import signal
import contextlib
import io
from dataclasses import dataclass
from typing import Any, Optional

import pandas as pd
import numpy as np
import duckdb


class UnsafeCodeError(Exception):
    """Raised when generated code trips a safety check."""


@dataclass
class ExecutionResult:
    ok: bool
    value: Any = None            # DataFrame, Series, or scalar
    error: Optional[str] = None
    stdout: str = ""


# --------------------------------------------------------------------------
# SQL execution
# --------------------------------------------------------------------------

# Anything beyond a read-only SELECT/WITH is rejected. This blocks attempts
# to mutate state, touch the filesystem, load extensions, or run multiple
# statements smuggled in via semicolons.
_SQL_FORBIDDEN = re.compile(
    r"\b(ATTACH|DETACH|COPY|PRAGMA|INSTALL|LOAD|CREATE|DROP|DELETE|UPDATE|"
    r"INSERT|ALTER|EXPORT|IMPORT|CALL|SET|VACUUM|GRANT|REVOKE|EXECUTE)\b",
    re.IGNORECASE,
)


def validate_sql(query: str) -> None:
    q = query.strip().rstrip(";")
    if not q:
        raise UnsafeCodeError("Empty query.")
    if ";" in q:
        raise UnsafeCodeError("Multiple statements are not allowed.")
    if not re.match(r"^\s*(SELECT|WITH)\b", q, re.IGNORECASE):
        raise UnsafeCodeError("Only SELECT / WITH (read-only) queries are allowed.")
    if _SQL_FORBIDDEN.search(q):
        raise UnsafeCodeError("Query contains a disallowed keyword (DDL/DML/system).")
    if "read_csv" in q.lower() or "read_parquet" in q.lower() or "'file" in q.lower():
        raise UnsafeCodeError("Reading external files from SQL is not allowed.")


def run_sql(query: str, con: duckdb.DuckDBPyConnection) -> ExecutionResult:
    try:
        validate_sql(query)
        df = con.execute(query.strip().rstrip(";")).fetchdf()
        return ExecutionResult(ok=True, value=df)
    except UnsafeCodeError as e:
        return ExecutionResult(ok=False, error=f"Blocked unsafe SQL: {e}")
    except Exception as e:
        return ExecutionResult(ok=False, error=f"SQL error: {e}")


# --------------------------------------------------------------------------
# Python / pandas execution
# --------------------------------------------------------------------------

_PY_FORBIDDEN_PATTERNS = [
    r"\bimport\b", r"\b__\w+__\b", r"\bopen\s*\(", r"\bexec\s*\(",
    r"\beval\s*\(", r"\bcompile\s*\(", r"\bos\.", r"\bsys\.",
    r"\bsubprocess\b", r"\bsocket\b", r"\brequests\b", r"\bshutil\b",
    r"\bpathlib\b", r"\bglobals\s*\(", r"\blocals\s*\(", r"\bgetattr\s*\(",
    r"\bsetattr\s*\(", r"\bdelattr\s*\(", r"\binput\s*\(", r"\bhelp\s*\(",
    r"\bbreakpoint\s*\(", r"\.to_csv\s*\(", r"\.to_excel\s*\(",
    r"\.to_pickle\s*\(", r"\bwrite\s*\(",
]
_PY_FORBIDDEN_RE = re.compile("|".join(_PY_FORBIDDEN_PATTERNS))


def validate_python(code: str) -> None:
    if not code.strip():
        raise UnsafeCodeError("Empty code.")
    if _PY_FORBIDDEN_RE.search(code):
        raise UnsafeCodeError(
            "Generated code touches imports, file I/O, or system internals "
            "and was blocked."
        )


class _Timeout:
    """POSIX wall-clock timeout using SIGALRM (Linux server only)."""

    def __init__(self, seconds: int):
        self.seconds = seconds

    def _handler(self, signum, frame):
        raise TimeoutError("Code execution timed out.")

    def __enter__(self):
        if hasattr(signal, "SIGALRM"):
            self._old = signal.signal(signal.SIGALRM, self._handler)
            signal.alarm(self.seconds)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)
            signal.signal(signal.SIGALRM, self._old)


_SAFE_BUILTINS = {
    name: __builtins__[name] if isinstance(__builtins__, dict) else getattr(__builtins__, name)
    for name in [
        "len", "range", "sum", "min", "max", "sorted", "list", "dict", "set",
        "tuple", "str", "int", "float", "bool", "enumerate", "zip", "round",
        "abs", "map", "filter", "any", "all", "reversed", "True", "False", "None",
    ]
}


def run_python(code: str, df: pd.DataFrame, last_result=None, timeout_s: int = 5) -> ExecutionResult:
    try:
        validate_python(code)
    except UnsafeCodeError as e:
        return ExecutionResult(ok=False, error=f"Blocked unsafe code: {e}")

    safe_globals = {
        "__builtins__": _SAFE_BUILTINS,
        "pd": pd,
        "np": np,
        "df": df.copy(),
        "last_result": last_result.copy() if isinstance(last_result, (pd.DataFrame, pd.Series)) else last_result,
    }
    safe_locals: dict = {}
    stdout_buf = io.StringIO()

    try:
        with _Timeout(timeout_s), contextlib.redirect_stdout(stdout_buf):
            exec(code, safe_globals, safe_locals)
    except TimeoutError as e:
        return ExecutionResult(ok=False, error=str(e), stdout=stdout_buf.getvalue())
    except Exception as e:
        return ExecutionResult(ok=False, error=f"Execution error: {type(e).__name__}: {e}",
                                stdout=stdout_buf.getvalue())

    if "result" not in safe_locals:
        return ExecutionResult(
            ok=False,
            error="Generated code did not assign a `result` variable.",
            stdout=stdout_buf.getvalue(),
        )

    return ExecutionResult(ok=True, value=safe_locals["result"], stdout=stdout_buf.getvalue())
