"""
Deterministic ingestion nodes: load_csv and schema_analyzer.

Both are plain functions — ADK wraps them as FunctionNodes. Zero LLM calls,
zero cost. Parameters are bound from `ctx.state` by name.
"""
from __future__ import annotations

import re

import pandas as pd

from google.adk import Context

from ..config import DEFAULT_SAMPLE_CSV
from ..tools.storage import df_to_path, path_to_df, read_csv_smart


# ── load_csv ────────────────────────────────────────────────────────────────────

async def load_csv(ctx: Context, input_path: str = DEFAULT_SAMPLE_CSV) -> dict:
    """Read the CSV, cache it to parquet, and record its columns in state.

    `input_path` defaults to a bundled sample dataset. This matters when the
    graph is triggered from a generic chat UI (ADK's own web UI) rather than
    the `main.py` CLI: the CLI pre-seeds session state with input_path before
    the first run, but a bare chat message starts with empty state, so a
    required parameter with no default raises immediately.
    """
    df = read_csv_smart(input_path)
    path = df_to_path(df, ctx.run_id)

    ctx.state["df"] = path
    ctx.state["original_columns"] = df.columns.tolist()

    print(f"[load_csv] Loaded {len(df)} rows × {len(df.columns)} cols → {path}")
    return {"rows": len(df), "columns": df.columns.tolist()}


# ── schema_analyzer ─────────────────────────────────────────────────────────────

def _infer_semantic_type(col: pd.Series) -> str:
    """Deterministically infer a semantic type from a pandas Series."""
    if pd.api.types.is_datetime64_any_dtype(col):
        return "datetime"

    if pd.api.types.is_numeric_dtype(col):
        nunique = col.nunique()
        if nunique == 2:
            return "binary_numeric"
        if nunique <= 20:
            return "categorical_numeric"
        return "numeric_continuous"

    if pd.api.types.is_object_dtype(col) or pd.api.types.is_string_dtype(col):
        non_null = col.dropna()
        if len(non_null) == 0:
            return "unknown"

        nunique = col.nunique(dropna=True)
        sample = non_null.unique()[:10].tolist()
        sample_lower = {str(v).lower().strip() for v in sample if v is not None}

        for binary_set in ({"y", "n"}, {"yes", "no"}, {"true", "false"}, {"0", "1"}):
            if sample_lower <= binary_set:
                return "binary_string"

        if any(re.match(r"\d{4}-\d{2}-\d{2}", str(v)) for v in sample[:3] if v):
            return "date_string"

        if nunique > len(non_null) * 0.9:
            return "identifier"

        return "categorical"

    return "other"


async def schema_analyzer(ctx: Context) -> dict:
    """Profile every column and flag target columns. Pure Python, no LLM."""
    df = path_to_df(ctx.state["df"])
    targets = list(ctx.state.get("target_columns", []))

    schema: dict = {}
    for col in df.columns:
        series = df[col]
        nunique = int(series.nunique(dropna=True))
        entry = {
            "dtype":         str(series.dtype),
            "semantic_type": _infer_semantic_type(series),
            "null_pct":      float(round(series.isna().mean() * 100, 1)),
            "unique":        nunique,
            "sample_values": [
                v.item() if hasattr(v, "item") else v
                for v in series.dropna().head(5).tolist()
            ],
            "is_target":     col in targets,
        }
        if nunique <= 30:
            entry["exact_values"] = sorted(
                str(v) for v in series.dropna().unique().tolist()
            )
        schema[col] = entry

    ctx.state["column_schema"] = schema

    print(f"[schema_analyzer] Profiled {len(schema)} columns:")
    for col, info in schema.items():
        flag = " ← TARGET" if info["is_target"] else ""
        print(
            f"  {col!r}: {info['semantic_type']} "
            f"({info['unique']} unique, {info['null_pct']}% null){flag}"
        )

    return {"columns_profiled": len(schema), "targets": targets}


# ── prompt helper (shared by several agents) ────────────────────────────────────

def format_schema_for_prompt(schema: dict, max_cols: int = 20) -> str:
    """Format a column schema as a compact, prompt-friendly block."""
    lines = ["Column schema:"]
    for col, info in list(schema.items())[:max_cols]:
        target_note = " [TARGET — do not use]" if info.get("is_target") else ""
        null_note = f", {info['null_pct']}% null" if info["null_pct"] > 0 else ""

        if (
            info["semantic_type"] in ("binary_string", "categorical")
            and "exact_values" in info
            and info["unique"] <= 10
        ):
            vals_str = f", values: {info['exact_values'][:6]}"
        else:
            vals_str = f", sample: {info['sample_values'][:3]}"

        lines.append(
            f"  {col!r}: {info['semantic_type']}{null_note}{vals_str}{target_note}"
        )
    return "\n".join(lines)
