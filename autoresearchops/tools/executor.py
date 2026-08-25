"""
Feature execution and validation — the only module that touches the DataFrame.

Ported from the original `nodes/execution.py`. All guards are deterministic:
no LLM can talk its way past them. Exceptions are deliberately allowed to
propagate where ADK should see them; guard violations are returned as data.
"""
from __future__ import annotations

import re
import traceback

import numpy as np
import pandas as pd

from .ast_validator import assert_safe
from .codefix import (
    _fix_case_sensitivity,
    _fix_groupby_transform,
    _fix_str_contains,
    _fix_string_concat,
)

_EVAL_NAMESPACE = {
    "__builtins__": {},
    "pd": pd,
    "np": np,
    "int": int,
    "float": float,
    "str": str,
    "bool": bool,
    "isinstance": isinstance,
    "len": len,
    "set": set,
    "list": list,
    "dict": dict,
    "tuple": tuple,
}

_NUMERIC_OPS = (".var()", ".mean()", ".std()", ".sum()", ".min()", ".max()")
_NON_NUMERIC_SEMANTICS = ("binary_string", "categorical", "identifier", "text")


# ── Static screening (pre-execution) ────────────────────────────────────────────

def screen_code(
    pandas_code: str,
    feature_name: str,
    column_schema: dict,
    failed_formulas: list[str],
) -> str | None:
    """Deterministic pre-execution screening.

    Returns an error string if the code must not run, else None.
    Order matters: cheapest and most specific checks first.
    """
    # never retry a formula that already failed anywhere in this run
    if pandas_code in failed_formulas:
        return f"Formula already failed — skipping: {pandas_code}"

    # numeric aggregation on a non-numeric column
    for col in re.findall(r"df\['([^']+)'\]", pandas_code):
        sem = column_schema.get(col, {}).get("semantic_type", "")
        if sem in _NON_NUMERIC_SEMANTICS:
            for op in _NUMERIC_OPS:
                if f"df['{col}']{op}" in pandas_code or f'df["{col}"]{op}' in pandas_code:
                    return (
                        f"Column '{col}' is {sem} (not numeric) — "
                        f"operation {op} is invalid on this dtype."
                    )

    # groupby().apply(lambda).transform() — apply reduces dims before transform runs
    if re.search(r"\.apply\(lambda.*\)\.transform\(", pandas_code):
        return (
            "groupby().apply(lambda).transform() fails — apply() reduces to scalar "
            "per group before transform() can run. Use groupby().transform(lambda) "
            "directly, or rewrite as: "
            "df['col'].eq('value').groupby(df['group']).transform('mean')"
        )

    # unstack().stack() — MultiIndex Series incompatible with df index
    if ".unstack(" in pandas_code and ".stack(" in pandas_code:
        return (
            "unstack().stack() returns a MultiIndex Series — incompatible with "
            "DataFrame index. Use groupby().transform() instead to keep alignment."
        )

    # get_dummies returns a DataFrame, not a Series
    if "get_dummies" in pandas_code:
        return (
            "pd.get_dummies() returns a DataFrame not a Series — cannot assign as a "
            "single column. Use df['col'].astype('category').cat.codes for integer "
            "label encoding, or df['col'].map({val: idx, ...}) for explicit mapping."
        )

    # AST safety gate — the hard security boundary
    try:
        assert_safe(pandas_code)
    except ValueError as e:
        return f"AST validator blocked '{feature_name}': {e}"

    return None


def screen_names(
    pandas_code: str,
    feature_name: str,
    original_columns: list[str],
    target_columns: list[str],
) -> str | None:
    """Reject collisions with original columns and any use of target columns."""
    if feature_name in original_columns:
        return (
            f"Name collision: '{feature_name}' is an original CSV column. "
            f"Propose a different name that reflects the transformation applied."
        )
    used_targets = [c for c in target_columns if c in pandas_code]
    if used_targets:
        return (
            f"Target leakage: formula references target column(s) {used_targets}. "
            f"These columns must never be used in feature engineering."
        )
    return None


# ── Execution ───────────────────────────────────────────────────────────────────

def execute_feature(
    df: pd.DataFrame,
    pandas_code: str,
    feature_name: str,
    column_schema: dict,
) -> tuple[pd.DataFrame | None, str | None]:
    """Apply deterministic fixes, evaluate the expression, attach the column.

    Returns (dataframe, None) on success or (None, error_string) on failure.
    The eval namespace has no builtins and only pandas/numpy exposed.
    """
    df = df.copy()

    # auto-convert object columns that parse cleanly as dates
    for col in df.columns:
        if df[col].dtype == object:
            try:
                df[col] = pd.to_datetime(df[col], format="mixed")
            except Exception:
                pass

    fixed = _fix_groupby_transform(pandas_code)
    fixed = _fix_str_contains(fixed)
    fixed = _fix_case_sensitivity(fixed, column_schema)
    fixed = _fix_string_concat(fixed, column_schema)
    if fixed != pandas_code:
        print(f"[execute] Auto-fixed: {pandas_code}")
        print(f"[execute]          → {fixed}")

    try:
        series = eval(fixed, {**_EVAL_NAMESPACE, "df": df})  # noqa: S307
    except Exception:
        return None, traceback.format_exc()

    df[feature_name] = series
    return df, None


# ── Post-execution validation ───────────────────────────────────────────────────

def validate_feature(df: pd.DataFrame, feature_name: str, pandas_code: str) -> list[str]:
    """Check the new column for nulls, constancy, dtype and trivial variance."""
    issues: list[str] = []

    if feature_name not in df.columns:
        return [f"Column '{feature_name}' was not created (likely an execution error)."]

    col = df[feature_name]

    null_pct = col.isna().mean()
    if null_pct > 0.5:
        issues.append(f"'{feature_name}' has {null_pct:.0%} null values — too many.")

    if col.nunique() <= 1:
        issues.append(
            f"'{feature_name}' is constant (every value is {col.iloc[0]!r}) — zero variance."
        )

    if (
        col.dtype in ("int64", "int32", "float64")
        and col.nunique() == 2
        and "nunique" in (pandas_code or "")
    ):
        issues.append(
            f"'{feature_name}' has only 2 unique values from a nunique aggregation — "
            f"likely all groups have the same count. Zero predictive variance."
        )

    if "timedelta" in str(col.dtype):
        issues.append(
            f"'{feature_name}' is timedelta64 — ML models need numeric. "
            f"Use .dt.days // 365 to convert to integer years."
        )

    if col.dtype == object and col.nunique() > len(df) * 0.05:
        print(
            f"[validate] Warning: '{feature_name}' has high cardinality "
            f"({col.nunique()} unique / {len(df)} rows)."
        )

    return issues
