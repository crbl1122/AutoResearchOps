"""
Deterministic pandas code repair — ported verbatim from the original project.

These run BEFORE execution and fix mechanical mistakes LLMs reliably make
(groupby without transform, missing na=False, wrong string case, implicit
str concat on numeric columns). Pure code, no model call.
"""
from __future__ import annotations

def _fix_groupby_transform(code: str) -> str:
    """Deterministically convert groupby().agg() → groupby().transform('agg')."""
    import re
    for agg in ("mean", "sum", "count", "min", "max", "std", "median", "nunique"):
        code = re.sub(
            rf"(df\.groupby\([^)]+\)\[[^\]]+\])\.{agg}\(\)",
            rf"\1.transform('{agg}')",
            code,
        )
    # fix .transform('nunique').transform('sum') → just .transform('nunique')
    code = re.sub(
        r"(df\.groupby\([^)]+\)\[[^\]]+\])\.transform\('nunique'\)\.transform\('[^']+'\)",
        r"\1.transform('nunique')",
        code,
    )
    # fix groupby([list]).size() → groupby([list])['first_col'].transform('count')
    # multi-key groupby .size() returns MultiIndex Series — incompatible with DataFrame index
    def _fix_multikey_size(m):
        groupby_part = m.group(1)
        # extract columns from groupby([...])
        cols_match = re.search(r"\[([^\]]+)\]", groupby_part)
        if cols_match:
            cols_str  = cols_match.group(1)
            # get first column name
            first_col = re.findall(r"['\"]([^'\"]+)['\"]", cols_str)
            if first_col:
                return f"{groupby_part}['{first_col[0]}'].transform('count')"
        return m.group(0)
    code = re.sub(
        r"(df\.groupby\(\[[^\]]+\]\))\.size\(\)(\.transform\(['\"][^'\"]*['\"]\))?",
        _fix_multikey_size,
        code,
    )
    # fix groupby('col')['col2'].apply(lambda x: x.eq('Y').mean()).transform(...)
    # → df['col2'].eq('Y').groupby(df['col']).transform('mean')
    def _fix_apply_eq_transform(m):
        groupby_col = m.group(1)
        target_col  = m.group(2)
        agg         = "mean" if "mean" in m.group(3) else "sum"
        return f"df['{target_col}'].eq('Y').groupby(df['{groupby_col}']).transform('{agg}')"
    code = re.sub(
        r"df\.groupby\(['\"]([^'\"]+)['\"]\)\[['\"]([^'\"]+)['\"]\]"
        r"\.apply\(lambda x: x\.eq\(['\"]Y['\"]\)\.(mean|sum)\(\)\)"
        r"\.transform\(['\"](?:mean|sum)['\"]\)",
        _fix_apply_eq_transform,
        code,
    )
    return code


def _fix_str_contains(code: str) -> str:
    """Add na=False to str.contains() calls that don't already have it."""
    import re
    # match .str.contains('...') or .str.contains("...") without na= already present
    def add_na_false(m):
        inner = m.group(1)
        if "na=" in inner:
            return m.group(0)
        return f".str.contains({inner}, na=False)"
    code = re.sub(r'\.str\.contains\(([^)]+)\)', add_na_false, code)
    return code


def _fix_case_sensitivity(code: str, schema: dict) -> str:
    """Fix string comparisons to use exact case from schema exact_values.

    NOTE: the original project's version of this function used doubled
    braces inside an f-string (`{{col_escaped}}`), which renders as a
    LITERAL `{col_escaped}` rather than interpolating the variable — the
    regex could never match anything, so this fixer silently did nothing.
    Fixed here to actually interpolate `col_escaped`.
    """
    import re
    for col, info in schema.items():
        if info.get("semantic_type") not in ("categorical", "binary_string"):
            continue
        exact_vals = info.get("exact_values", [])
        if not exact_vals:
            continue
        # build map: lowercase → exact case
        case_map = {v.lower(): v for v in exact_vals if v and v != "None"}
        col_escaped = re.escape(col)

        def fix_case(m, case_map=case_map):
            val = m.group(2)
            fixed = case_map.get(val.lower(), val)
            return m.group(1) + fixed + m.group(3)

        # single-quoted values: df['col'] == 'value'
        code = re.sub(
            rf"(df\['{col_escaped}'\]\s*==\s*['\"])([^'\"]+)(['\"])",
            fix_case, code,
        )
        # double-quoted column name: df["col"] == 'value'
        code = re.sub(
            rf'(df\["{col_escaped}"\]\s*==\s*["\'])([^"\']+)(["\'])',
            fix_case, code,
        )
    return code


def _fix_string_concat(code: str, schema: dict) -> str:
    """Auto-add .astype(str) when concatenating a non-string column with strings."""
    import re
    def replace_col(m):
        col = m.group(1)
        info = schema.get(col, {})
        sem = info.get("semantic_type", "")
        if sem in ("numeric_continuous", "categorical_numeric", "binary_numeric"):
            return f"df['{col}'].astype(str)"
        return m.group(0)
    if " + '_' + " in code or "+'_'+" in code or " + \" \" + " in code:
        code = re.sub(r"df\['([^']+)'\]", replace_col, code)
    return code


