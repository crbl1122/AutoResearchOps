"""
Tests for deterministic code repair — the fixers that run before execution.

These correct mechanical mistakes LLMs reliably make. Pure functions, no
model call, so every case here should be exact and reproducible.
"""
from autoresearchops.tools.codefix import (
    _fix_case_sensitivity,
    _fix_groupby_transform,
    _fix_str_contains,
    _fix_string_concat,
)


class TestGroupbyTransform:
    def test_converts_mean_to_transform(self):
        result = _fix_groupby_transform("df.groupby('region')['qty'].mean()")
        assert "transform('mean')" in result
        assert ".mean()" not in result.replace("transform('mean')", "")

    def test_converts_sum_to_transform(self):
        result = _fix_groupby_transform("df.groupby('region')['qty'].sum()")
        assert "transform('sum')" in result

    def test_leaves_existing_transform_alone(self):
        code = "df.groupby('region')['qty'].transform('mean')"
        assert _fix_groupby_transform(code) == code

    def test_leaves_non_groupby_code_alone(self):
        code = "df['qty'] * df['price']"
        assert _fix_groupby_transform(code) == code


class TestStringConcat:
    def test_adds_astype_str_to_numeric_column(self):
        result = _fix_string_concat(
            "df['qty'] + '_' + df['region']",
            {"qty": {"semantic_type": "numeric_continuous"}, "region": {"semantic_type": "categorical"}},
        )
        assert "df['qty'].astype(str)" in result

    def test_does_not_touch_already_string_column(self):
        result = _fix_string_concat(
            "df['region'] + '_' + df['region']",
            {"region": {"semantic_type": "categorical"}},
        )
        assert result.count(".astype(str)") == 0

    def test_ignores_code_without_concat(self):
        code = "df['qty'] * 2"
        assert _fix_string_concat(code, {}) == code

    def test_known_issue_double_astype_on_already_fixed_code(self):
        """
        Documents a known, harmless quirk inherited from the original
        LangGraph project: if the LLM already writes .astype(str) itself,
        the regex re-applies the fix and doubles it. The result is still
        functionally correct (astype(str) is idempotent on strings) but
        redundant. Left as-is to keep parity with the original behaviour;
        safe to tighten later with a lookahead that skips columns already
        followed by `.astype(str)`.
        """
        code = "df['qty'].astype(str) + '_' + df['region'].astype(str)"
        result = _fix_string_concat(
            code, {"qty": {"semantic_type": "numeric_continuous"}}
        )
        assert ".astype(str).astype(str)" in result  # documents current behaviour
        # still evaluates fine — double astype(str) on a string is a no-op
        import pandas as pd

        df = pd.DataFrame({"qty": [1, 2], "region": ["a", "b"]})
        series = eval(result, {"df": df, "pd": pd})
        assert list(series) == ["1_a", "2_b"]


class TestCaseSensitivity:
    def test_fixes_wrong_case_against_schema(self):
        schema = {"region": {"semantic_type": "categorical", "exact_values": ["North", "South"]}}
        result = _fix_case_sensitivity("df['region'] == 'north'", schema)
        assert "'North'" in result

    def test_leaves_correct_case_alone(self):
        schema = {"region": {"semantic_type": "categorical", "exact_values": ["North", "South"]}}
        code = "df['region'] == 'North'"
        assert _fix_case_sensitivity(code, schema) == code


class TestStrContains:
    def test_adds_na_false(self):
        result = _fix_str_contains("df['code'].str.contains('item')")
        assert "na=False" in result

    def test_leaves_existing_na_arg_alone(self):
        code = "df['code'].str.contains('item', na=False)"
        assert _fix_str_contains(code) == code
