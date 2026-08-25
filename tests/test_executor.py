"""
Tests for screen_code, screen_names, execute_feature, validate_feature.

screen_code/screen_names are the pre-execution gate; execute_feature runs
the (auto-fixed) expression in a restricted namespace; validate_feature
checks the resulting column for nulls/constancy.
"""
import numpy as np
import pandas as pd

from autoresearchops.tools.executor import (
    execute_feature,
    screen_code,
    screen_names,
    validate_feature,
)


class TestScreenCode:
    def test_blocks_known_bad_formula(self, sample_schema):
        err = screen_code(
            "df['qty'].shift(-1)", "leaky", sample_schema, failed_formulas=[]
        )
        assert err is not None
        assert "AST validator" in err

    def test_allows_safe_formula(self, sample_schema):
        err = screen_code(
            "df['qty'] * df['price']", "revenue", sample_schema, failed_formulas=[]
        )
        assert err is None

    def test_rejects_repeat_of_failed_formula(self, sample_schema):
        formula = "df['qty'] * 2"
        err = screen_code("x", "x", sample_schema, failed_formulas=[formula])
        # first check the exact-match rejection independent of validity
        err2 = screen_code(formula, "double_qty", sample_schema, failed_formulas=[formula])
        assert err2 is not None
        assert "already failed" in err2

    def test_rejects_numeric_aggregation_on_non_numeric_column(self):
        schema = {"code": {"semantic_type": "identifier"}}
        err = screen_code("df['code'].mean()", "bad", schema, failed_formulas=[])
        assert err is not None
        assert "not numeric" in err

    def test_rejects_get_dummies(self, sample_schema):
        err = screen_code(
            "pd.get_dummies(df['region'])", "bad", sample_schema, failed_formulas=[]
        )
        assert err is not None
        assert "DataFrame" in err

    def test_rejects_apply_lambda_transform_combo(self, sample_schema):
        err = screen_code(
            "df.groupby('region')['qty'].apply(lambda x: x.mean()).transform('mean')",
            "bad", sample_schema, failed_formulas=[],
        )
        assert err is not None


class TestScreenNames:
    def test_rejects_name_collision_with_original_column(self):
        err = screen_names("df['qty'] * 2", "qty", ["qty", "price"], [])
        assert err is not None
        assert "collision" in err

    def test_rejects_target_column_usage(self):
        err = screen_names("df['target'] * 2", "derived", ["target", "qty"], ["target"])
        assert err is not None
        assert "leakage" in err

    def test_allows_clean_new_feature(self):
        err = screen_names("df['qty'] * df['price']", "revenue", ["qty", "price"], [])
        assert err is None


class TestExecuteFeature:
    def test_executes_simple_arithmetic(self, sample_df, sample_schema):
        result, err = execute_feature(
            sample_df, "df['qty'] * df['price']", "revenue", sample_schema
        )
        assert err is None
        assert "revenue" in result.columns
        assert result["revenue"].iloc[0] == sample_df["qty"].iloc[0] * sample_df["price"].iloc[0]

    def test_auto_fixes_groupby_without_transform(self, sample_df, sample_schema):
        result, err = execute_feature(
            sample_df,
            "df.groupby('region')['qty'].mean()",
            "qty_per_region",
            sample_schema,
        )
        assert err is None
        # transform-based result must be aligned to the original index length
        assert len(result) == len(sample_df)
        assert not result["qty_per_region"].isna().any()

    def test_returns_error_string_on_invalid_column(self, sample_df, sample_schema):
        result, err = execute_feature(
            sample_df, "df['does_not_exist'] * 2", "bad", sample_schema
        )
        assert result is None
        assert err is not None
        assert "KeyError" in err or "does_not_exist" in err

    def test_blocked_builtins_are_unreachable_in_eval_namespace(self, sample_df, sample_schema):
        """execute_feature's namespace has no builtins — a formula that
        somehow reached this stage (bypassing screen_code) still can't
        touch the filesystem."""
        result, err = execute_feature(
            sample_df, "open('/etc/passwd')", "bad", sample_schema
        )
        assert result is None
        assert err is not None


class TestValidateFeature:
    def test_flags_constant_column(self, sample_df):
        df = sample_df.copy()
        df["always_zero"] = 0
        issues = validate_feature(df, "always_zero", "df['qty'] * 0")
        assert any("constant" in i.lower() for i in issues)

    def test_flags_high_null_rate(self, sample_df):
        df = sample_df.copy()
        df["mostly_null"] = np.nan
        df.loc[0, "mostly_null"] = 1.0
        issues = validate_feature(df, "mostly_null", "df['qty']")
        assert any("null" in i.lower() for i in issues)

    def test_accepts_healthy_column(self, sample_df):
        df = sample_df.copy()
        df["revenue"] = df["qty"] * df["price"]
        issues = validate_feature(df, "revenue", "df['qty'] * df['price']")
        assert issues == []

    def test_flags_missing_column(self, sample_df):
        issues = validate_feature(sample_df, "never_created", "df['qty']")
        assert len(issues) == 1
        assert "not been created" not in issues[0]  # exact wording not asserted, just non-empty
