"""
Tests for the deterministic overrides in apply_verdicts.

This is the layer that corrects the chain-of-thought validator's verdict
using cheap, exact checks — code overrides the LLM, never the reverse.
Each test gives the LLM verdict a WRONG answer on purpose, to prove the
override — not the LLM — decides the outcome.
"""
import pytest

from autoresearchops.nodes.routing import apply_verdicts


def _verdict(feature_name, verdict, drop_reason="", leakage_check="none"):
    return {
        "feature_name": feature_name,
        "grouping_col": "none",
        "date_usage": "none",
        "leakage_check": leakage_check,
        "hint_check": "n/a",
        "verdict": verdict,
        "drop_reason": drop_reason,
    }


class TestTargetLeakageOverride:
    @pytest.mark.asyncio
    async def test_drops_feature_using_target_even_if_llm_says_keep(self, ctx_with_df):
        ctx_with_df.state["planned_features"] = [
            {"feature_name": "leaky", "description": "x", "pandas_code": "df['target'] * 2"},
        ]
        result = await apply_verdicts(
            ctx_with_df, {"verdicts": [_verdict("leaky", "keep")]}
        )
        names = [f["feature_name"] for f in result]
        assert "leaky" not in names
        assert any("target" in d.lower() for d in ctx_with_df.state["dropped_features"])


class TestCardinalityOverride:
    @pytest.mark.asyncio
    async def test_keeps_low_cardinality_concat_despite_llm_drop(self, ctx_with_df):
        # region has only 2 unique values -> product well under threshold
        ctx_with_df.state["planned_features"] = [
            {
                "feature_name": "region_pair",
                "description": "x",
                "pandas_code": "df['region'] + '_' + df['region']",
            },
        ]
        result = await apply_verdicts(
            ctx_with_df,
            {"verdicts": [_verdict("region_pair", "drop", drop_reason="high cardinality concat")]},
        )
        names = [f["feature_name"] for f in result]
        assert "region_pair" in names

    @pytest.mark.asyncio
    async def test_drops_high_cardinality_concat_despite_llm_keep(self, ctx_with_df):
        # code has 60 unique values -> product way over threshold
        ctx_with_df.state["planned_features"] = [
            {
                "feature_name": "code_pair",
                "description": "x",
                "pandas_code": "df['code'] + '_' + df['code']",
            },
        ]
        result = await apply_verdicts(
            ctx_with_df, {"verdicts": [_verdict("code_pair", "keep")]}
        )
        names = [f["feature_name"] for f in result]
        assert "code_pair" not in names


class TestCohortStatisticOverride:
    @pytest.mark.asyncio
    async def test_keeps_groupby_count_despite_low_cardinality_drop_reason(self, ctx_with_df):
        ctx_with_df.state["planned_features"] = [
            {
                "feature_name": "count_per_region",
                "description": "x",
                "pandas_code": "df.groupby('region')['qty'].transform('count')",
            },
        ]
        result = await apply_verdicts(
            ctx_with_df,
            {"verdicts": [_verdict(
                "count_per_region", "drop",
                drop_reason="low cardinality — only two groups",
            )]},
        )
        names = [f["feature_name"] for f in result]
        assert "count_per_region" in names


class TestPositiveShiftOverride:
    @pytest.mark.asyncio
    async def test_keeps_positive_shift_despite_leakage_flagged_drop(self, ctx_with_df):
        ctx_with_df.state["planned_features"] = [
            {
                "feature_name": "qty_lag",
                "description": "x",
                "pandas_code": "df['qty'].shift(3)",
            },
        ]
        result = await apply_verdicts(
            ctx_with_df,
            {"verdicts": [_verdict(
                "qty_lag", "drop",
                drop_reason="shift() usage assumed leakage",
                leakage_check="shift detected",
            )]},
        )
        names = [f["feature_name"] for f in result]
        assert "qty_lag" in names

    @pytest.mark.asyncio
    async def test_does_not_override_negative_shift(self, ctx_with_df):
        """A genuinely negative shift must NOT be rescued by this override —
        only a DROP verdict citing 'shift' on a POSITIVE shift gets flipped."""
        ctx_with_df.state["planned_features"] = [
            {
                "feature_name": "qty_future",
                "description": "x",
                "pandas_code": "df['qty'].shift(-3)",
            },
        ]
        result = await apply_verdicts(
            ctx_with_df,
            {"verdicts": [_verdict(
                "qty_future", "drop",
                drop_reason="shift() usage — future leakage",
                leakage_check="shift(-3) detected",
            )]},
        )
        names = [f["feature_name"] for f in result]
        assert "qty_future" not in names


class TestNoOpWhenLlmAlreadyCorrect:
    @pytest.mark.asyncio
    async def test_keep_verdict_with_no_trigger_is_kept(self, ctx_with_df):
        ctx_with_df.state["planned_features"] = [
            {"feature_name": "revenue", "description": "x", "pandas_code": "df['qty'] * df['price']"},
        ]
        result = await apply_verdicts(
            ctx_with_df, {"verdicts": [_verdict("revenue", "keep")]}
        )
        assert [f["feature_name"] for f in result] == ["revenue"]

    @pytest.mark.asyncio
    async def test_drop_verdict_with_no_trigger_is_dropped(self, ctx_with_df):
        ctx_with_df.state["planned_features"] = [
            {"feature_name": "useless", "description": "x", "pandas_code": "df['qty'] * 0"},
        ]
        result = await apply_verdicts(
            ctx_with_df,
            {"verdicts": [_verdict("useless", "drop", drop_reason="zero variance")]},
        )
        assert result == []


class TestFallbackWhenAllDropped:
    @pytest.mark.asyncio
    async def test_legitimate_all_drop_verdict_is_NOT_overridden(self, ctx_with_df):
        """A validator that reviewed the feature and correctly dropped it
        must not be second-guessed just because the result is empty."""
        ctx_with_df.state["planned_features"] = [
            {"feature_name": "a", "description": "x", "pandas_code": "df['qty'] * 2"},
        ]
        result = await apply_verdicts(
            ctx_with_df,
            {"verdicts": [_verdict("a", "drop", drop_reason="not useful")]},
        )
        assert result == []

    @pytest.mark.asyncio
    async def test_falls_back_to_original_plan_when_verdicts_are_missing(self, ctx_with_df):
        """A parsing hiccup that returns NO verdicts at all must not zero
        out the whole run — fall back to the unreviewed plan instead."""
        ctx_with_df.state["planned_features"] = [
            {"feature_name": "a", "description": "x", "pandas_code": "df['qty'] * 2"},
        ]
        result = await apply_verdicts(ctx_with_df, {"verdicts": []})
        assert [f["feature_name"] for f in result] == ["a"]
