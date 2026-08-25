"""
Tests for the remaining deterministic routing nodes:
capture_plans (dedup + cap), gate_candidates (branch decision + state
key regression guard) and resolve_ranked_features (spec re-attachment).
"""
import pytest

from autoresearchops.nodes.routing import (
    capture_plans,
    gate_candidates,
    resolve_ranked_features,
)


class TestCapturePlans:
    @pytest.mark.asyncio
    async def test_deduplicates_identical_formulas(self, ctx_with_df):
        ctx_with_df.state["max_features"] = 5
        features = [
            {"feature_name": "a", "description": "x", "pandas_code": "df['qty'] * 2"},
            {"feature_name": "b", "description": "y", "pandas_code": "df['qty'] * 2"},  # duplicate formula
            {"feature_name": "c", "description": "z", "pandas_code": "df['qty'] * 3"},
        ]
        result = await capture_plans(ctx_with_df, {"features": features})
        formulas = [f["pandas_code"] for f in result]
        assert len(formulas) == len(set(formulas))
        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_respects_max_features_cap(self, ctx_with_df):
        ctx_with_df.state["max_features"] = 2
        features = [
            {"feature_name": f"f{i}", "description": "x", "pandas_code": f"df['qty'] * {i}"}
            for i in range(5)
        ]
        result = await capture_plans(ctx_with_df, {"features": features})
        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_handles_empty_input_gracefully(self, ctx_with_df):
        ctx_with_df.state["max_features"] = 3
        result = await capture_plans(ctx_with_df, {"features": []})
        assert result == []

    @pytest.mark.asyncio
    async def test_stores_planned_features_in_state(self, ctx_with_df):
        ctx_with_df.state["max_features"] = 5
        features = [{"feature_name": "a", "description": "x", "pandas_code": "df['qty'] * 2"}]
        await capture_plans(ctx_with_df, {"features": features})
        assert ctx_with_df.state["planned_features"] == features


class TestGateCandidates:
    @pytest.mark.asyncio
    async def test_routes_continue_when_features_exist(self, ctx_with_df):
        ctx_with_df.state["feasible"] = {
            "features": [{"name": "a", "description": "x", "needs": ["qty"], "formula_hint": ""}],
            "infeasible": [],
        }
        ctx_with_df.state["feature_candidates"] = {"features": []}
        event = await gate_candidates(ctx_with_df, None)
        assert event.actions.route == "continue"

    @pytest.mark.asyncio
    async def test_routes_empty_when_no_features(self, ctx_with_df):
        ctx_with_df.state["feasible"] = {"features": [], "infeasible": ["some_idea"]}
        ctx_with_df.state["feature_candidates"] = {"features": []}
        event = await gate_candidates(ctx_with_df, None)
        assert event.actions.route == "empty"

    @pytest.mark.asyncio
    async def test_reads_the_correct_state_key_written_by_output_key(self, ctx_with_df):
        """Regression test: map_to_columns_agent has output_key='feasible',
        so ADK writes its structured output to ctx.state['feasible'] — NOT
        ctx.state['feasible_features']. An earlier version of this function
        read the wrong key and always saw an empty list, silently skipping
        straight to recommendations on every run."""
        ctx_with_df.state["feasible_features"] = []  # wrong key, must be ignored
        ctx_with_df.state["feasible"] = {
            "features": [{"name": "a", "description": "x", "needs": [], "formula_hint": ""}],
            "infeasible": [],
        }
        ctx_with_df.state["feature_candidates"] = {"features": []}
        event = await gate_candidates(ctx_with_df, None)
        assert event.actions.route == "continue"

    @pytest.mark.asyncio
    async def test_stashes_full_feature_specs_for_later_lookup(self, ctx_with_df):
        feature = {"name": "a", "description": "x", "needs": ["qty"], "formula_hint": "df['qty']"}
        ctx_with_df.state["feasible"] = {"features": [feature], "infeasible": []}
        ctx_with_df.state["feature_candidates"] = {"features": []}
        await gate_candidates(ctx_with_df, None)
        assert ctx_with_df.state["feasible_full"] == [feature]


class TestResolveRankedFeatures:
    @pytest.mark.asyncio
    async def test_reattaches_full_spec_in_ranked_order(self, ctx_with_df):
        ctx_with_df.state["feasible_full"] = [
            {"name": "a", "description": "A", "needs": [], "formula_hint": "hint_a"},
            {"name": "b", "description": "B", "needs": [], "formula_hint": "hint_b"},
        ]
        result = await resolve_ranked_features(ctx_with_df, {"ranked": ["b", "a"]})
        assert [f["name"] for f in result] == ["b", "a"]
        assert result[0]["formula_hint"] == "hint_b"

    @pytest.mark.asyncio
    async def test_drops_ranked_names_not_in_feasible_set(self, ctx_with_df):
        ctx_with_df.state["feasible_full"] = [
            {"name": "a", "description": "A", "needs": [], "formula_hint": "hint_a"},
        ]
        result = await resolve_ranked_features(ctx_with_df, {"ranked": ["a", "hallucinated"]})
        assert [f["name"] for f in result] == ["a"]

    @pytest.mark.asyncio
    async def test_falls_back_to_feasible_order_if_ranking_empty(self, ctx_with_df):
        ctx_with_df.state["feasible_full"] = [
            {"name": "a", "description": "A", "needs": [], "formula_hint": "hint_a"},
        ]
        result = await resolve_ranked_features(ctx_with_df, {"ranked": []})
        assert [f["name"] for f in result] == ["a"]
