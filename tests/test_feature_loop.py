"""
Tests for build_one_feature (single-attempt build) and feature_loop
(retry with a growing blacklist).

Both are decorated with `@node`; ADK's decorator keeps the original async
function reachable via `._func`, so tests call the real logic directly
without a Workflow/Runner.
"""
import pytest

from autoresearchops.nodes.feature_loop import build_one_feature, feature_loop
from autoresearchops.schemas import FeaturePlan


class TestBuildOneFeature:
    @pytest.mark.asyncio
    async def test_passes_a_valid_feature(self, ctx_with_df):
        plan = {
            "feature_name": "revenue",
            "description": "qty times price",
            "pandas_code": "df['qty'] * df['price']",
        }
        result = await build_one_feature._func(ctx_with_df, plan)
        assert result["ok"] is True
        assert result["feature_name"] == "revenue"
        assert result["issues"] == []

    @pytest.mark.asyncio
    async def test_blocks_unsafe_code_before_execution(self, ctx_with_df):
        plan = {
            "feature_name": "bad",
            "description": "malicious",
            "pandas_code": "open('/etc/passwd').read()",
        }
        result = await build_one_feature._func(ctx_with_df, plan)
        assert result["ok"] is False
        assert any("AST validator" in i for i in result["issues"])

    @pytest.mark.asyncio
    async def test_blocks_target_leakage_before_execution(self, ctx_with_df):
        plan = {
            "feature_name": "leaky",
            "description": "uses target directly",
            "pandas_code": "df['target'] * 2",
        }
        result = await build_one_feature._func(ctx_with_df, plan)
        assert result["ok"] is False
        assert any("leakage" in i.lower() for i in result["issues"])

    @pytest.mark.asyncio
    async def test_rejects_a_known_failed_formula_without_reexecuting(self, ctx_with_df):
        formula = "df['qty'] * 999"
        ctx_with_df.state["failed_formulas"] = [formula]
        plan = {"feature_name": "retry_same", "description": "x", "pandas_code": formula}
        result = await build_one_feature._func(ctx_with_df, plan)
        assert result["ok"] is False
        assert any("already failed" in i for i in result["issues"])

    @pytest.mark.asyncio
    async def test_flags_zero_variance_result(self, ctx_with_df):
        plan = {"feature_name": "always_zero", "description": "x", "pandas_code": "df['qty'] * 0"}
        result = await build_one_feature._func(ctx_with_df, plan)
        assert result["ok"] is False
        assert any("constant" in i.lower() for i in result["issues"])


class TestFeatureLoop:
    @pytest.mark.asyncio
    async def test_builds_a_single_passing_feature(self, ctx_with_df, monkeypatch):
        plans = [
            {"feature_name": "revenue", "description": "x", "pandas_code": "df['qty'] * df['price']"}
        ]
        result = await feature_loop._func(ctx_with_df, plans)
        assert result["completed_features"] == ["revenue"]
        assert result["failed_formulas"] == []

    @pytest.mark.asyncio
    async def test_retries_a_failing_feature_and_succeeds_on_revision(
        self, ctx_with_df, monkeypatch
    ):
        """First attempt fails (zero variance); the mocked revision agent
        returns a working replacement. Verifies the retry loop, and that
        the failed formula lands in the blacklist before revision is asked
        for (so the revision prompt would have seen it)."""
        import autoresearchops.agents as agents_module

        calls = {"n": 0}

        class FakeRevisionAgent:
            async def _revise(self, ctx, request_text):
                calls["n"] += 1
                # the blacklist must already contain the failing formula
                # by the time revision is requested
                assert "df['qty'] * 0" in ctx.state["failed_formulas"]
                return FeaturePlan(
                    feature_name="fixed_feature",
                    description="revised",
                    pandas_code="df['qty'] * df['price']",
                )

        fake_agent = FakeRevisionAgent()
        monkeypatch.setattr(agents_module, "revise_plan_agent", fake_agent)

        # patch ctx.run_node to route revision calls to our fake, and
        # build_one_feature calls to the real implementation
        original_run_node = getattr(ctx_with_df, "run_node", None)

        async def fake_run_node(node, node_input):
            if node is fake_agent:
                return await fake_agent._revise(ctx_with_df, node_input)
            if node is build_one_feature:
                return await build_one_feature._func(ctx_with_df, node_input)
            raise AssertionError(f"Unexpected node passed to run_node: {node}")

        ctx_with_df.run_node = fake_run_node

        plans = [
            {"feature_name": "broken", "description": "x", "pandas_code": "df['qty'] * 0"}
        ]
        result = await feature_loop._func(ctx_with_df, plans)

        assert calls["n"] == 1
        assert result["completed_features"] == ["fixed_feature"]
        assert "df['qty'] * 0" in result["failed_formulas"]

    @pytest.mark.asyncio
    async def test_gives_up_after_max_retries(self, ctx_with_df, monkeypatch):
        """A revision agent that keeps proposing the same broken formula
        must not loop forever — MAX_RETRIES_PER_FEATURE bounds it."""
        import autoresearchops.agents as agents_module
        import autoresearchops.nodes.feature_loop as loop_module

        monkeypatch.setattr(loop_module, "MAX_RETRIES_PER_FEATURE", 2)

        class StubbornRevisionAgent:
            pass

        fake_agent = StubbornRevisionAgent()
        monkeypatch.setattr(agents_module, "revise_plan_agent", fake_agent)

        call_count = {"n": 0}

        async def fake_run_node(node, node_input):
            if node is fake_agent:
                call_count["n"] += 1
                # always proposes the same feature that always fails
                return FeaturePlan(
                    feature_name="broken", description="x", pandas_code="df['qty'] * 0"
                )
            if node is build_one_feature:
                return await build_one_feature._func(ctx_with_df, node_input)
            raise AssertionError("unexpected node")

        ctx_with_df.run_node = fake_run_node

        plans = [{"feature_name": "broken", "description": "x", "pandas_code": "df['qty'] * 0"}]
        result = await feature_loop._func(ctx_with_df, plans)

        assert result["completed_features"] == []
        assert call_count["n"] == 2  # bounded by MAX_RETRIES_PER_FEATURE

    @pytest.mark.asyncio
    async def test_skips_a_formula_already_completed_in_this_run(self, ctx_with_df):
        formula = "df['qty'] * df['price']"
        ctx_with_df.state["completed_formulas"] = [formula]
        ctx_with_df.state["completed_features"] = ["revenue"]

        plans = [{"feature_name": "revenue_dup", "description": "x", "pandas_code": formula}]
        result = await feature_loop._func(ctx_with_df, plans)

        # nothing new should have been added — it was already done
        assert result["completed_features"] == ["revenue"]
