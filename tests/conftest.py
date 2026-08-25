"""
Shared fixtures for the AutoResearchOps test suite.

FakeContext stands in for google.adk.Context: it exposes `.state` as a plain
dict and a `.run_id` attribute, which is all the deterministic node functions
and `apply_verdicts`/`capture_plans` actually touch. Nodes decorated with
`@node` are called through their `._func` attribute, which the ADK `@node`
decorator preserves as a reference to the original async function — this
lets tests call the business logic directly without spinning up a real
Workflow/Runner.
"""
from __future__ import annotations

import pandas as pd
import pytest


class FakeContext:
    """Minimal stand-in for google.adk.Context in unit tests.

    `run_node` defaults to calling the target's `._func` directly — this
    covers any `@node`-decorated deterministic function (e.g.
    build_one_feature) with zero setup. Tests that need to simulate an
    LlmAgent call (which has no `._func`) should overwrite
    `ctx.run_node` with a purpose-built fake for that test.
    """

    def __init__(self, state: dict | None = None, run_id: str = "test-run"):
        self.state = state if state is not None else {}
        self.run_id = run_id

    async def run_node(self, node, node_input):
        if hasattr(node, "_func"):
            return await node._func(self, node_input)
        raise NotImplementedError(
            f"FakeContext.run_node has no default handling for {node!r}; "
            "monkeypatch ctx.run_node in this test to simulate it "
            "(e.g. an LlmAgent call)."
        )


@pytest.fixture
def tmp_parquet_dir(tmp_path, monkeypatch):
    """Redirect parquet storage to a pytest tmp_path for the duration of a test."""
    from autoresearchops import config
    from autoresearchops.tools import storage

    monkeypatch.setattr(config, "PARQUET_DIR", str(tmp_path))
    monkeypatch.setattr(storage, "PARQUET_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """A small synthetic dataset with numeric, categorical and target columns."""
    return pd.DataFrame(
        {
            "region": ["north", "south"] * 30,
            "code": [f"item_{i}" for i in range(60)],
            "target": range(60),
            "qty": range(60),
            "price": [float(i) * 1.5 for i in range(60)],
        }
    )


@pytest.fixture
def sample_schema() -> dict:
    """Column schema matching sample_df, as produced by schema_analyzer."""
    return {
        "region": {"semantic_type": "categorical", "unique": 2},
        "code": {"semantic_type": "identifier", "unique": 60},
        "target": {"semantic_type": "numeric_continuous", "unique": 60},
        "qty": {"semantic_type": "numeric_continuous", "unique": 60},
        "price": {"semantic_type": "numeric_continuous", "unique": 60},
    }


@pytest.fixture
def ctx_with_df(tmp_parquet_dir, sample_df, sample_schema):
    """A FakeContext with sample_df already written to the parquet cache."""
    from autoresearchops.tools.storage import df_to_path

    path = df_to_path(sample_df, "test-run")
    return FakeContext(
        state={
            "df": path,
            "column_schema": sample_schema,
            "original_columns": list(sample_df.columns),
            "target_columns": ["target"],
            "failed_formulas": [],
            "completed_formulas": [],
            "completed_features": [],
        }
    )
