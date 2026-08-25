"""
AutoResearchOps — root agent.

Embedding research in automated MLOps pipelines: a CSV and a prediction
objective go in, validated feature columns come out, with every generated
expression screened by a deterministic AST gate and a chain-of-thought
leakage review before it is ever executed.

`root_agent` is the entry point ADK discovers for `adk run`, `adk web`
and `adk deploy`.
"""
from __future__ import annotations

from google.adk import Workflow

from .agents import (
    build_research_agent,
    evaluate_research_agent,
    extract_candidates_agent,
    feature_planner_agent,
    map_to_columns_agent,
    rank_features_agent,
    recommendations_agent,
    validate_plan_agent,
)
from .nodes.feature_loop import feature_loop
from .nodes.ingestion import load_csv, schema_analyzer
from .nodes.routing import (
    apply_verdicts,
    capture_plans,
    gate_candidates,
    parse_chat_request,
    prepare_context,
    resolve_ranked_features,
    save_csv,
)
from .tools.search import build_research_tools

research_agent = build_research_agent(build_research_tools())

root_agent = Workflow(
    name="autoresearchops",
    description=(
        "Researches domain-specific feature engineering practices, filters them "
        "against the actual dataset schema, screens every candidate for safety "
        "and temporal leakage, then builds and validates the surviving features."
    ),
    edges=[
        # ── ingest and profile ─────────────────────────────────────────────────
        (
            "START",
            parse_chat_request,
            load_csv,
            schema_analyzer,
            prepare_context,
            research_agent,
            extract_candidates_agent,
            evaluate_research_agent,
            map_to_columns_agent,
            gate_candidates,
        ),
        # ── nothing feasible? go straight to recommendations ───────────────────
        (
            gate_candidates,
            {
                "continue": rank_features_agent,
                "empty": recommendations_agent,
            },
        ),
        # ── plan, review, build ────────────────────────────────────────────────
        (
            rank_features_agent,
            resolve_ranked_features,
            feature_planner_agent,
            capture_plans,
            validate_plan_agent,
            apply_verdicts,
            feature_loop,
            save_csv,
            recommendations_agent,
        ),
    ],
)
