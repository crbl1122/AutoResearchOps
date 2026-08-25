"""
LlmAgent definitions — the reasoning pockets of the pipeline.

Every agent here uses `output_schema` for structured output, which replaces
LangChain's `.with_structured_output(Model)`. Deterministic work lives in
`tools/` and `nodes/`, never here.

Model allocation (all Gemini 3.5+, per hackathon requirement):
  MODEL_VALIDATOR (3.7 Flash)  — leakage/hint chain-of-thought, hardest reasoning
  MODEL_REASONING (3.6 Flash)  — research, mapping, planning, revision
  MODEL_UTILITY   (3.5 Flash Lite) — short high-frequency calls
"""
from __future__ import annotations

from google.adk import Agent
from google.genai import types

from .config import MODEL_REASONING, MODEL_UTILITY, MODEL_VALIDATOR
from .schemas import (
    EvaluationResult,
    FeasibleFeatureList,
    FeaturePlan,
    FeaturePlanList,
    RankedFeatureList,
    RecommendationList,
    ResearchFeatureList,
    VerdictList,
)
from .prompts import (
    EVALUATE_INSTRUCTION,
    EXTRACT_CANDIDATES_INSTRUCTION,
    MAP_TO_COLUMNS_INSTRUCTION,
    PLANNER_INSTRUCTION,
    RANK_INSTRUCTION,
    RECOMMENDATIONS_INSTRUCTION,
    RESEARCH_INSTRUCTION,
    REVISE_INSTRUCTION,
    VALIDATE_PLAN_INSTRUCTION,
)

_DETERMINISTIC = types.GenerateContentConfig(temperature=0)
_EXPLORATORY = types.GenerateContentConfig(temperature=0.3)


# ── Research ────────────────────────────────────────────────────────────────────
# Search is isolated in its own agent: built-in google_search cannot be combined
# with custom function tools on Gemini models without bypass_multi_tools_limit.
# `tools` is injected at build time by agent.py so the search backend stays
# swappable (google_search vs Serper FunctionTool vs arXiv MCP).

def build_research_agent(tools: list) -> Agent:
    return Agent(
        name="research_features",
        model=MODEL_REASONING,
        description="Searches the web and literature for domain-specific feature ideas.",
        instruction=RESEARCH_INSTRUCTION,
        tools=tools,
        generate_content_config=_EXPLORATORY,
        output_key="research_notes",
    )


extract_candidates_agent = Agent(
    name="extract_candidates",
    model=MODEL_REASONING,
    description="Turns raw research notes into concrete, computable feature candidates.",
    instruction=EXTRACT_CANDIDATES_INSTRUCTION,
    output_schema=ResearchFeatureList,
    generate_content_config=_EXPLORATORY,
    output_key="feature_candidates",
)


evaluate_research_agent = Agent(
    name="evaluate_research",
    model=MODEL_REASONING,
    description="Separates specific, computable candidates from vague or trivial ones.",
    instruction=EVALUATE_INSTRUCTION,
    output_schema=EvaluationResult,
    generate_content_config=_DETERMINISTIC,
    output_key="evaluation",
)


map_to_columns_agent = Agent(
    name="map_to_columns",
    model=MODEL_REASONING,
    description="Decides which candidates can actually be computed from the CSV columns.",
    instruction=MAP_TO_COLUMNS_INSTRUCTION,
    output_schema=FeasibleFeatureList,
    generate_content_config=_DETERMINISTIC,
    output_key="feasible",
)


rank_features_agent = Agent(
    name="rank_features",
    model=MODEL_UTILITY,
    description="Ranks feasible features by expected predictive value.",
    instruction=RANK_INSTRUCTION,
    output_schema=RankedFeatureList,
    generate_content_config=_DETERMINISTIC,
    output_key="ranked",
)


feature_planner_agent = Agent(
    name="feature_planner",
    model=MODEL_REASONING,
    description="Writes concrete pandas expressions for the top-ranked features.",
    instruction=PLANNER_INSTRUCTION,
    output_schema=FeaturePlanList,
    generate_content_config=_DETERMINISTIC,
    output_key="plans",
)


# ── Validation (hardest reasoning → best model) ─────────────────────────────────

validate_plan_agent = Agent(
    name="validate_plan",
    model=MODEL_VALIDATOR,
    description="Chain-of-thought review for temporal leakage and objective compliance.",
    instruction=VALIDATE_PLAN_INSTRUCTION,
    output_schema=VerdictList,
    generate_content_config=_DETERMINISTIC,
    output_key="verdicts",
)


# ── Revision ────────────────────────────────────────────────────────────────────

revise_plan_agent = Agent(
    name="revise_plan",
    model=MODEL_REASONING,
    description="Repairs a failed pandas expression given the error and the blacklist.",
    instruction=REVISE_INSTRUCTION,
    output_schema=FeaturePlan,
    generate_content_config=_DETERMINISTIC,
    output_key="revised_plan",
)


# ── Recommendations (terminal step) ─────────────────────────────────────────────

recommendations_agent = Agent(
    name="generate_recommendations",
    model=MODEL_REASONING,
    description="Proposes high-value features that would need data outside the CSV.",
    instruction=RECOMMENDATIONS_INSTRUCTION,
    output_schema=RecommendationList,
    generate_content_config=_DETERMINISTIC,
    output_key="recommendations",
)
