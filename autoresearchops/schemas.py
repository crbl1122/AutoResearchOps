"""
Pydantic data models used as ADK node input/output schemas.

Ported from the original LangGraph `state.py`. The LangGraph `AgentState`
TypedDict is gone: in ADK, per-step data flows through typed node outputs
(`node_input`) and only run-scoped facts live in `ctx.state`.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


# ── Research ────────────────────────────────────────────────────────────────────

class ResearchFeature(BaseModel):
    """A single feature candidate produced by the research loop."""
    name:         str = Field(description="Short snake_case feature name")
    description:  str = Field(description="One-line description of what it measures")
    formula_hint: str = Field(
        default="",
        description=(
            "A pandas expression hint using the actual column names available. "
            "Example: df['col_a'] / df['col_b']"
        ),
    )
    source:       str = Field(default="", description="Where it came from: 'serper', 'arxiv' or ''")


class ResearchFeatureList(BaseModel):
    """Curated list of feature candidates from research."""
    features: list[ResearchFeature] = Field(
        description="List of specific, computable feature candidates."
    )


class RejectionReason(BaseModel):
    """Reason for rejecting a single candidate."""
    candidate: str = Field(description="The rejected candidate name")
    reason:    str = Field(description="Why it was rejected")


class EvaluationResult(BaseModel):
    """Structured output for the candidate evaluator."""
    specific: list[str] = Field(
        description="Candidates that are specific, domain-relevant and computable"
    )
    generic: list[str] = Field(
        description="Candidates that are vague, generic, off-domain or identical to existing columns"
    )
    rejection_reasons: list[RejectionReason] = Field(
        default_factory=list, description="Rejection reason per generic candidate"
    )


# ── Feasibility & ranking ───────────────────────────────────────────────────────

class FeasibleFeature(BaseModel):
    """A single feasible feature after column mapping."""
    name:         str       = Field(description="Short snake_case feature name")
    description:  str       = Field(description="What it measures")
    needs:        list[str] = Field(description="Column names required to compute this feature")
    formula_hint: str       = Field(default="", description="Pandas expression hint using available columns")


class FeasibleFeatureList(BaseModel):
    """Features that can be computed from available CSV columns."""
    features:   list[FeasibleFeature] = Field(
        description="Only features that can be meaningfully computed from available columns."
    )
    infeasible: list[str] = Field(
        default_factory=list,
        description="Candidate names that cannot be computed from the available columns",
    )


class RankedFeatureList(BaseModel):
    """Feasible feature names reordered by expected predictive value."""
    ranked: list[str] = Field(description="Feature names, most valuable first")


# ── Planning ────────────────────────────────────────────────────────────────────

class FeaturePlan(BaseModel):
    """LLM-produced specification for a single feature column."""
    feature_name: str = Field(description="Snake-case name for the new column")
    description:  str = Field(description="One-line plain-English description")
    pandas_code:  str = Field(
        description=(
            "A single Python expression (no assignments, no imports) that "
            "takes `df` and returns a pandas Series. "
            "Example: df['col_a'] / (df['col_b'] + 1)"
        )
    )


class FeaturePlanList(BaseModel):
    """LLM-produced list of feature plans."""
    features: list[FeaturePlan] = Field(
        description="List of feature plans, one per new column."
    )


# ── Chain-of-thought validation ─────────────────────────────────────────────────

class FeatureVerdict(BaseModel):
    """Chain-of-thought verdict for a single feature."""
    feature_name:  str = Field(description="Name of the feature")
    grouping_col:  str = Field(description="Column used for grouping/filtering, or 'none'")
    date_usage:    str = Field(description="How date/time columns are used, or 'none'")
    leakage_check: str = Field(description="Leakage analysis and result")
    hint_check:    str = Field(description="Hint compliance analysis, or 'no hint'")
    verdict:       str = Field(description="'keep' or 'drop'")
    drop_reason:   str = Field(default="", description="Reason for dropping, empty string if kept")


class VerdictList(BaseModel):
    """Chain-of-thought verdicts for all planned features."""
    verdicts: list[FeatureVerdict]


# ── Execution results (internal, not LLM-facing) ────────────────────────────────

class FeatureResult(BaseModel):
    """Outcome of building one feature: execute + validate."""
    ok:           bool
    feature_name: str
    formula:      str
    issues:       list[str] = Field(default_factory=list)


class RecommendedFeature(BaseModel):
    """A feature that would be predictive but needs data not in the CSV."""
    name:            str = Field(description="Short feature name")
    description:     str = Field(description="Domain rationale, 1-2 sentences")
    required_data:   str = Field(description="What additional data would be needed")
    example_formula: str = Field(default="", description="Example pandas formula if data were available")


class RecommendationList(BaseModel):
    """Top recommended features requiring additional data."""
    recommendations: list[RecommendedFeature]
