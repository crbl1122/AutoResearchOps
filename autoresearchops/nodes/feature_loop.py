"""
The per-feature build loop — a dynamic workflow.

This replaces the LangGraph cycle
    validate_code -> create_feature -> validate -> should_retry -> revise_plan
                                                              \\-> record_feature
with a plain Python `while` loop inside an ADK dynamic node.

Why dynamic rather than graph edges: the loop count is data-dependent, the
blacklist grows across iterations AND across features, and ADK checkpoints
each `ctx.run_node` call so an interrupted run resumes without re-executing
features that already passed.
"""
from __future__ import annotations

from google.adk import Context
from google.adk.workflow import node

from ..config import MAX_RETRIES_PER_FEATURE
from ..schemas import FeaturePlan, FeatureResult
from ..tools.executor import (
    execute_feature,
    screen_code,
    screen_names,
    validate_feature,
)
from ..tools.storage import df_to_path, path_to_df, run_id_from_path


# ── One attempt at one feature ──────────────────────────────────────────────────

@node
async def build_one_feature(ctx: Context, node_input: dict) -> dict:
    """Screen, execute and validate a single feature plan.

    Returns a FeatureResult dict. On success the enriched DataFrame is written
    back to the parquet cache so subsequent features build on it.

    Exceptions from pandas are captured into `issues` rather than raised: a bad
    LLM formula is expected data, not an infrastructure fault. Genuine faults
    (missing parquet, unreadable CSV) still propagate so ADK can retry them.
    """
    plan = FeaturePlan(**node_input)
    state = ctx.state

    schema = state.get("column_schema", {})
    failed = list(state.get("failed_formulas", []))
    originals = list(state.get("original_columns", []))
    targets = list(state.get("target_columns", []))

    def _fail(issue: str) -> dict:
        return FeatureResult(
            ok=False,
            feature_name=plan.feature_name,
            formula=plan.pandas_code,
            issues=[issue],
        ).model_dump()

    # 1. deterministic screening — security and dtype sanity
    if err := screen_code(plan.pandas_code, plan.feature_name, schema, failed):
        print(f"[build] BLOCKED '{plan.feature_name}': {err.splitlines()[0]}")
        return _fail(err)

    # 2. name collisions and target leakage
    if err := screen_names(plan.pandas_code, plan.feature_name, originals, targets):
        print(f"[build] BLOCKED '{plan.feature_name}': {err}")
        return _fail(err)

    # 3. execute
    df = path_to_df(state["df"])
    enriched, exec_err = execute_feature(
        df, plan.pandas_code, plan.feature_name, schema
    )
    if exec_err:
        print(f"[build] FAILED '{plan.feature_name}': {exec_err.splitlines()[-1]}")
        return _fail(exec_err)

    # 4. validate the produced column
    issues = validate_feature(enriched, plan.feature_name, plan.pandas_code)
    if issues:
        print(f"[build] REJECTED '{plan.feature_name}': {issues}")
        return FeatureResult(
            ok=False,
            feature_name=plan.feature_name,
            formula=plan.pandas_code,
            issues=issues,
        ).model_dump()

    # 5. commit — persist the enriched frame for the next feature
    df_to_path(enriched, run_id_from_path(state["df"]))
    print(f"[build] PASSED '{plan.feature_name}' -> {plan.pandas_code}")
    return FeatureResult(
        ok=True, feature_name=plan.feature_name, formula=plan.pandas_code
    ).model_dump()


# ── Revision wrapper ────────────────────────────────────────────────────────────

def _revision_request(plan: FeaturePlan, issues: list[str]) -> str:
    """Render the failing plan and its error for the revision agent."""
    return (
        f"feature_name: {plan.feature_name}\n"
        f"description : {plan.description}\n"
        f"expression  : {plan.pandas_code}\n\n"
        f"Problem:\n  {' | '.join(issues) if issues else 'unknown error'}\n\n"
        f"Return a corrected FeaturePlan."
    )


# ── The loop ────────────────────────────────────────────────────────────────────

@node(rerun_on_resume=True)
async def feature_loop(ctx: Context, node_input: list) -> dict:
    """Build every planned feature, retrying failures against a live blacklist.

    `node_input` is the validated list of FeaturePlan dicts from validate_plan.
    """
    from ..agents import revise_plan_agent

    state = ctx.state
    state.setdefault("completed_features", [])
    state.setdefault("completed_formulas", [])
    state.setdefault("failed_formulas", [])

    plans = [FeaturePlan(**p) for p in (node_input or [])]
    print(f"[feature_loop] {len(plans)} feature(s) queued")

    for plan in plans:
        # skip anything already tried anywhere in this run
        seen = set(state["completed_formulas"]) | set(state["failed_formulas"])
        if plan.pandas_code in seen:
            print(f"[feature_loop] Skipping — formula already seen: {plan.feature_name}")
            continue
        if plan.feature_name in state["completed_features"]:
            print(f"[feature_loop] Skipping — name already used: {plan.feature_name}")
            continue

        result = await ctx.run_node(build_one_feature, plan.model_dump())
        attempts = 0

        while not result["ok"] and attempts < MAX_RETRIES_PER_FEATURE:
            # blacklist the failed formula BEFORE asking for a revision, so the
            # agent sees it in {failed_formulas} and cannot propose it again
            if result["formula"] not in state["failed_formulas"]:
                state["failed_formulas"] = state["failed_formulas"] + [result["formula"]]

            attempts += 1
            print(
                f"[feature_loop] Revising '{plan.feature_name}' "
                f"(attempt {attempts}/{MAX_RETRIES_PER_FEATURE})"
            )

            revised_raw = await ctx.run_node(
                revise_plan_agent, _revision_request(plan, result["issues"])
            )
            revised = _coerce_plan(revised_raw)
            if revised is None:
                print("[feature_loop] Revision agent returned no usable plan — skipping.")
                break

            # deterministic guard: reject a revision that repeats a known formula
            seen = set(state["completed_formulas"]) | set(state["failed_formulas"])
            if revised.pandas_code in seen:
                print(f"[feature_loop] Duplicate formula proposed — rejecting: {revised.pandas_code}")
                result = {
                    "ok": False,
                    "feature_name": revised.feature_name,
                    "formula": revised.pandas_code,
                    "issues": [f"Duplicate formula proposed: {revised.pandas_code}"],
                }
                continue

            plan = revised
            result = await ctx.run_node(build_one_feature, plan.model_dump())

        if result["ok"]:
            state["completed_features"] = state["completed_features"] + [result["feature_name"]]
            state["completed_formulas"] = state["completed_formulas"] + [result["formula"]]
        else:
            if result["formula"] not in state["failed_formulas"]:
                state["failed_formulas"] = state["failed_formulas"] + [result["formula"]]
            print(f"[feature_loop] Giving up on '{plan.feature_name}' after {attempts} attempt(s)")

    print(
        f"[feature_loop] Done. {len(state['completed_features'])} feature(s) built: "
        f"{state['completed_features']}"
    )
    return {
        "completed_features": state["completed_features"],
        "completed_formulas": state["completed_formulas"],
        "failed_formulas":    state["failed_formulas"],
    }


def _coerce_plan(raw) -> FeaturePlan | None:
    """Normalise whatever the revision agent returned into a FeaturePlan."""
    if raw is None:
        return None
    if isinstance(raw, FeaturePlan):
        return raw
    if isinstance(raw, dict):
        try:
            return FeaturePlan(**raw)
        except Exception:
            return None
    if isinstance(raw, str):
        import json
        try:
            return FeaturePlan(**json.loads(raw))
        except Exception:
            return None
    return None
