"""
Router functions and terminal nodes.

Routers return `Event(route=...)`; the Workflow dispatches on the value via a
dict edge. This is the ADK equivalent of LangGraph's `add_conditional_edges`.
"""
from __future__ import annotations

import os
import re

from google.adk import Context, Event

from ..config import DEFAULT_MAX_FEATURES, DEFAULT_SAMPLE_CSV, OUTPUT_DIR
from ..nodes.ingestion import format_schema_for_prompt
from ..schemas import FeaturePlan
from ..tools.storage import path_to_df, write_csv_smart


# ── Prepare prompt-facing state ─────────────────────────────────────────────────

# ── Chat-driven entry point ──────────────────────────────────────────────────────

def _extract_text(node_input) -> str:
    """Extract the user's typed text from whatever ADK hands the entry node.

    From a chat-triggered run this is a `google.genai.types.Content` with
    one or more `parts`, each optionally carrying `.text`. From a
    programmatic call it may already be a plain string. `str(node_input)`
    on a Content object gives its Python repr, not the message — that
    was the bug, so this never falls back to plain str() on an object.
    """
    if node_input is None:
        return ""
    if isinstance(node_input, str):
        return node_input
    parts = getattr(node_input, "parts", None)
    if parts:
        return "\n".join(p.text for p in parts if getattr(p, "text", None))
    return ""


def _default_output_path(input_path: str) -> str:
    """Suggest an output path when the user doesn't give one explicitly.

    Same bucket as the input if it's on GCS, under an `output/` prefix,
    named after the input file with a suggestive suffix — e.g.
    gs://my-bucket/datasets/data.csv -> gs://my-bucket/output/data_new_features.csv
    Falls back to the local OUTPUT_DIR with the same naming for local inputs.
    """
    stem = os.path.splitext(os.path.basename(input_path))[0]
    if input_path.startswith("gs://"):
        bucket = input_path[len("gs://"):].split("/", 1)[0]
        return f"gs://{bucket}/output/{stem}_new_features.csv"
    return f"{OUTPUT_DIR.rstrip('/')}/{stem}_new_features.csv"


async def parse_chat_request(ctx: Context, node_input) -> dict:
    """Populate objective/target_columns/max_features from a chat message.

    This is what lets the ADK web UI trigger a real run: `main.py`'s CLI
    pre-seeds session state with these values explicitly before the graph
    starts, but a message typed into the chat UI starts with empty state.
    `node_input` here is the raw text the user typed — the only node in
    this graph that reads it directly instead of a named state key.

    Supports simple `key: value` lines, one directive per line, e.g.:
        input: gs://my-bucket/data.csv
        output: gs://my-bucket/results.csv
        objective: predict jet multiplicity
        exclude: Event, Run, Lumi
        max_features: 3
        hint: focus on features derived from momentum components
    Order doesn't matter and any subset can be given. `input`/`output`
    accept either a local path or a `gs://bucket/path` URL — pandas reads
    and writes GCS paths transparently via gcsfs, already in
    requirements.txt. No other code changes are needed for GCS support:
    only this final input/output boundary talks to GCS. The intermediate
    parquet cache between pipeline steps (PARQUET_DIR) stays on local
    container disk regardless — it's never read by the user, and keeping
    it local avoids a network round trip on every feature in the retry
    loop. If `output` is omitted, it's derived automatically from
    `input`: same bucket, an `output/` prefix, and a suggestive filename
    (e.g. gs://bucket/data.csv -> gs://bucket/output/data_new_features.csv).
    If `input` is also omitted, the bundled sample CSV is used and the
    derived output stays local.

    `hint` is optional free text passed through unchanged to the research
    and planning prompts, in addition to (not instead of) `objective` —
    unlike the original project, where a single `objective` field served
    both purposes at once.

    Anything typed that doesn't match a known key, with no `objective:`
    given either, is used as the objective as-is — so a bare one-line
    request like "predict churn" also works without any special syntax.

    `node_input` here is what ADK passes as the entry node's raw input for
    a chat-triggered run: a `google.genai.types.Content` object (confirmed
    in google.adk.runners: `node_input = new_message`), NOT a plain string.
    Earlier versions of this function did `str(node_input)` on it, which
    stringified the Content object's Python repr (e.g.
    "Content(parts=[Part(text='input: gs://...')], role='user')") instead
    of the actual message text — so no `key:` line ever matched at the
    start of a line, and every chat-driven run silently fell back to the
    bundled local sample CSV, no matter what the user actually typed.
    """
    text = _extract_text(node_input)

    objective: str | None = None
    target_columns: list[str] | None = None
    max_features: int | None = None
    input_path: str | None = None
    output_path: str | None = None
    hint: str | None = None
    saw_any_key = False

    # split on newlines only — commas are needed inside values like
    # "exclude: Event, Run, Lumi" and must not be treated as a separator
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(
            r"(objective|exclude(?:[_-]?columns)?|max[_-]?features|input|output|hint)\s*:\s*(.+)",
            line,
            re.IGNORECASE,
        )
        if not m:
            continue
        saw_any_key = True
        key, value = m.group(1).lower().replace("-", "_"), m.group(2).strip()
        if key == "objective":
            objective = value
        elif key in ("exclude", "exclude_columns"):
            target_columns = [c.strip() for c in value.split(",") if c.strip()]
        elif key == "max_features":
            try:
                max_features = int(value)
            except ValueError:
                print(f"[parse_chat_request] Ignoring invalid max_features: {value!r}")
        elif key == "input":
            input_path = value
        elif key == "output":
            output_path = value
        elif key == "hint":
            hint = value

    if objective is None and not saw_any_key:
        # nothing structured found — treat the whole message as the objective
        objective = text.strip()

    ctx.state["objective"] = objective if objective is not None else ctx.state.get("objective", "")
    ctx.state["target_columns"] = target_columns if target_columns is not None else ctx.state.get("target_columns", [])
    ctx.state["max_features"] = max_features if max_features is not None else ctx.state.get("max_features", DEFAULT_MAX_FEATURES)
    ctx.state["input_path"] = input_path or ctx.state.get("input_path", DEFAULT_SAMPLE_CSV)
    ctx.state["output_path"] = output_path or ctx.state.get(
        "output_path", _default_output_path(ctx.state["input_path"])
    )
    ctx.state["hint"] = hint if hint is not None else ctx.state.get("hint", "")

    print(
        f"[parse_chat_request] input={ctx.state['input_path']!r} "
        f"output={ctx.state['output_path']!r} "
        f"objective={ctx.state['objective']!r} "
        f"exclude={ctx.state['target_columns']} max_features={ctx.state['max_features']} "
        f"hint={ctx.state['hint']!r}"
    )
    return {
        "input_path": ctx.state["input_path"],
        "output_path": ctx.state["output_path"],
        "objective": ctx.state["objective"],
        "target_columns": ctx.state["target_columns"],
        "max_features": ctx.state["max_features"],
        "hint": ctx.state["hint"],
    }


async def prepare_context(ctx: Context) -> dict:
    """Render state values that prompts reference, so templating stays simple."""
    schema = ctx.state.get("column_schema", {})
    ctx.state["column_schema_text"] = format_schema_for_prompt(schema)
    ctx.state.setdefault("completed_formulas", [])
    ctx.state.setdefault("failed_formulas", [])
    ctx.state.setdefault("completed_features", [])
    ctx.state.setdefault("memory_hints", "")
    return {"ready": True}


# ── Candidate gate ──────────────────────────────────────────────────────────────

async def gate_candidates(ctx: Context, node_input) -> Event:
    """Stop early when research produced nothing usable.

    `map_to_columns_agent` has `output_key="feasible"`, so its structured
    output (a FeasibleFeatureList dict) lands in `ctx.state["feasible"]`
    automatically — not "feasible_features".
    """
    feasible = ctx.state.get("feasible", {})
    features = feasible.get("features", []) if isinstance(feasible, dict) else []

    # stash candidate/infeasible names now, while we have them, for the
    # recommendations agent — which may run on either branch below
    ctx.state["infeasible_features"] = feasible.get("infeasible", []) if isinstance(feasible, dict) else []
    candidates = ctx.state.get("feature_candidates", {})
    ctx.state["candidate_names"] = [
        c.get("name") for c in candidates.get("features", [])
    ] if isinstance(candidates, dict) else []

    if not features:
        print("[router] No feasible features — skipping to recommendations.")
        return Event(route="empty")

    # stash the full specs so a later step can re-attach them after ranking
    # (rank_features_agent only returns names, not formula_hint/needs)
    ctx.state["feasible_full"] = features
    return Event(route="continue", output=features)


# ── Deterministic overrides on the CoT verdicts ─────────────────────────────────

_COHORT_PATTERNS = (
    "nunique", "transform('mean')", 'transform("mean")',
    "transform('sum')", 'transform("sum")',
    "transform('count')", 'transform("count")',
    ".eq('Y')", '.eq("Y")', "value_counts", ".count()", ".nunique()",
)


async def apply_verdicts(ctx: Context, node_input) -> dict:
    """Filter planned features by CoT verdict, with deterministic overrides.

    The LLM verdict is advisory. Where a cheap, exact check disagrees with it,
    code wins — this is the layer that stopped false positives in the original
    project and it is deliberately preserved.
    """
    plans: list[dict] = ctx.state.get("planned_features", [])
    verdicts = (node_input or {}).get("verdicts", []) if isinstance(node_input, dict) else []

    schema = ctx.state.get("column_schema", {})
    targets = ctx.state.get("target_columns", [])
    df = path_to_df(ctx.state["df"])
    n_rows = len(df)

    by_name = {p["feature_name"]: p for p in plans}
    kept: list[dict] = []
    dropped: list[str] = []

    for v in verdicts:
        name = v.get("feature_name", "")
        verdict = (v.get("verdict") or "").lower()
        reason = v.get("drop_reason") or ""
        match = by_name.get(name)
        if match is None:
            print(f"[verdicts] No plan matches verdict for '{name}' — ignoring.")
            continue

        code = match.get("pandas_code", "")

        # OVERRIDE 1 — target leakage is a substring fact, not a judgement call
        used_targets = [c for c in targets if c in code]
        if used_targets:
            msg = f"Target leakage: formula contains target column(s) {used_targets}"
            print(f"[verdicts] '{name}': OVERRIDE -> DROP ({msg})")
            dropped.append(f"{name}: {msg}")
            continue

        # OVERRIDE 2 — string-concat cardinality, computed from the real schema
        if " + '_' + " in code or "+'_'+" in code:
            cols = re.findall(r"df\['([^']+)'\]", code)
            product = 1
            for c in cols:
                product *= schema.get(c, {}).get("unique", 9999)
            threshold = max(100, n_rows // 100)
            if product <= threshold and verdict == "drop" and "cardinality" in reason.lower():
                print(f"[verdicts] '{name}': OVERRIDE -> KEEP (cardinality {product} <= {threshold})")
                kept.append(match)
                continue
            if product > threshold and verdict == "keep":
                msg = f"High cardinality concat: product={product} > threshold={threshold}"
                print(f"[verdicts] '{name}': OVERRIDE -> DROP ({msg})")
                dropped.append(f"{name}: {msg}")
                continue

        # OVERRIDE 3 — cohort statistics legitimately have few unique values
        if verdict == "drop" and "low cardinality" in reason.lower():
            if any(p in code for p in _COHORT_PATTERNS):
                print(f"[verdicts] '{name}': OVERRIDE -> KEEP (cohort statistic)")
                kept.append(match)
                continue

        # OVERRIDE 4 — a positive shift is never leakage
        if verdict == "drop" and "shift" in reason.lower():
            args = re.findall(r"\.shift\(([^)]+)\)", code)
            if args and not any(a.strip().startswith("-") for a in args):
                print(f"[verdicts] '{name}': OVERRIDE -> KEEP (positive shift is backward-looking)")
                kept.append(match)
                continue

        if verdict == "keep":
            print(f"[verdicts] '{name}': KEEP")
            kept.append(match)
        else:
            print(f"[verdicts] '{name}': DROP ({reason})")
            dropped.append(f"{name}: {reason}")

    if not verdicts and plans:
        # the validator returned nothing usable at all (empty/malformed
        # response) — fall back so a parsing hiccup doesn't zero out a run.
        # A verdict list that correctly reviewed every feature and dropped
        # all of them is NOT the same case and must not be overridden here.
        print("[verdicts] No verdicts returned — falling back to the original plan.")
        kept = plans

    ctx.state["dropped_features"] = dropped
    print(f"[verdicts] Kept {len(kept)}/{len(plans)} features.")
    # bare list, not {"plans": kept} — feature_loop's node_input is typed
    # `list`, and ADK's FunctionNode binder does not unwrap dict wrappers.
    return kept


# ── Re-attach full specs after ranking ───────────────────────────────────────────

async def resolve_ranked_features(ctx: Context, node_input) -> list:
    """Re-attach formula_hint/needs/description after rank_features_agent.

    rank_features_agent's output_schema (RankedFeatureList) only carries
    feature NAMES — the model is not asked to reproduce full specs, which
    would risk it silently rewriting a formula_hint. This node looks the
    full FeasibleFeature dict back up from state, in ranked order.
    """
    ranked_names = (node_input or {}).get("ranked", []) if isinstance(node_input, dict) else []
    by_name = {f["name"]: f for f in ctx.state.get("feasible_full", [])}

    resolved = [by_name[name] for name in ranked_names if name in by_name]

    missing = [n for n in ranked_names if n not in by_name]
    if missing:
        print(f"[resolve_ranked_features] Ranked names not in feasible set, dropped: {missing}")
    if not resolved:
        print("[resolve_ranked_features] Ranking produced nothing usable — falling back to feasible order.")
        resolved = ctx.state.get("feasible_full", [])

    return resolved


# ── Plan capture ────────────────────────────────────────────────────────────────

async def capture_plans(ctx: Context, node_input) -> list:
    """Deduplicate planned formulas and stash them for the verdict step."""
    features = (node_input or {}).get("features", []) if isinstance(node_input, dict) else []

    seen: set[str] = set()
    unique: list[dict] = []
    for f in features:
        code = f.get("pandas_code", "")
        if code and code not in seen:
            seen.add(code)
            unique.append(f)
        else:
            print(f"[capture_plans] Duplicate formula removed: {f.get('feature_name')}")

    max_f = int(ctx.state.get("max_features", 3))
    unique = unique[:max_f]

    ctx.state["planned_features"] = unique
    print(f"[capture_plans] {len(unique)} feature(s) planned:")
    for f in unique:
        print(f"  • {f['feature_name']}: {f['pandas_code']}")
    return unique


# ── Save ────────────────────────────────────────────────────────────────────────

async def save_csv(ctx: Context, node_input) -> dict:
    """Write the enriched DataFrame (originals + validated features) to output."""
    df = path_to_df(ctx.state["df"])
    completed = ctx.state.get("completed_features", [])
    original = ctx.state.get("original_columns", [])
    output_path = ctx.state.get("output_path") or f"{OUTPUT_DIR.rstrip('/')}/{ctx.run_id}.csv"

    keep = original + [c for c in completed if c not in original]
    df = df[[c for c in keep if c in df.columns]]
    write_csv_smart(df, output_path)

    if not completed:
        print("[save_csv] No features passed validation — saved original DataFrame.")
    else:
        for col in completed:
            print(f"[save_csv] Feature added: '{col}'")
    print(f"[save_csv] Written to '{output_path}' — shape {df.shape}")

    return {
        "output_path": output_path,
        "features_added": completed,
        "shape": list(df.shape),
    }
