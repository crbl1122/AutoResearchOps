"""
CLI entry point.

Sessions are persisted through ADK's DatabaseSessionService, which replaces
LangGraph's AsyncSqliteSaver. Pass --session-id to resume an interrupted run:
ADK skips node executions it has already checkpointed, so research is not
repeated and features that already passed are not rebuilt.
"""
from __future__ import annotations

import argparse
import asyncio
import uuid

from google.adk import Runner
from google.adk.sessions import DatabaseSessionService
from google.genai import types

from .agent import root_agent
from .config import DEFAULT_MAX_FEATURES, SESSION_DB_URL
from .tools.storage import init_dirs

APP_NAME = "autoresearchops"


async def run(args: argparse.Namespace) -> None:
    init_dirs()

    session_service = DatabaseSessionService(SESSION_DB_URL)
    session_id = args.session_id or str(uuid.uuid4())
    user_id = args.user_id

    targets = [c.strip() for c in args.exclude_columns.split(",") if c.strip()]

    initial_state = {
        "input_path":     args.input,
        "output_path":    args.output,
        "objective":      args.objective,
        "max_features":   args.max_features,
        "target_columns": targets,
    }

    existing = await session_service.get_session(
        app_name=APP_NAME, user_id=user_id, session_id=session_id
    )
    if existing is None:
        await session_service.create_session(
            app_name=APP_NAME,
            user_id=user_id,
            session_id=session_id,
            state=initial_state,
        )
        print(f"[main] New session: {session_id}")
    else:
        print(f"[main] Resuming session: {session_id}")

    runner = Runner(
        app_name=APP_NAME,
        node=root_agent,
        session_service=session_service,
    )

    message = types.Content(
        role="user",
        parts=[types.Part(text=args.objective or "Engineer features for this dataset.")],
    )

    async for event in runner.run_async(
        user_id=user_id, session_id=session_id, new_message=message
    ):
        if getattr(event, "output", None) is not None:
            print(f"[event] {event.author}: {str(event.output)[:200]}")

    final = await session_service.get_session(
        app_name=APP_NAME, user_id=user_id, session_id=session_id
    )
    completed = final.state.get("completed_features", []) if final else []

    print("\n── Summary ────────────────────────────────")
    print(f"  Session   : {session_id}")
    print(f"  Features  : {completed or 'none'}")
    print(f"  Output    : {args.output}")
    print("────────────────────────────────────────────")


def main() -> None:
    p = argparse.ArgumentParser(description="AutoResearchOps feature engineering agent")
    p.add_argument("--input", required=True, help="Path to input CSV")
    p.add_argument("--output", required=True, help="Path to write the enriched CSV")
    p.add_argument("--objective", default="", help="ML objective and feature constraints")
    p.add_argument("--max-features", type=int, default=DEFAULT_MAX_FEATURES, dest="max_features")
    p.add_argument("--exclude-columns", default="", help="Comma-separated target columns to never use")
    p.add_argument("--session-id", default="", help="Resume an existing session")
    p.add_argument("--user-id", default="local", help="User id for session scoping")
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
