"""
Research tools for the search agent.

Two independent sources, both optional:
  - web search  : Serper if SERPER_API_KEY is set, otherwise Gemini's built-in
                  Google Search grounding (no key required).
  - literature  : an arXiv MCP server, if ARXIV_MCP_URL points at one.

The original project shipped its own FastMCP arXiv server as a subprocess.
Here the URL is configuration, so the same agent works against a locally-run
server, one deployed to Cloud Run, or none at all.
"""
from __future__ import annotations

import requests

from ..config import ARXIV_MCP_URL, SERPER_KEY


def serper_search(query: str) -> str:
    """Search the web for feature engineering practices for a given ML use case.

    Args:
        query: A short search query, ideally 4-6 words including the most
            specific domain keyword available.

    Returns:
        Titles, snippets and URLs of the top results, or a message explaining
        why no results are available.
    """
    if not SERPER_KEY:
        return "No SERPER_API_KEY configured — web search unavailable."

    print(f"[serper] Query: {query}")
    try:
        resp = requests.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": SERPER_KEY, "Content-Type": "application/json"},
            json={"q": query, "num": 8},
            timeout=10,
        )
        resp.raise_for_status()
    except requests.RequestException as e:
        return f"Search failed: {e}"

    lines: list[str] = []
    for r in resp.json().get("organic", [])[:8]:
        title = r.get("title", "")
        snippet = r.get("snippet", "")
        link = r.get("link", "")
        if title or snippet:
            lines.append(f"{title}: {snippet}")
            if link:
                lines.append(f"URL: {link}")

    return "\n".join(lines) if lines else "No results found."


def build_research_tools() -> list:
    """Assemble the tool list for the research agent based on configuration."""
    tools: list = []

    if SERPER_KEY:
        tools.append(serper_search)
        print("[tools] Web search: Serper")
    else:
        # Gemini's built-in grounding. bypass_multi_tools_limit lets it coexist
        # with function tools in the same agent, which the raw builtin cannot.
        from google.adk.tools.google_search_tool import GoogleSearchTool

        tools.append(GoogleSearchTool(bypass_multi_tools_limit=True))
        print("[tools] Web search: Gemini built-in Google Search grounding")

    if ARXIV_MCP_URL:
        from google.adk.tools import McpToolset
        from google.adk.tools.mcp_tool import StreamableHTTPConnectionParams

        tools.append(
            McpToolset(
                connection_params=StreamableHTTPConnectionParams(url=ARXIV_MCP_URL),
                tool_filter=["search_arxiv", "download_paper", "read_paper"],
                tool_name_prefix="arxiv",
            )
        )
        print(f"[tools] Literature search: arXiv MCP at {ARXIV_MCP_URL}")
    else:
        print("[tools] Literature search: disabled (ARXIV_MCP_URL not set)")

    return tools
