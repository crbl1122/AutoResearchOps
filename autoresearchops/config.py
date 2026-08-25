"""
Central configuration — models, paths, env vars.
Secrets live in .env and are never hardcoded here.
"""
import os

from dotenv import load_dotenv

load_dotenv()

# ── Gemini models (Vertex AI) ───────────────────────────────────────────────────
# Hackathon requirement: Gemini 3.5 or newer. No Pro-tier model exists at 3.5+
# in this project, so all roles run on Flash-tier, allocated by task difficulty.
MODEL_VALIDATOR = os.getenv("MODEL_VALIDATOR", "gemini-3.7-flash")
MODEL_REASONING = os.getenv("MODEL_REASONING", "gemini-3.6-flash")
MODEL_UTILITY   = os.getenv("MODEL_UTILITY",   "gemini-3.5-flash-lite")

# ── Paths ───────────────────────────────────────────────────────────────────────
SESSION_DB_URL = os.getenv("SESSION_DB_URL", "sqlite+aiosqlite:///./sessions.db")
MEMORY_DB_PATH = os.getenv("MEMORY_DB_PATH", "memory.db")
PARQUET_DIR    = os.getenv("PARQUET_DIR", "df_store")
OUTPUT_DIR     = os.getenv("OUTPUT_DIR", "output")

# ── External APIs ───────────────────────────────────────────────────────────────
SERPER_KEY     = os.getenv("SERPER_API_KEY", "")
ARXIV_MCP_URL  = os.getenv("ARXIV_MCP_URL", "")   # empty → arXiv step skipped

# ── Agent defaults ──────────────────────────────────────────────────────────────
DEFAULT_MAX_FEATURES = int(os.getenv("DEFAULT_MAX_FEATURES", "3"))
MAX_RETRIES_PER_FEATURE = 3

# Used only as a fallback when the graph is triggered from a generic chat UI
# with no pre-seeded session state (main.py's CLI always sets input_path
# explicitly and never hits this default).
DEFAULT_SAMPLE_CSV = os.getenv(
    "DEFAULT_SAMPLE_CSV",
    os.path.join(os.path.dirname(__file__), "datasets", "MultiJetRun2010B.csv"),
)
