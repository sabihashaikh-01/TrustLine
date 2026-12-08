"""Central configuration. Secrets come from environment variables or Streamlit secrets only."""
from __future__ import annotations
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
ASSETS_DIR = BASE_DIR / "assets"
DB_PATH = Path(os.environ.get("TRUSTLINE_DB", str(DATA_DIR / "trustline.db")))
SAMPLE_CSV = DATA_DIR / "sample_dataset.csv"
EVAL_CSV = DATA_DIR / "evaluation_dataset.csv"
BENCHMARK_JSON = DATA_DIR / "benchmark_results.json"

APP_NAME = "Trustline"
TAGLINE = "Evaluate content. Examine AI. Protect trust."

MAX_TEXT_CHARS = 5000
MAX_CSV_BYTES = 2 * 1024 * 1024
MAX_CSV_ROWS = 200
MAX_NOTES_CHARS = 2000
AI_TIMEOUT_S = 30
AI_CIRCUIT_BREAKER = 3  # consecutive batch AI failures before switching rest of batch to local mode

PALETTE = {
    "bg": "#101719", "sidebar": "#141F21", "card": "#192426", "panel": "#202E30",
    "mint": "#79CDB0", "sage": "#A9C5B8", "text": "#F2F4F1", "muted": "#9AA8A5",
    "border": "#344143", "warning": "#E6BD78", "danger": "#DF8585", "success": "#79CDB0",
}


def get_secret(name: str, default: str = "") -> str:
    """Read a secret from the environment first, then Streamlit secrets. Never logged or displayed."""
    val = os.environ.get(name)
    if val and val.strip():
        return val.strip()
    try:
        import streamlit as st
        val = st.secrets.get(name)
        if val:
            return str(val).strip()
    except Exception:
        pass
    return default


def gemini_model() -> str:
    return get_secret("GEMINI_MODEL", "gemini-2.5-flash")


def groq_model() -> str:
    return get_secret("GROQ_MODEL", "llama-3.3-70b-versatile")
