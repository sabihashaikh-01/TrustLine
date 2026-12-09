"""Pure helper functions (no Streamlit dependency)."""
from __future__ import annotations
import json
import pandas as pd

_FORMULA_PREFIX = ("=", "+", "-", "@", "\t", "\r")


def safe_cell(v):
    """Neutralise spreadsheet formula injection in exported CSV cells."""
    if isinstance(v, str) and v.startswith(_FORMULA_PREFIX):
        return "'" + v
    return v


def df_to_safe_csv(df: pd.DataFrame) -> bytes:
    out = df.copy()
    for c in out.columns:
        if not pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].map(safe_cell)
    return out.to_csv(index=False).encode("utf-8")


def loads_list(s) -> list:
    try:
        v = json.loads(s) if isinstance(s, str) else s
        return v if isinstance(v, list) else []
    except Exception:
        return []


def fmt_conf(conf, mode: str = "ai") -> str:
    if conf is None or (isinstance(conf, float) and pd.isna(conf)):
        return "n/a (rule-based)" if mode != "ai" else "not reported"
    return f"{float(conf):.2f} (model-reported, not calibrated)"
