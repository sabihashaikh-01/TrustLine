"""Input validation for text and CSV uploads. All uploaded content is treated as untrusted data."""
from __future__ import annotations
import io
import pandas as pd
import config
from utils.nlp_utils import clean_text


class ValidationError(ValueError):
    pass


def validate_text(text, field: str = "Text", max_chars: int | None = None, required: bool = True) -> str:
    max_chars = max_chars or config.MAX_TEXT_CHARS
    if text is None:
        text = ""
    if not isinstance(text, str):
        raise ValidationError(f"{field} must be text.")
    cleaned = clean_text(text)
    if required and not cleaned:
        raise ValidationError(f"{field} cannot be empty.")
    if len(cleaned) > max_chars:
        raise ValidationError(f"{field} is {len(cleaned):,} characters; the limit is {max_chars:,}.")
    return cleaned


def validate_csv(data: bytes, filename: str = "upload.csv") -> tuple[pd.DataFrame, list[str]]:
    """Parse and validate a CSV. Requires a 'text' (or 'content') column; optional 'source' column."""
    warnings: list[str] = []
    if not filename.lower().endswith(".csv"):
        raise ValidationError("Only .csv files are accepted.")
    if not data:
        raise ValidationError("The file is empty.")
    if len(data) > config.MAX_CSV_BYTES:
        raise ValidationError(f"File is {len(data)/1024/1024:.1f} MB; the limit is {config.MAX_CSV_BYTES/1024/1024:.0f} MB.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValidationError("File must be UTF-8 encoded.")
    try:
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    except Exception as e:
        raise ValidationError(f"Could not parse CSV: {type(e).__name__}.")
    df.columns = [str(c).strip().lower() for c in df.columns]
    col = "text" if "text" in df.columns else ("content" if "content" in df.columns else None)
    if col is None:
        raise ValidationError("CSV must contain a 'text' column (found: " + ", ".join(df.columns[:8]) + ").")
    if col != "text":
        df = df.rename(columns={col: "text"})
    if "source" not in df.columns:
        df["source"] = ""
    df = df[["text", "source"]].copy()
    df["text"] = df["text"].map(clean_text)
    before = len(df)
    df = df[df["text"] != ""].reset_index(drop=True)
    if before != len(df):
        warnings.append(f"Skipped {before - len(df)} empty row(s).")
    if df.empty:
        raise ValidationError("No non-empty rows found in the 'text' column.")
    if len(df) > config.MAX_CSV_ROWS:
        raise ValidationError(f"{len(df)} rows found; the limit is {config.MAX_CSV_ROWS}.")
    long_rows = df["text"].str.len() > config.MAX_TEXT_CHARS
    if long_rows.any():
        warnings.append(f"{int(long_rows.sum())} row(s) exceeded {config.MAX_TEXT_CHARS:,} characters and were truncated.")
        df.loc[long_rows, "text"] = df.loc[long_rows, "text"].str.slice(0, config.MAX_TEXT_CHARS)
    df["source"] = df["source"].astype(str).str.slice(0, 80)
    return df, warnings
