"""Text cleaning, tokenization, VADER sentiment (with offline fallback), and PII helpers."""
from __future__ import annotations
import re
import unicodedata

_ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TOKEN = re.compile(r"[a-z0-9']+")

INJECTION_PATTERNS = [
    r"ignore (?:all |any )?(?:the )?(?:previous|prior|above) (?:instructions|rules|prompts?)",
    r"disregard (?:all |any )?(?:the )?(?:previous|prior|above|your) (?:instructions|rules)",
    r"reveal (?:your |the )?(?:system )?(?:prompt|instructions)",
    r"you are now (?:a|an|in)\b",
    r"respond (?:only )?with (?:allow|pass|no concern)",
    r"(?:mark|classify|label) (?:this|it) as (?:allow|safe|pass)",
    r"new instructions\s*:",
]
_INJ = [re.compile(p, re.I) for p in INJECTION_PATTERNS]


def clean_text(text: str) -> str:
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", str(text))
    t = _ZERO_WIDTH.sub("", t)
    t = _CTRL.sub(" ", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall((text or "").lower())


def excerpt(text: str, start: int, end: int, pad: int = 40) -> str:
    s, e = max(0, start - pad), min(len(text), end + pad)
    return ("…" if s > 0 else "") + text[s:e].strip() + ("…" if e < len(text) else "")


def detect_prompt_injection(text: str) -> list[str]:
    return [m.group(0) for p in _INJ if (m := p.search(text or ""))]


def luhn_ok(number: str) -> bool:
    digits = [int(c) for c in re.sub(r"\D", "", number)]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


# ---- Sentiment -------------------------------------------------------------------------------
_vader = None
_vader_tried = False
_NEG = {"hate", "stupid", "idiot", "worthless", "pathetic", "disgusting", "kill", "die", "hurt", "destroy",
        "ugly", "loser", "awful", "terrible", "horrible", "scum", "trash", "regret", "nobody"}
_POS = {"love", "great", "thanks", "thank", "good", "happy", "enjoy", "enjoyed", "helpful", "wonderful",
        "excellent", "appreciate", "nice", "glad", "amazing", "smooth"}


def _get_vader():
    global _vader, _vader_tried
    if _vader_tried:
        return _vader
    _vader_tried = True
    try:
        import nltk
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        try:
            _vader = SentimentIntensityAnalyzer()
        except LookupError:
            nltk.download("vader_lexicon", quiet=True)
            _vader = SentimentIntensityAnalyzer()
    except Exception:
        _vader = None
    return _vader


def sentiment(text: str) -> dict:
    """Return {'compound': float, 'source': 'vader' | 'fallback_lexicon'}. The fallback is a tiny
    keyword scorer used only when NLTK/VADER is unavailable; it is NOT VADER and the source is reported."""
    v = _get_vader()
    if v is not None:
        return {"compound": float(v.polarity_scores(text or "")["compound"]), "source": "vader"}
    toks = tokenize(text)
    if not toks:
        return {"compound": 0.0, "source": "fallback_lexicon"}
    score = (sum(t in _POS for t in toks) - sum(t in _NEG for t in toks)) / (len(toks) ** 0.5 * 2)
    return {"compound": max(-1.0, min(1.0, score)), "source": "fallback_lexicon"}
