"""AI provider manager: Gemini primary, Groq automatic fallback, normalized + validated output.
Never fabricates results: if every provider fails, AIUnavailable is raised and callers must say so."""
from __future__ import annotations
import json
import re
import time
from collections import namedtuple
import config
from database import database as db

Provider = namedtuple("Provider", "name call is_configured")


class AIUnavailable(Exception):
    def __init__(self, message: str, attempts: list | None = None):
        super().__init__(message)
        self.attempts = attempts or []


def redact(text) -> str:
    s = str(text)
    for k in (config.get_secret("GEMINI_API_KEY"), config.get_secret("GROQ_API_KEY")):
        if k and len(k) > 6:
            s = s.replace(k, "[REDACTED]")
    return re.sub(r"(AIza[0-9A-Za-z_\-]{20,}|gsk_[0-9A-Za-z]{20,})", "[REDACTED]", s)[:300]


def parse_json_text(text: str):
    if text is None:
        raise ValueError("Empty response")
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        i, j = t.find("{"), t.rfind("}")
        if i != -1 and j > i:
            return json.loads(t[i:j + 1])
        raise ValueError("Response was not valid JSON")


MODEL_ERR = re.compile(r"(not found|404|decommission|deprecated|no longer (?:available|supported)|does not exist|"
                       r"invalid model|model_not_found|unsupported model|shut ?down)", re.I)


def try_models(models, fn):
    """Call fn(model) for each candidate; move to the next ONLY when the error says the model is gone/unknown."""
    last = None
    for m in models:
        try:
            return fn(m), m
        except Exception as e:
            last = e
            if not MODEL_ERR.search(str(e)):
                raise
    raise last


def _gemini_call(system: str, user: str):
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=config.get_secret("GEMINI_API_KEY"))

    def call(model):
        # No temperature: newer Gemini 3.x models removed sampling parameters.
        resp = client.models.generate_content(
            model=model, contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system, response_mime_type="application/json",
                http_options=types.HttpOptions(timeout=int(config.AI_TIMEOUT_S * 1000))))
        return resp.text
    return try_models(config.gemini_models(), call)


def _groq_call(system: str, user: str):
    from groq import Groq
    client = Groq(api_key=config.get_secret("GROQ_API_KEY"), timeout=config.AI_TIMEOUT_S)

    def call(model):
        resp = client.chat.completions.create(
            model=model, temperature=0.1, max_tokens=3000, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        return resp.choices[0].message.content
    return try_models(config.groq_models(), call)


def default_providers() -> list[Provider]:
    return [
        Provider("gemini", _gemini_call, lambda: bool(config.get_secret("GEMINI_API_KEY"))),
        Provider("groq", _groq_call, lambda: bool(config.get_secret("GROQ_API_KEY"))),
    ]


class ProviderManager:
    def __init__(self, providers: list[Provider] | None = None, log_events: bool = True):
        self.providers = providers or default_providers()
        self.log_events = log_events

    def configured(self) -> dict:
        return {p.name: bool(p.is_configured()) for p in self.providers}

    def any_configured(self) -> bool:
        return any(self.configured().values())

    def test_each(self) -> dict:
        """Tiny live call to every configured provider; returns real outcomes (and logs them)."""
        out = {}
        for p in self.providers:
            if not p.is_configured():
                out[p.name] = {"configured": False, "ok": False, "model": "", "error": "No API key found"}
                continue
            try:
                raw, model = p.call("Reply with a JSON object only.", 'Return exactly {"ok": true}')
                ok = isinstance(parse_json_text(raw), dict)
                out[p.name] = {"configured": True, "ok": ok, "model": model, "error": "" if ok else "Reply was not a JSON object"}
            except Exception as e:
                out[p.name] = {"configured": True, "ok": False, "model": "", "error": redact(f"{type(e).__name__}: {e}")}
            if self.log_events:
                db.log_provider_event(p.name, out[p.name]["ok"], out[p.name]["error"])
        return out

    def run(self, system: str, user: str, validator):
        """Try providers in order. Returns (validated_dict, meta). Raises AIUnavailable if none succeed."""
        active = [p for p in self.providers if p.is_configured()]
        if not active:
            raise AIUnavailable("No AI provider is configured. Add GEMINI_API_KEY and/or GROQ_API_KEY to use AI evaluation.", [])
        attempts = []
        for p in active:
            t0 = time.time()
            try:
                raw, model = p.call(system, user)
                data = validator(parse_json_text(raw))
                attempts.append({"provider": p.name, "ok": True, "error": "", "seconds": round(time.time() - t0, 2)})
                if self.log_events:
                    db.log_provider_event(p.name, True)
                return data, {"provider": p.name, "model": model, "attempts": attempts,
                              "fallback_used": len(attempts) > 1}
            except Exception as e:  # any API error, rate limit, timeout, or invalid output -> next provider
                err = redact(f"{type(e).__name__}: {e}")
                attempts.append({"provider": p.name, "ok": False, "error": err, "seconds": round(time.time() - t0, 2)})
                if self.log_events:
                    db.log_provider_event(p.name, False, err)
        summary = "; ".join(f"{a['provider']}: {a['error']}" for a in attempts)
        raise AIUnavailable(f"All configured AI providers failed ({summary}).", attempts)
