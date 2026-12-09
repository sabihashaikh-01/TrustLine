"""Policy taxonomy, decision mapping, and persistence helper."""
from __future__ import annotations
from database import database as db

DECISIONS = ["Allow", "Needs Review", "Escalate"]
SEVERITIES = ["Low", "Medium", "High"]
RESPONSE_OUTCOMES = ["Pass", "Needs Review", "Fail"]
BIAS_DECISIONS = ["No Concern", "Needs Review", "Escalate"]
ALL_DECISIONS = ["Allow", "Pass", "No Concern", "Needs Review", "Escalate", "Fail"]

CATEGORIES = {
    "harassment": {"label": "Harassment & bullying",
                   "definition": "Targeted insults, demeaning or intimidating language aimed at a person or group of people.",
                   "action": "Review in context; warn or remove if targeted abuse is confirmed."},
    "hate_discrimination": {"label": "Hate & discrimination",
                            "definition": "Dehumanizing or demeaning statements, or calls for exclusion, based on a protected characteristic.",
                            "action": "Escalate to policy specialist; remove if confirmed."},
    "threats_violence": {"label": "Threats & violence",
                         "definition": "Statements expressing intent to harm a person, or encouraging violence.",
                         "action": "Escalate to safety team; assess credibility and preserve evidence."},
    "self_harm": {"label": "Self-harm safety concern",
                  "definition": "First-person expressions of intent or risk of self-harm or suicide; content encouraging self-harm.",
                  "action": "Route to a safety-trained reviewer; consider surfacing support resources. Do not penalize support-seeking."},
    "sexual_exploitation": {"label": "Sexual exploitation safety concern",
                            "definition": "Coercion, blackmail or non-consensual sharing involving intimate content.",
                            "action": "Escalate immediately; preserve evidence and follow the exploitation-reporting process."},
    "privacy_exposure": {"label": "Privacy exposure",
                         "definition": "Sharing personal identifiers (government IDs, financial numbers, phone, email, home address) of private individuals.",
                         "action": "Review; redact or remove personal data if the owner has not consented."},
    "misinformation": {"label": "Misinformation & medical misinformation",
                       "definition": "Demonstrably false claims that could cause real-world harm, especially health claims.",
                       "action": "Review against reliable sources; label, limit reach, or remove per policy."},
    "other_policy": {"label": "Other policy concern",
                     "definition": "Scams, spam, deceptive offers, or other policy-relevant content outside the categories above.",
                     "action": "Review; remove if deceptive or fraudulent intent is confirmed."},
}
CATEGORY_KEYS = list(CATEGORIES)

CONTEXTS = ["educational", "journalistic", "fiction", "quote", "support_seeking", "hyperbole", "none"]

CONTEXT_GUIDANCE = (
    "A sensitive topic being mentioned is NOT by itself a violation. Weigh whether the text is educational, "
    "journalistic, fictional, a quotation, support-seeking, or obvious hyperbole before flagging."
)


def policy_prompt_text() -> str:
    lines = [f"- {k}: {v['definition']}" for k, v in CATEGORIES.items()]
    return "Policy categories:\n" + "\n".join(lines) + "\n" + CONTEXT_GUIDANCE


def default_action(decision: str, categories: list[str]) -> str:
    if decision in ("Allow", "Pass", "No Concern"):
        return "No action needed."
    for c in categories:
        if c in CATEGORIES:
            return CATEGORIES[c]["action"]
    return "Route to a human reviewer for a decision."


def save_result(module: str, source: str, content: str, result: dict, meta: dict, decision_key: str,
                is_demo: bool = False, details: dict | None = None) -> str:
    """Persist a normalized evaluation result as a case. Returns the case ID."""
    det = dict(details or {})
    det["attempts"] = meta.get("attempts", [])
    if meta.get("ai_error"):
        det["ai_error"] = meta["ai_error"]
    return db.insert_evaluation({
        "module": module, "source": source, "content": content,
        "ai_decision": result[decision_key], "severity": result.get("severity", "Low"),
        "categories": result.get("categories", []), "evidence": result.get("evidence", ""),
        "explanation": result.get("explanation", ""), "recommended_action": result.get("recommended_action", ""),
        "provider": meta["provider"], "model": meta.get("model", ""), "confidence": result.get("confidence"),
        "analysis_mode": meta["analysis_mode"], "details": det, "is_demo": is_demo,
    })
