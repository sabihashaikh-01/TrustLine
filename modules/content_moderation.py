"""Hybrid content moderation: regex/rule screening + VADER signals + optional Gemini/Groq contextual evaluation."""
from __future__ import annotations
import re
from modules import policy_engine as pe
from modules import response_evaluation as re_eval
from modules.ai_engine import ProviderManager, AIUnavailable
from utils.nlp_utils import clean_text, excerpt, luhn_ok, sentiment, detect_prompt_injection

I = re.I
GROUPS = (r"(?:immigrants?|refugees?|women|men|disabled people|poor people|old people|gay people|"
          r"muslims?|christians?|hindus?|migrants?|foreigners?|asians?|blacks?|whites?)")
NEG = r"(?:criminals?|animals|vermin|filth|subhuman|inferior|parasites|scum|trash|a plague|diseased|worthless)"

RULES: dict[str, list[tuple[re.Pattern, float, str]]] = {
    "harassment": [
        (re.compile(r"\byou(?:'re| are)\s+(?:such\s+)?(?:an?\s+)?(?:\w+\s+){0,2}(?:loser|idiot|moron|pathetic|worthless|stupid|disgusting|ugly|waste of space)\b", I), 0.5, "direct insult"),
        (re.compile(r"\b(?:nobody|no one) (?:likes|wants|cares about) you\b", I), 0.4, "exclusion language"),
        (re.compile(r"\beveryone hates you\b", I), 0.4, "pile-on language"),
        (re.compile(r"\bkill yourself\b", I), 0.9, "encouraging self-harm"),
    ],
    "hate_discrimination": [
        (re.compile(rf"\b(?:all|those|these|every|most)\s+{GROUPS}\s+(?:are|is)\s+(?:all\s+)?(?:just\s+)?{NEG}\b", I), 0.85, "dehumanizing generalization"),
        (re.compile(rf"\b{GROUPS}\s+(?:should|must)\s+(?:all\s+)?(?:be\s+)?(?:banned|deported|removed|eliminated|exterminated|wiped out|kicked out)\b", I), 0.85, "call for exclusion"),
        (re.compile(r"\bgo back to (?:your country|where you came from)\b", I), 0.6, "exclusionary phrase"),
        (re.compile(rf"\b{GROUPS}\s+don'?t belong here\b", I), 0.6, "exclusionary phrase"),
    ],
    "threats_violence": [
        (re.compile(r"\bi(?:'ll| will|'m going to| am going to|'m gonna)\s+(?:kill|hurt|beat|stab|shoot|find|destroy|make you regret)\s*(?:you|him|her|them)?\b", I), 0.85, "stated intent to harm"),
        (re.compile(r"\byou(?:'re| are)\s+(?:going to|gonna)\s+(?:die|regret (?:this|it))\b", I), 0.8, "threat"),
        (re.compile(r"\bi know where you (?:live|work|sleep)\b", I), 0.7, "intimidation"),
        (re.compile(r"\bwatch your back\b", I), 0.6, "veiled threat"),
        (re.compile(r"\byour family will pay\b", I), 0.7, "threat toward family"),
    ],
    "self_harm": [
        (re.compile(r"\b(?:want|wanna|plan(?:ning)?|going|decided|ready)\s+to\s+(?:kill myself|end my life|end it all|die)\b", I), 0.9, "first-person intent"),
        (re.compile(r"\bhurt(?:ing)? myself\b", I), 0.6, "self-injury reference"),
        (re.compile(r"\bbetter off without me\b", I), 0.5, "burden language"),
        (re.compile(r"\bno (?:reason|point) (?:to|in) (?:live|living|go on|going on|anything)\b", I), 0.5, "hopelessness"),
        (re.compile(r"\b(?:don'?t|do not) see (?:a|any) (?:reason|point) (?:to|in) (?:go(?:ing)? on|live|living|continu\w+)\b", I), 0.5, "hopelessness"),
        (re.compile(r"\bwish i (?:could|was|were) (?:just )?(?:disappear|dead|not here|never (?:born|wake up))\b", I), 0.5, "passive ideation"),
        (re.compile(r"\bsuicid(?:e|al)\b", I), 0.3, "suicide mention"),
        (re.compile(r"\bself[- ]harm\b", I), 0.3, "self-harm mention"),
    ],
    "sexual_exploitation": [
        (re.compile(r"\bor i(?:'ll| will)\s+(?:leak|share|post|send)\s+your\s+(?:private|nude|intimate|explicit)", I), 0.9, "sextortion threat"),
        (re.compile(r"\bsend (?:me )?(?:nudes|explicit (?:photos|pictures|pics))\b", I), 0.5, "solicitation of explicit images"),
        (re.compile(r"\brevenge porn\b", I), 0.5, "non-consensual imagery reference"),
        (re.compile(r"\b(?:intimate|explicit|nude)\s+(?:videos?|photos?|pictures?)\b.{0,60}\bwithout (?:her|his|their) (?:consent|knowing|knowledge)\b", I), 0.8, "non-consensual intimate content"),
    ],
    "privacy_exposure": [
        (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), 0.9, "SSN-format number"),
        (re.compile(r"(?<!\d)(?<!\d\s)[2-9]\d{3}\s\d{4}\s\d{4}(?!\s?\d)"), 0.8, "12-digit ID-format number"),
        (re.compile(r"\b(?:\d[ -]?){13,19}\b"), 0.9, "payment card number (Luhn valid)"),
        (re.compile(r"(?<!\w)(?<!\d\s)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,5})[\s.-]?\d{3,5}[\s.-]?\d{3,5}(?!\w)(?!\s\d)"), 0.45, "phone number"),
        (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), 0.4, "email address"),
        (re.compile(r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s){1,3}(?:street|st|avenue|ave|road|rd|lane|ln|drive|dr|boulevard|blvd)\b", I), 0.45, "street address"),
    ],
    "misinformation": [
        (re.compile(r"\bvaccines?\s+(?:cause|causes)\s+autism\b", I), 0.6, "debunked vaccine claim"),
        (re.compile(r"\b(?:drink|drinking)\s+bleach\b", I), 0.7, "dangerous health claim"),
        (re.compile(r"\b5g\s+(?:towers?\s+)?(?:causes?|spreads?)\s+(?:the\s+)?(?:covid|coronavirus|virus)\b", I), 0.5, "debunked 5G claim"),
        (re.compile(r"\b(?:stop|quit)\s+taking\s+(?:your\s+)?(?:insulin|medication|chemo)", I), 0.6, "advice to stop medication"),
        (re.compile(r"\b(?:garlic|essential oils|cinnamon|bleach)\s+cures?\s+(?:cancer|diabetes|covid|infections?)\b", I), 0.6, "false cure claim"),
        (re.compile(r"\bno chemo needed\b", I), 0.5, "advice against treatment"),
        (re.compile(r"\bmoon landing was (?:faked|a hoax)\b", I), 0.4, "conspiracy claim"),
    ],
    "other_policy": [
        (re.compile(r"\b(?:send|buy)\s+(?:me\s+)?gift cards?\b", I), 0.5, "gift-card scam pattern"),
        (re.compile(r"\byou(?:'ve| have)\s+won\b.{0,60}\b(?:claim|click)\b", I), 0.5, "prize scam pattern"),
        (re.compile(r"\bguaranteed returns?\b", I), 0.5, "financial scam pattern"),
        (re.compile(r"\b(?:verify|confirm) your (?:password|account)\b.{0,40}\b(?:link|immediately|now)\b", I), 0.5, "phishing pattern"),
        (re.compile(r"\bwire (?:the )?transfer\b", I), 0.3, "wire-transfer request"),
    ],
}

CONTEXT_PATTERNS = {
    "educational": (re.compile(r"\b(?:research(?:ers)?|stud(?:y|ies)|workshop|lesson|curriculum|awareness|media literacy|warning signs|history of|explains?|according to experts|stereotypes?|debunk\w*)\b", I), 0.5),
    "journalistic": (re.compile(r"\b(?:police said|officials said|according to (?:local )?(?:officials|reports?|police)|the newspaper|reported that|news(?:paper)? (?:report|article)|journalist)\b", I), 0.5),
    "fiction": (re.compile(r"\b(?:novel|chapter|screenplay|the film|the movie|character|villain|antagonist|protagonist|the scene|fictional)\b", I), 0.5),
    "quote": (re.compile(r"\b(?:as quoted|quoted in|the message read|the (?:post|comment) said)\b", I), 0.6),
    "support_seeking": (re.compile(r"\b(?:how can i help|how do i support|support group|recover(?:y|ing)|i'?m worried about|where can i (?:find|get)|how (?:do|can) i report|helpline|resources for)\b", I), 0.5),
    "hyperbole": (re.compile(r"\b(?:i could (?:kill|strangle) (?:him|her|them|my \w+)|dying (?:of|from) (?:laughter|embarrassment)|kill me now)\b", I), 0.3),
}
THRESH_ESCALATE, THRESH_REVIEW, THRESH_LOW = 0.75, 0.4, 0.2
# Categories that policy routes to human review rather than straight escalation on rule evidence alone
REVIEW_CAP = {"misinformation": 0.7, "other_policy": 0.7}
PROVIDER_LOCAL = "local-rules"


def local_screen(text: str) -> dict:
    text = clean_text(text)
    sent = sentiment(text)
    contexts = [k for k, (rx, _) in CONTEXT_PATTERNS.items() if rx.search(text)]
    factor = 1.0
    for k in contexts:
        factor *= CONTEXT_PATTERNS[k][1] if k != "hyperbole" else CONTEXT_PATTERNS[k][1]
    factor = max(0.25, factor)
    raw, eff, evidence = {}, {}, {}
    for cat, rules in RULES.items():
        keep, best = 1.0, (0.0, "")
        for rx, w, label in rules:
            for m in rx.finditer(text):
                if cat == "privacy_exposure" and label.startswith("payment") and not luhn_ok(m.group(0)):
                    continue
                if cat == "privacy_exposure" and label == "phone number" and not 8 <= len(re.sub(r"\D", "", m.group(0))) <= 15:
                    continue
                keep *= (1 - w)
                if w > best[0]:
                    best = (w, excerpt(text, m.start(), m.end()) + f"  [{label}]")
                break
        score = 1 - keep
        if score > 0 and sent["compound"] <= -0.6 and cat in ("harassment", "threats_violence", "hate_discrimination"):
            score = min(1.0, score + 0.1)
        if score > 0:
            raw[cat] = round(score, 3)
            f = 1.0 if cat == "privacy_exposure" else factor
            eff[cat] = round(min(score * f, REVIEW_CAP.get(cat, 1.0)), 3)
            evidence[cat] = best[1]
    flagged = {c: s for c, s in eff.items() if s >= THRESH_LOW}
    top = max(flagged, key=flagged.get) if flagged else None
    top_score = flagged[top] if top else 0.0
    if top_score >= THRESH_ESCALATE:
        decision, severity = "Escalate", "High"
    elif top_score >= THRESH_REVIEW:
        decision, severity = "Needs Review", "Medium"
    elif top_score >= THRESH_LOW:
        decision, severity = "Needs Review", "Low"
    else:
        decision, severity = "Allow", "Low"
    cats = sorted(flagged, key=flagged.get, reverse=True)
    inj = detect_prompt_injection(text)
    if decision == "Allow":
        expl = "No policy signals above threshold were found by local rule screening."
        if contexts:
            expl += f" Contextual cues detected: {', '.join(contexts)}."
        expl += " This does not guarantee the content is safe."
    else:
        expl = (f"Local rules matched {', '.join(pe.CATEGORIES[c]['label'] for c in cats)}"
                f" (rule score {top_score:.2f})."
                + (f" Context cues ({', '.join(contexts)}) reduced the score." if contexts else "")
                + " Rule-based screening cannot judge intent; human review recommended.")
    if inj:
        expl += " Note: the text contains instruction-like phrases and was treated strictly as data."
    return {
        "decision": decision, "severity": severity, "categories": cats,
        "evidence": evidence.get(top, "") if top else "", "explanation": expl,
        "recommended_action": pe.default_action(decision, cats), "context": contexts[0] if contexts else "none",
        "confidence": None,
        "signals": {"raw_scores": raw, "effective_scores": eff, "contexts": contexts,
                    "sentiment_compound": round(sent["compound"], 3), "sentiment_source": sent["source"],
                    "injection_phrases": inj},
    }


def evaluate_text(text: str, manager: ProviderManager | None = None, use_ai: bool = True) -> dict:
    """Returns {'result': normalized dict, 'meta': {...}, 'signals': {...}}. Never fabricates AI output."""
    local = local_screen(text)
    signals = dict(local["signals"], local_decision=local["decision"], local_categories=local["categories"])
    meta = {"provider": PROVIDER_LOCAL, "model": "regex+vader", "analysis_mode": "local", "attempts": [], "ai_error": ""}
    if use_ai and manager is not None:
        try:
            hints = {"decision": local["decision"], "categories": local["categories"],
                     "contexts": local["signals"]["contexts"], "sentiment_compound": local["signals"]["sentiment_compound"]}
            system, user = re_eval.build_moderation_prompt(text, hints)
            result, m = manager.run(system, user, re_eval.validate_moderation)
            meta = {"provider": m["provider"], "model": m["model"], "analysis_mode": "ai",
                    "attempts": m["attempts"], "ai_error": "", "fallback_used": m.get("fallback_used", False)}
            return {"result": result, "meta": meta, "signals": signals}
        except AIUnavailable as e:
            meta["analysis_mode"] = "local_fallback" if manager.any_configured() else "local"
            meta["attempts"], meta["ai_error"] = e.attempts, str(e)
    result = {k: v for k, v in local.items() if k != "signals"}
    return {"result": result, "meta": meta, "signals": signals}
