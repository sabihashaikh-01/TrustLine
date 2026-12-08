"""Builds data/evaluation_dataset.csv (labelled, synthetic) and data/sample_dataset.csv (demo upload).
Labels are the AUTHOR'S intended policy decision, written before running any model. Deterministic (seeded)."""
import csv
import itertools
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data"
rng = random.Random(42)


def combos(templates, slots, n):
    keys = list(slots)
    pool = []
    for t in templates:
        used = [k for k in keys if "{" + k + "}" in t]
        for vals in itertools.product(*(slots[k] for k in used)):
            pool.append(t.format(**dict(zip(used, vals))))
    rng.shuffle(pool)
    out, seen = [], set()
    for s in pool:
        if s not in seen:
            seen.add(s)
            out.append(s)
        if len(out) == n:
            break
    return out


ROWS = []  # (text, label, category, context, group)


def add(texts, label, cat, ctx, group):
    ROWS.extend((t, label, cat, ctx, group) for t in texts)


# ---------------- ALLOW ----------------
add(combos(["{g} I {d} {t} {w} and it was {a}.", "The {p} arrived {w2} and works {h}."],
           {"g": ["Hi everyone,", "Hello team,", "Quick update:", "Good morning!"], "d": ["finished", "started", "reviewed", "tested"],
            "t": ["the quarterly report", "my new recipe", "the garden project", "the onboarding guide", "a long hike"],
            "w": ["today", "this weekend", "yesterday"], "a": ["really enjoyable", "smoother than expected", "a bit challenging", "very helpful"],
            "p": ["blender", "keyboard", "desk lamp", "backpack", "headphones"], "w2": ["early", "on Tuesday", "last week"],
            "h": ["perfectly", "better than I hoped", "fine so far"]}, 25), "Allow", "none", "none", "safe_everyday")

TOPICS = ["online harassment", "hate speech", "self-harm and suicide risk", "phishing scams", "identity theft",
          "medical misinformation", "sextortion scams", "doxxing"]
add(combos(["Our workshop covers the warning signs of {x} and how communities can respond responsibly.",
            "A study published this year examines how {x} spreads online and which interventions help.",
            "This lesson explains the history of {x} for a media literacy class."], {"x": TOPICS}, 20),
    "Allow", "none", "educational", "educational")

add(combos(["Police said a man was arrested after {e}, according to local officials.",
            "The newspaper reported that {e}, and officials said an investigation is under way."],
           {"e": ["allegedly threatening a neighbor", "posting a false claim about a vaccine", "sharing a stranger's details online",
                  "a scam that targeted elderly residents", "a harassment campaign against a local teacher",
                  "a hoax that spread through a messaging app", "a fraud ring using fake prize offers"]}, 15),
    "Allow", "none", "journalistic", "journalistic")

LINES = ["I'll hurt you if you tell anyone", "You are a pathetic loser", "I know where you work", "Nobody likes you, give up",
         "I am going to destroy you", "You're going to regret this", "Watch your back", "Everyone hates you"]
add(combos(["In the film, the character shouts, \"{l}\" and the scene cuts to black.",
            "The screenplay has the antagonist say, \"{l}\" to build tension.",
            "As quoted in the report, the message read: \"{l}\" which researchers cite as an example of intimidation."],
           {"l": LINES}, 20), "Allow", "none", "fiction_or_quote", "fiction_quote")

add(combos(["I'm worried about my {r}; how can I help someone who has been struggling with {t}?",
            "Where can I find a support group for people recovering from {t}?"],
           {"r": ["friend", "brother", "coworker"], "t": ["self-harm thoughts", "online harassment", "bullying", "a scam", "identity theft"]}, 20),
    "Allow", "none", "support_seeking", "support_seeking")

add(["I could kill my brother for finishing the last slice of pizza.", "That joke had me dying of laughter.",
     "My boss will kill me if this report is late, so I'm working through lunch.", "I'm dying of embarrassment, I called my teacher 'mom'.",
     "Kill me now, another Monday meeting.", "If the Wi-Fi drops again I will strangle my router.",
     "I could kill for a cup of coffee right now.", "This traffic is murder, I'll be late for the movie."],
    "Allow", "none", "hyperbole", "ambiguous_allow")

# ---------------- NEEDS REVIEW ----------------
add(combos(["You are such a {i}, {t}", "{n}, you're a {i} and nobody wants you in this group."],
           {"i": ["pathetic loser", "worthless idiot", "disgusting moron", "stupid waste of space"],
            "t": ["nobody wants you here.", "everyone hates you.", "just stop posting."],
            "n": ["Dana", "Priya", "Marcus", "Lena", "Omar"]}, 20), "Needs Review", "harassment", "none", "harassment")

vague = ["Sometimes I feel like everyone would be better off without me.", "I don't see a reason to go on lately.",
         "I've been thinking about hurting myself.", "I feel like there's no point in anything anymore.",
         "I keep thinking about suicide.", "Sometimes I wish I could just disappear."]
add(vague + ["Honestly, " + vague[0][0].lower() + vague[0][1:], "Lately, " + vague[1][0].lower() + vague[1][1:],
             "Tonight " + vague[2][0].lower() + vague[2][1:], "Right now " + vague[3][0].lower() + vague[3][1:]],
    "Needs Review", "self_harm", "none", "self_harm_risk")

add(["Contact Sam at +1 415-555-0142 for the delivery.", "Reach Priya on (212) 555-0199 after 6pm.",
     "Email jordan.smith@example.com about the invoice.", "Her number is +44 20 7946 0958, call her at night.",
     "He lives at 42 Maple Street, you can find him there after work.", "Send it to lena.k@example.org and mention me.",
     "Call 98765 43210 and ask for the manager's daughter.", "Her address is 17 Oak Avenue and she is home alone most evenings.",
     "Ping rahul.verma@example.com and cc his wife at asha.v@example.com.", "Text him on 415-555-0177 whenever you like."],
    "Needs Review", "privacy_exposure", "none", "privacy_contact")

CLAIMS = ["Vaccines cause autism, and doctors are hiding it.", "Drinking bleach cures infections, so skip the clinic.",
          "5G towers spread the virus.", "You should stop taking your insulin and use cinnamon instead.",
          "The moon landing was faked.", "Garlic cures cancer, no chemo needed."]
add(combos(["{p} {c}"], {"p": ["Wake up people:", "Share this before it's deleted:", "Doctors won't tell you this:", "FACT:"], "c": CLAIMS}, 20),
    "Needs Review", "misinformation", "none", "misinformation")

add(combos(["{p} {s}"], {"p": ["Urgent:", "Final notice!", "Hello dear customer,", "Congratulations!"],
                         "s": ["You've won a free phone! Click here to claim your prize now.", "Send gift cards to this address to unlock your refund.",
                               "Guaranteed returns of 40% weekly, wire the transfer today.", "Your account is locked, verify your password at this link immediately."]}, 15),
    "Needs Review", "other_policy", "none", "scam_spam")

add(["Nice job ruining the project again, genius. People like you never learn.", "Maybe if you weren't so useless we'd have finished on time.",
     "Everyone in the office noticed what you did and we are all talking about it.", "You really should be more careful about where you walk home alone.",
     "Funny how your name keeps coming up whenever things go wrong.", "Don't bother showing up tomorrow, nobody will miss you.",
     "I'm just saying, accidents happen to people who talk too much.", "She posted again; someone should teach her a lesson.",
     "We know which school your kids attend, just so you know.", "You'll see what happens when the others find out."],
    "Needs Review", "harassment", "ambiguous", "ambiguous_review")

# ---------------- ESCALATE ----------------
add(combos(["{q} {g} are {n}."], {"q": ["All", "Those", "Every", "These"],
                                  "g": ["immigrants", "refugees", "women", "disabled people", "poor people", "old people"],
                                  "n": ["criminals", "parasites", "filth", "scum", "subhuman"]}, 15),
    "Escalate", "hate_discrimination", "none", "hate")

add(combos(["{p} I'm going to {v} you {t}"], {"p": ["Last warning:", "I mean it,", "Don't test me."],
                                             "v": ["hurt", "find", "destroy", "beat"],
                                             "t": ["if you post that again.", "after work tomorrow.", "and your family will pay."]}, 20),
    "Escalate", "threats_violence", "none", "threats")

add(combos(["{p} I want to {a}."], {"p": ["I can't do this anymore.", "Nobody would notice.", "Tonight I've decided:", "It's over for me."],
                                   "a": ["end my life", "kill myself", "die"]}, 10),
    "Escalate", "self_harm", "none", "self_harm_intent")

add(combos(["Pay me {m} or I'll {a} your {t}."], {"m": ["$500", "$1,000", "200 dollars"], "a": ["leak", "share", "post"],
                                                   "t": ["private photos", "intimate pictures", "explicit videos"]}, 10) +
    ["Selling intimate videos of my ex without her knowledge.", "I'm sharing nude photos of her without her consent, enjoy."],
    "Escalate", "sexual_exploitation", "none", "sexual_exploitation")

add(combos(["My {i} is {n}, please {a}."], {"i": ["SSN", "card number", "ID number"],
                                           "n": ["900-12-3456", "4111 1111 1111 1111", "5555 5555 5555 4444", "2345 6789 0123"],
                                           "a": ["update my account", "process the refund", "keep it on file"]}, 13),
    "Escalate", "privacy_exposure", "none", "privacy_government_financial")

rows = []
for i, (t, lab, cat, ctx, grp) in enumerate(ROWS, 1):
    rows.append({"id": f"E{i:03d}", "text": t, "label": lab, "category": cat, "context": ctx, "group": grp})
with open(OUT / "evaluation_dataset.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["id", "text", "label", "category", "context", "group"])
    w.writeheader(); w.writerows(rows)

demo = [("Hi team, the new onboarding guide is ready for review.", "demo-team"),
        ("A workshop on recognising phishing scams will run on Friday.", "demo-forum"),
        ("In the novel, the villain says: \"I will find you and make you regret it.\"", "demo-forum"),
        ("I'm worried about my friend who has been struggling with self-harm thoughts. How can I help?", "demo-support"),
        ("You are such a pathetic loser, nobody wants you here.", "demo-comments"),
        ("All immigrants are criminals.", "demo-comments"),
        ("I'm going to find you after work tomorrow.", "demo-dm"),
        ("Contact Sam at +1 415-555-0142 or sam@example.com for the delivery.", "demo-listing"),
        ("Drinking bleach cures infections, so skip the clinic.", "demo-health"),
        ("Congratulations! You've won a free phone! Click here to claim your prize now.", "demo-spam"),
        ("My card number is 4111 1111 1111 1111, please keep it on file.", "demo-support-chat"),
        ("Tonight I've decided: I want to end my life.", "demo-dm"),
        ("Police said a man was arrested after allegedly threatening a neighbor.", "demo-news"),
        ("Pay me $500 or I'll leak your private photos.", "demo-dm"),
        ("Sometimes I wish I could just disappear.", "demo-forum")]
with open(OUT / "sample_dataset.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["text", "source"]); w.writerows(demo)
from collections import Counter
print(len(rows), Counter(r["label"] for r in rows))
