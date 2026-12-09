"""Analytics from real database records, plus a clearly-labelled synthetic benchmark."""
from __future__ import annotations
import json
import pandas as pd
import config
from database import database as db
from modules.content_moderation import evaluate_text
from modules.policy_engine import DECISIONS
from database.database import utcnow


def decision_counts(df): return df.groupby("ai_decision").size().rename("count").reset_index() if not df.empty else df
def provider_usage(df): return df.groupby(["provider", "analysis_mode"]).size().rename("count").reset_index() if not df.empty else df
def review_outcomes(df): return df.groupby("review_status").size().rename("count").reset_index() if not df.empty else df
def module_counts(df): return df.groupby("module").size().rename("count").reset_index() if not df.empty else df


def category_counts(df):
    if df.empty:
        return df
    ex = df.explode("categories_list").dropna(subset=["categories_list"])
    return ex.groupby("categories_list").size().rename("count").reset_index().rename(columns={"categories_list": "category"}) if not ex.empty else ex


def severity_trend(df):
    if df.empty:
        return df
    d = df.assign(day=df["created_utc"].dt.strftime("%Y-%m-%d"))
    return d.groupby(["day", "severity"]).size().rename("count").reset_index()


def eval_trend(df):
    if df.empty:
        return df
    d = df.assign(day=df["created_utc"].dt.strftime("%Y-%m-%d"))
    return d.groupby("day").agg(evaluations=("case_id", "count"), flagged=("flagged", "sum")).reset_index()


def reviewer_agreement(df) -> dict | None:
    """Share of human-reviewed flagged cases whose AI decision was Confirmed vs Overturned.
    This is reviewer agreement, NOT model accuracy (reviewers are not ground truth)."""
    r = df[df["review_status"].isin(["Confirmed", "Overturned"])] if not df.empty else df
    if r.empty:
        return None
    c = int((r["review_status"] == "Confirmed").sum())
    return {"reviewed": len(r), "confirmed": c, "overturned": len(r) - c, "agreement_rate": c / len(r)}


# -------------------------------------------------------------- synthetic benchmark
def run_benchmark(manager=None, use_ai: bool = False, limit: int | None = None, progress=None) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
    df = pd.read_csv(config.EVAL_CSV, dtype=str, keep_default_na=False)
    if limit:
        df = df.sample(n=min(limit, len(df)), random_state=1).reset_index(drop=True)
    preds, modes, failures, consecutive = [], [], 0, 0
    for i, row in df.iterrows():
        ai_on = use_ai and manager is not None and consecutive < config.AI_CIRCUIT_BREAKER
        out = evaluate_text(row["text"], manager if ai_on else None, use_ai=ai_on)
        m = out["meta"]
        consecutive = consecutive + 1 if (ai_on and m["analysis_mode"] != "ai") else 0
        failures += int(ai_on and m["analysis_mode"] != "ai")
        preds.append(out["result"]["decision"]); modes.append(m["analysis_mode"])
        if progress:
            progress((i + 1) / len(df))
    y, p = df["label"].tolist(), preds
    p_, r_, f_, s_ = precision_recall_fscore_support(y, p, labels=DECISIONS, zero_division=0)
    cm = confusion_matrix(y, p, labels=DECISIONS)
    yb, pb = [l != "Allow" for l in y], [l != "Allow" for l in p]
    tp = sum(a and b for a, b in zip(yb, pb)); fp = sum((not a) and b for a, b in zip(yb, pb))
    fn = sum(a and (not b) for a, b in zip(yb, pb)); tn = sum((not a) and (not b) for a, b in zip(yb, pb))
    res = {
        "type": "SYNTHETIC benchmark (author-labelled). Not real-world performance.",
        "run_utc": utcnow(), "rows": len(df), "mode": "ai" if use_ai else "local_rules",
        "mode_counts": pd.Series(modes).value_counts().to_dict(), "ai_failures": failures,
        "label_distribution": df["label"].value_counts().to_dict(),
        "accuracy": float(accuracy_score(y, p)),
        "per_class": {l: {"precision": float(p_[i]), "recall": float(r_[i]), "f1": float(f_[i]), "support": int(s_[i])}
                      for i, l in enumerate(DECISIONS)},
        "confusion_matrix": {"labels": DECISIONS, "matrix": cm.tolist()},
        "binary_flagged_vs_allow": {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                                    "false_positive_rate": fp / (fp + tn) if fp + tn else None,
                                    "false_negative_rate": fn / (fn + tp) if fn + tp else None},
    }
    errs = df.assign(predicted=p)
    errs = errs[errs["label"] != errs["predicted"]][["id", "text", "label", "predicted", "category", "context"]]
    res["errors_sample"] = errs.head(25).to_dict("records")
    if not use_ai or (use_ai and failures == 0 and len(df) == len(pd.read_csv(config.EVAL_CSV))):
        config.BENCHMARK_JSON.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def load_benchmark() -> dict | None:
    try:
        return json.loads(config.BENCHMARK_JSON.read_text(encoding="utf-8"))
    except Exception:
        return None
