"""SQLite persistence: evaluations/cases, audit history, provider events. All SQL is parameterized."""
from __future__ import annotations
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
import pandas as pd
import config

REVIEW_STATUSES = ["Pending", "Confirmed", "Overturned", "Escalated", "Closed"]
NON_FLAG = ("Allow", "Pass", "No Concern")

SCHEMA = """
CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT NOT NULL UNIQUE,
    created_utc TEXT NOT NULL,
    module TEXT NOT NULL,
    source TEXT NOT NULL,
    content TEXT NOT NULL,
    ai_decision TEXT NOT NULL,
    severity TEXT NOT NULL,
    categories TEXT NOT NULL DEFAULT '[]',
    evidence TEXT DEFAULT '',
    explanation TEXT DEFAULT '',
    recommended_action TEXT DEFAULT '',
    provider TEXT NOT NULL,
    model TEXT DEFAULT '',
    confidence REAL,
    analysis_mode TEXT NOT NULL,
    details TEXT DEFAULT '{}',
    review_status TEXT NOT NULL DEFAULT 'Pending',
    final_decision TEXT,
    reviewer_notes TEXT DEFAULT '',
    reviewer TEXT DEFAULT '',
    reviewed_utc TEXT,
    is_demo INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_eval_created ON evaluations(created_utc);
CREATE INDEX IF NOT EXISTS idx_eval_status ON evaluations(review_status);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT NOT NULL,
    ts_utc TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    old_value TEXT DEFAULT '',
    new_value TEXT DEFAULT '',
    note TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_audit_case ON audit_log(case_id);
CREATE TABLE IF NOT EXISTS provider_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc TEXT NOT NULL,
    provider TEXT NOT NULL,
    success INTEGER NOT NULL,
    error TEXT DEFAULT ''
);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@contextmanager
def get_conn():
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(config.DB_PATH), timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with get_conn() as c:
        c.executescript(SCHEMA)


def _case_id() -> str:
    return f"TRL-{datetime.now(timezone.utc):%Y%m%d}-{uuid.uuid4().hex[:6].upper()}"


def insert_evaluation(rec: dict) -> str:
    """Insert an evaluation as a case. Returns the unique case ID."""
    decision = rec["ai_decision"]
    flagged = decision not in NON_FLAG
    status = "Pending" if flagged else "Closed"
    now = utcnow()
    conf = rec.get("confidence")
    for _ in range(5):
        cid = _case_id()
        try:
            with get_conn() as c:
                c.execute(
                    """INSERT INTO evaluations (case_id, created_utc, module, source, content, ai_decision,
                       severity, categories, evidence, explanation, recommended_action, provider, model,
                       confidence, analysis_mode, details, review_status, is_demo)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (cid, now, rec["module"], rec.get("source", "manual"), rec["content"], decision,
                     rec.get("severity", "Low"), json.dumps(rec.get("categories", [])),
                     rec.get("evidence", ""), rec.get("explanation", ""), rec.get("recommended_action", ""),
                     rec["provider"], rec.get("model", ""), None if conf is None else float(conf),
                     rec["analysis_mode"], json.dumps(rec.get("details", {}), default=str), status,
                     1 if rec.get("is_demo") else 0),
                )
                c.execute(
                    "INSERT INTO audit_log (case_id, ts_utc, actor, action, old_value, new_value, note) VALUES (?,?,?,?,?,?,?)",
                    (cid, now, "system", "created", "", decision,
                     f"Initial status {status}" + ("" if flagged else " (auto-closed: no flag raised, no human review)")),
                )
            return cid
        except sqlite3.IntegrityError:
            continue
    raise RuntimeError("Could not allocate a unique case ID")


def _like(s: str) -> str:
    return "%" + s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def search_cases(query: str = "", statuses=None, decisions=None, severities=None, modules=None,
                 category: str = "", date_from: str = "", date_to: str = "", flagged_only: bool = False,
                 limit: int = 1000) -> pd.DataFrame:
    sql, params = "SELECT * FROM evaluations WHERE 1=1", []
    if query:
        sql += " AND (case_id LIKE ? ESCAPE '\\' OR content LIKE ? ESCAPE '\\' OR explanation LIKE ? ESCAPE '\\')"
        params += [_like(query)] * 3
    for col, vals in (("review_status", statuses), ("ai_decision", decisions), ("severity", severities), ("module", modules)):
        if vals:
            sql += f" AND {col} IN ({','.join('?' * len(vals))})"
            params += list(vals)
    if category:
        sql += " AND categories LIKE ? ESCAPE '\\'"
        params.append(_like(f'"{category}"'))
    if date_from:
        sql += " AND created_utc >= ?"
        params.append(date_from)
    if date_to:
        sql += " AND created_utc <= ?"
        params.append(date_to + "T23:59:59Z" if len(date_to) == 10 else date_to)
    if flagged_only:
        sql += f" AND ai_decision NOT IN ({','.join('?' * len(NON_FLAG))})"
        params += list(NON_FLAG)
    sql += " ORDER BY created_utc DESC, id DESC LIMIT ?"
    params.append(int(limit))
    with get_conn() as c:
        return pd.read_sql_query(sql, c, params=params)


def get_case(case_id: str) -> dict | None:
    with get_conn() as c:
        row = c.execute("SELECT * FROM evaluations WHERE case_id = ?", (case_id,)).fetchone()
    return dict(row) if row else None


def update_review(case_id: str, status: str, final_decision: str | None, notes: str, reviewer: str) -> list[str]:
    """Record a human review. The original AI decision is never modified. Returns list of audit actions written."""
    if status not in REVIEW_STATUSES:
        raise ValueError(f"Invalid status: {status}")
    notes = (notes or "")[: config.MAX_NOTES_CHARS]
    reviewer = (reviewer or "reviewer").strip()[:60] or "reviewer"
    case = get_case(case_id)
    if not case:
        raise ValueError("Case not found")
    now = utcnow()
    actions = []
    with get_conn() as c:
        if status != case["review_status"]:
            c.execute("INSERT INTO audit_log (case_id, ts_utc, actor, action, old_value, new_value, note) VALUES (?,?,?,?,?,?,?)",
                      (case_id, now, reviewer, "status_changed", case["review_status"], status, notes[:300]))
            actions.append("status_changed")
        old_final = case["final_decision"] or ""
        if (final_decision or "") != old_final:
            c.execute("INSERT INTO audit_log (case_id, ts_utc, actor, action, old_value, new_value, note) VALUES (?,?,?,?,?,?,?)",
                      (case_id, now, reviewer, "decision_override" if final_decision else "override_cleared",
                       old_final or case["ai_decision"], final_decision or "", notes[:300]))
            actions.append("decision_override")
        if notes != (case["reviewer_notes"] or ""):
            c.execute("INSERT INTO audit_log (case_id, ts_utc, actor, action, old_value, new_value, note) VALUES (?,?,?,?,?,?,?)",
                      (case_id, now, reviewer, "notes_updated", "", "", f"{len(notes)} chars"))
            actions.append("notes_updated")
        c.execute("""UPDATE evaluations SET review_status=?, final_decision=?, reviewer_notes=?, reviewer=?, reviewed_utc=?
                     WHERE case_id=?""", (status, final_decision or None, notes, reviewer, now, case_id))
    return actions


def get_audit(case_id: str) -> pd.DataFrame:
    with get_conn() as c:
        return pd.read_sql_query(
            "SELECT ts_utc, actor, action, old_value, new_value, note FROM audit_log WHERE case_id=? ORDER BY id ASC",
            c, params=[case_id])


def delete_demo_cases(case_ids: list[str] | None = None) -> int:
    """Delete only cases flagged is_demo=1. Audit rows are retained; a 'deleted' entry is appended."""
    with get_conn() as c:
        if case_ids is None:
            rows = c.execute("SELECT case_id FROM evaluations WHERE is_demo=1").fetchall()
            ids = [r["case_id"] for r in rows]
        else:
            if not case_ids:
                return 0
            q = f"SELECT case_id FROM evaluations WHERE is_demo=1 AND case_id IN ({','.join('?' * len(case_ids))})"
            ids = [r["case_id"] for r in c.execute(q, list(case_ids)).fetchall()]
        now = utcnow()
        for cid in ids:
            c.execute("DELETE FROM evaluations WHERE case_id=?", (cid,))
            c.execute("INSERT INTO audit_log (case_id, ts_utc, actor, action, old_value, new_value, note) VALUES (?,?,?,?,?,?,?)",
                      (cid, now, "reviewer", "deleted", "", "", "Demonstration case deleted"))
    return len(ids)


def all_evaluations() -> pd.DataFrame:
    with get_conn() as c:
        df = pd.read_sql_query("SELECT * FROM evaluations ORDER BY created_utc ASC, id ASC", c)
    if not df.empty:
        df["created_utc"] = pd.to_datetime(df["created_utc"], utc=True)
        df["categories_list"] = df["categories"].apply(lambda s: json.loads(s) if s else [])
        df["flagged"] = ~df["ai_decision"].isin(NON_FLAG)
    return df


def count_demo() -> int:
    with get_conn() as c:
        return c.execute("SELECT COUNT(*) FROM evaluations WHERE is_demo=1").fetchone()[0]


def stats() -> dict:
    ph = ",".join("?" * len(NON_FLAG))
    with get_conn() as c:
        q = lambda sql, p=(): c.execute(sql, p).fetchone()[0]
        return {
            "total": q("SELECT COUNT(*) FROM evaluations"),
            "flagged": q(f"SELECT COUNT(*) FROM evaluations WHERE ai_decision NOT IN ({ph})", NON_FLAG),
            "high": q(f"SELECT COUNT(*) FROM evaluations WHERE severity='High' AND ai_decision NOT IN ({ph})", NON_FLAG),
            "pending": q("SELECT COUNT(*) FROM evaluations WHERE review_status='Pending'"),
            "confirmed": q("SELECT COUNT(*) FROM evaluations WHERE review_status='Confirmed'"),
            "escalated": q("SELECT COUNT(*) FROM evaluations WHERE review_status='Escalated'"),
            "overturned": q("SELECT COUNT(*) FROM evaluations WHERE review_status='Overturned'"),
        }


def log_provider_event(provider: str, success: bool, error: str = "") -> None:
    try:
        with get_conn() as c:
            c.execute("INSERT INTO provider_events (ts_utc, provider, success, error) VALUES (?,?,?,?)",
                      (utcnow(), provider, 1 if success else 0, (error or "")[:300]))
    except Exception:
        pass  # logging must never break an evaluation


def provider_events_df() -> pd.DataFrame:
    with get_conn() as c:
        return pd.read_sql_query("SELECT * FROM provider_events ORDER BY id ASC", c)
