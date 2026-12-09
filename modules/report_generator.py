"""CSV and PDF report generation (ReportLab)."""
from __future__ import annotations
import io
from xml.sax.saxutils import escape
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.graphics.shapes import Drawing
from reportlab.graphics.charts.barcharts import HorizontalBarChart
from database.database import utcnow
from utils.helpers import df_to_safe_csv

MINT, DARK, GREY = colors.HexColor("#2F8F74"), colors.HexColor("#101719"), colors.HexColor("#5B6B68")


def cases_csv(df: pd.DataFrame) -> bytes:
    cols = ["case_id", "created_utc", "module", "source", "ai_decision", "final_decision", "severity", "categories",
            "review_status", "provider", "model", "analysis_mode", "confidence", "explanation", "recommended_action",
            "reviewer", "reviewer_notes", "content"]
    out = df[[c for c in cols if c in df.columns]].copy()
    if "created_utc" in out:
        out["created_utc"] = out["created_utc"].astype(str)
    return df_to_safe_csv(out)


def _table(rows, widths=None, header=True):
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    st = [("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#C9D3D0")),
          ("VALIGN", (0, 0), (-1, -1), "TOP"), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6F5")])]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), DARK), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
    t.setStyle(TableStyle(st))
    return t


def _bar(series: pd.Series, title: str, styles):
    if series.empty:
        return []
    d = Drawing(170 * mm, max(30, 14 * len(series) + 20))
    ch = HorizontalBarChart()
    ch.x, ch.y, ch.width, ch.height = 90, 8, 250, 14 * len(series)
    ch.data = [list(series.values[::-1])]
    ch.categoryAxis.categoryNames = [str(i)[:28] for i in series.index[::-1]]
    ch.categoryAxis.labels.fontSize = 7; ch.valueAxis.labels.fontSize = 7
    ch.bars[0].fillColor = MINT; ch.valueAxis.valueMin = 0
    d.add(ch)
    return [Paragraph(title, styles["H3"]), d]


def build_pdf(df: pd.DataFrame, stats: dict, benchmark: dict | None = None, agreement: dict | None = None) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                            title="Trustline Report", author="Trustline")
    ss = getSampleStyleSheet()
    styles = {"H1": ParagraphStyle("H1", parent=ss["Title"], textColor=DARK, alignment=0, fontSize=20),
              "H2": ParagraphStyle("H2", parent=ss["Heading2"], textColor=MINT, spaceBefore=10),
              "H3": ParagraphStyle("H3", parent=ss["Heading3"], textColor=DARK, spaceBefore=6),
              "B": ParagraphStyle("B", parent=ss["BodyText"], fontSize=9, leading=12),
              "S": ParagraphStyle("S", parent=ss["BodyText"], fontSize=7.5, leading=10, textColor=GREY)}
    P = lambda t, s="B": Paragraph(escape(str(t)), styles[s])
    el = [Paragraph("Trustline — Trust &amp; Safety Report", styles["H1"]),
          P(f"Generated {utcnow()} UTC from the local case database.", "S"), Spacer(1, 6)]
    el += [Paragraph("Summary", styles["H2"]),
           _table([["Metric", "Value"], ["Total evaluations", stats["total"]], ["Flagged cases", stats["flagged"]],
                   ["High-severity flagged", stats["high"]], ["Pending reviews", stats["pending"]],
                   ["Confirmed", stats["confirmed"]], ["Overturned", stats["overturned"]], ["Escalated", stats["escalated"]]],
                  [80 * mm, 40 * mm])]
    if df.empty:
        el += [Spacer(1, 8), P("No evaluation records exist yet, so no distributions are shown.")]
    else:
        el.append(Paragraph("Distributions", styles["H2"]))
        el += _bar(df["ai_decision"].value_counts(), "AI decisions", styles)
        el += _bar(df["severity"].value_counts(), "Severity", styles)
        cats = df.explode("categories_list")["categories_list"].dropna().value_counts()
        el += _bar(cats, "Categories", styles)
        el += _bar(df["provider"].value_counts(), "Provider / mode used", styles)
        el += _bar(df["review_status"].value_counts(), "Review outcomes", styles)
        if agreement:
            el.append(P(f"Reviewer agreement: {agreement['confirmed']} of {agreement['reviewed']} reviewed cases confirmed "
                        f"({agreement['agreement_rate']:.0%}). This measures reviewer agreement, not model accuracy.", "S"))
        el += [Paragraph("Most recent cases (up to 25)", styles["H2"])]
        rec = df.sort_values("created_utc", ascending=False).head(25)
        rows = [["Case ID", "UTC", "Decision", "Sev.", "Status", "Provider"]]
        for _, r in rec.iterrows():
            rows.append([r["case_id"], str(r["created_utc"])[:16], r["ai_decision"], r["severity"], r["review_status"], r["provider"]])
        el.append(_table(rows, [38 * mm, 30 * mm, 28 * mm, 14 * mm, 25 * mm, 30 * mm]))
    el.append(Paragraph("Synthetic benchmark", styles["H2"]))
    if benchmark:
        el.append(P(f"{benchmark['type']} Run {benchmark['run_utc']} UTC, mode: {benchmark['mode']}, rows: {benchmark['rows']}, "
                    f"accuracy: {benchmark['accuracy']:.3f}.", "B"))
        rows = [["Class", "Precision", "Recall", "F1", "Support"]] + [
            [k, f"{v['precision']:.3f}", f"{v['recall']:.3f}", f"{v['f1']:.3f}", v["support"]] for k, v in benchmark["per_class"].items()]
        el.append(_table(rows, [40 * mm, 28 * mm, 28 * mm, 28 * mm, 24 * mm]))
        b = benchmark["binary_flagged_vs_allow"]
        el.append(P(f"Flagged-vs-Allow: TP={b['tp']}, FP={b['fp']}, FN={b['fn']}, TN={b['tn']}.", "S"))
    else:
        el.append(P("No benchmark has been run. Metrics are only reported when labelled data is evaluated."))
    el += [Spacer(1, 10), P("Confidence values, where present, are model-reported and not calibrated. Case statistics describe "
                            "records in this database only and are not estimates of real-world prevalence or accuracy.", "S")]
    doc.build(el)
    return buf.getvalue()
