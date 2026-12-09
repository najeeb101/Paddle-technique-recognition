"""Downloadable player report, built from the same result object as the web page.

No inference or rescoring is performed during a download. ReportLab is imported only by the
report endpoint. The video remains a separate MP4 using the existing overlay/privacy choice.
"""
from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Drawing, Line, Path as ShapePath, PolyLine, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

from .advice import FEATURE_LABELS
from .presentation import display_score

NAVY = colors.HexColor("#123866")
BLUE = colors.HexColor("#3767c7")
TEAL = colors.HexColor("#12877c")
MUTED = colors.HexColor("#576a80")
PALE = colors.HexColor("#edf3fa")


def _runs(values):
    run = []
    for i, v in enumerate(values):
        if v is not None and math.isfinite(v):
            run.append((i, float(v)))
        elif run:
            yield run
            run = []
    if run:
        yield run


def curve_drawing(curve: dict, comparison: dict, width: float, height: float = 145) -> Drawing:
    """Vector plot; missing values break lines rather than being drawn as zero."""
    d = Drawing(width, height)
    left, right, bottom, top = 40, 8, 27, 25
    pw, ph = width - left - right, height - bottom - top
    all_values = [v for name in ("player", "professionals", "low", "high")
                  for v in curve[name] if v is not None and math.isfinite(v)]
    lo, hi = (min(all_values), max(all_values)) if all_values else (0, 1)
    margin = max((hi - lo) * 0.1, 0.05 if curve["unit"] == "torso lengths" else 1)
    lo, hi = lo - margin, hi + margin
    n = max(len(curve["player"]) - 1, 1)
    x = lambda i: left + i / n * pw
    y = lambda v: bottom + (v - lo) / (hi - lo) * ph
    d.add(String(left, height - 10, curve["label"], fontName="Helvetica-Bold", fontSize=10, fillColor=NAVY))
    d.add(String(width - right, height - 10, f"Score {display_score(curve['score'])}/100", textAnchor="end",
                 fontName="Helvetica", fontSize=9, fillColor=MUTED))
    for k in range(4):
        value = lo + k / 3 * (hi - lo)
        yy = y(value)
        label = f"{value:.1f}" if curve["unit"] == "torso lengths" else f"{value:.0f}"
        d.add(Line(left, yy, width - right, yy, strokeColor=colors.HexColor("#dce3ec"), strokeWidth=.5))
        d.add(String(left - 6, yy - 3, label, textAnchor="end", fontSize=7.5, fillColor=MUTED))
    valid_band = [a if a is not None and b is not None else None for a, b in zip(curve["low"], curve["high"])]
    for run in _runs(valid_band):
        if len(run) < 2:
            continue
        path = ShapePath(fillColor=colors.HexColor("#d6ece8"), strokeColor=None)
        path.moveTo(x(run[0][0]), y(curve["low"][run[0][0]]))
        for i, _ in run[1:]:
            path.lineTo(x(i), y(curve["low"][i]))
        for i, _ in reversed(run):
            path.lineTo(x(i), y(curve["high"][i]))
        path.closePath()
        d.add(path)
    contact = comparison.get("contact_index", 40)
    d.add(Line(x(contact), bottom, x(contact), bottom + ph, strokeColor=colors.HexColor("#9aabbf"),
               strokeWidth=.7, strokeDashArray=[2, 3]))
    for key, color in (("professionals", TEAL), ("player", BLUE)):
        for run in _runs(curve[key]):
            if len(run) > 1:
                d.add(PolyLine([c for i, v in run for c in (x(i), y(v))], strokeColor=color, strokeWidth=1.7))
    for i, label, anchor in ((0, "Start", "start"), (n / 2, "Swing progress", "middle"), (n, "Finish", "end")):
        d.add(String(x(i), 12, label, textAnchor=anchor, fontSize=7.5, fillColor=MUTED))
    unit = "Relative height" if curve["unit"] == "torso lengths" else "Degrees"
    d.add(String(left, height - 22, unit, fontSize=6.5, fillColor=MUTED))
    return d


def _date_label(value: str | None) -> str:
    if not value:
        return ""
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone().strftime("%d %b %Y, %H:%M")
    except ValueError:
        return str(value)


def build_report(result: dict, output: str | Path) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=42, rightMargin=42, topMargin=43,
                            bottomMargin=38, title="Padel stroke report", author="Padel stroke check")
    base = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle("PlayerTitle", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=22,
                                leading=26, textColor=NAVY, spaceAfter=6),
        "heading": ParagraphStyle("PlayerHeading", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=13,
                                  leading=17, textColor=NAVY, spaceAfter=9, spaceBefore=10),
        "body": ParagraphStyle("PlayerBody", parent=base["BodyText"], fontName="Helvetica", fontSize=9.5,
                               leading=13, textColor=NAVY, spaceAfter=5),
        "muted": ParagraphStyle("PlayerMuted", parent=base["BodyText"], fontName="Helvetica", fontSize=8.5,
                                leading=11.5, textColor=MUTED, spaceAfter=5),
        "score": ParagraphStyle("PlayerScore", fontName="Helvetica-Bold", fontSize=36, leading=42,
                                textColor=NAVY, spaceAfter=8),
        "right": ParagraphStyle("ScoreRight", fontName="Helvetica-Bold", fontSize=14, leading=18,
                                alignment=TA_RIGHT, textColor=NAVY),
    }
    para = lambda text, style="body": Paragraph(escape(str(text)), styles[style])
    story = []
    strokes = result.get("strokes", [])
    stroke_type = str(result.get("stroke_type", "stroke")).capitalize()
    for index, stroke in enumerate(strokes):
        if index:
            story.append(PageBreak())
        story.append(para(f"Your {stroke_type.lower()}", "title"))
        recording = result.get("recording_name") or result.get("clip", "")
        info = [str(recording), f"{str(result.get('hand', 'right')).capitalize()}-handed", f"Swing {index + 1} of {len(strokes)}"]
        if date := _date_label(result.get("analysed_at")):
            info.append(date)
        story.append(para(" | ".join(info), "muted"))
        story.append(para(f"{display_score(stroke['score'])} / 100", "score"))
        aspects = stroke.get("aspect_scores", [])
        if aspects:
            cells = [[para(a["label"]), para(f"{display_score(a['score'])} / 100", "right")] for a in aspects]
            table = Table(cells, colWidths=[doc.width - 100, 100], hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), PALE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LINEBELOW", (0, 0), (-1, -2), .7, colors.white),
            ]))
            story += [table, Spacer(1, 10)]
        story.append(para("Biggest differences from the pros", "heading"))
        if not stroke.get("feedback"):
            story.append(para("No major differences stood out in this clip."))
        for number, finding in enumerate(stroke.get("feedback", []), 1):
            block = [para(f"{number}. {finding.get('title', 'Focus for your next stroke')}", "heading"),
                     para(finding.get("observation") or finding.get("text", ""))]
            if finding.get("suggestion"):
                block.append(para(f"Try this: {finding['suggestion']}"))
            if finding.get("practice"):
                block.append(para(f"Practice: {finding['practice']}", "muted"))
            story.append(KeepTogether(block))
        story.append(para(f"Pose confidence: {display_score(float(stroke.get('confidence', 0)) * 100)}%", "muted"))
        for warning in result.get("warnings", []):
            story.append(para(warning, "muted"))

        comparison = stroke.get("comparison", {})
        curves = comparison.get("curves", [])
        if curves:
            story += [PageBreak(), para(f"Swing {index + 1}: movement comparisons", "title")]
            # The same top findings shown on screen, followed by available low-scoring features.
            by_name = {c["feature"]: c for c in curves}
            order = list(dict.fromkeys([f["feature"] for f in stroke.get("feedback", [])]
                                     + [c["feature"] for c in sorted(curves, key=lambda c: c["score"])]))
            story.append(para("Blue: you   |   Green: pro players   |   Shaded: typical pro range", "muted"))
            for name in [f for f in order if f in by_name][:3]:
                story += [curve_drawing(by_name[name], comparison, doc.width), Spacer(1, 6)]
            story.append(para("Scores", "heading"))
            rows = [[para(FEATURE_LABELS.get(name, name), "muted"), para(f"{display_score(value * 100)} / 100", "muted")]
                    for name, value in stroke.get("feature_scores", {}).items()]
            if rows:
                detail = Table(rows, colWidths=[doc.width - 85, 85], hAlign="LEFT")
                detail.setStyle(TableStyle([
                    ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 1),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                ]))
                story.append(detail)

    def footer(canvas, document):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#dce3ec"))
        canvas.line(42, 28, A4[0] - 42, 28)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(42, 17, "Padel stroke check")
        canvas.drawRightString(A4[0] - 42, 17, str(document.page))
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return output
