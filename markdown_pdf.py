from __future__ import annotations

from html import escape
from io import BytesIO
from pathlib import Path
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, StyleSheet1, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


FONT_NAME = "DejaVuSans"
MONO_FONT_NAME = "DejaVuSansMono"
CODE_FENCE = "```"


def _register_font_if_needed(font_name: str, font_path: Path) -> None:
    if font_name not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(font_name, str(font_path)))


def register_fonts() -> None:
    fonts_dir = Path(__file__).resolve().parent / ".venv" / "lib" / "python3.14" / "site-packages" / "reportlab" / "fonts"
    regular_font = fonts_dir / "Vera.ttf"
    mono_font = fonts_dir / "VeraMono.ttf"
    _register_font_if_needed(FONT_NAME, regular_font)
    _register_font_if_needed(MONO_FONT_NAME, mono_font if mono_font.exists() else regular_font)


def build_styles() -> StyleSheet1:
    register_fonts()
    styles = getSampleStyleSheet()
    styles["Normal"].fontName = FONT_NAME
    styles["Normal"].fontSize = 11
    styles["Normal"].leading = 15
    styles["Title"].fontName = FONT_NAME
    styles["Title"].fontSize = 20
    styles["Title"].leading = 24
    styles["Title"].alignment = TA_CENTER
    styles["Heading1"].fontName = FONT_NAME
    styles["Heading1"].fontSize = 18
    styles["Heading1"].leading = 22
    styles["Heading2"].fontName = FONT_NAME
    styles["Heading2"].fontSize = 15
    styles["Heading2"].leading = 19
    styles["Heading3"].fontName = FONT_NAME
    styles["Heading3"].fontSize = 13
    styles["Heading3"].leading = 17
    styles.add(
        ParagraphStyle(
            name="MdCode",
            parent=styles["Normal"],
            fontName=MONO_FONT_NAME,
            fontSize=9.5,
            leading=12,
            backColor=colors.whitesmoke,
            leftIndent=12,
            rightIndent=12,
            borderPadding=8,
            borderColor=colors.lightgrey,
            borderWidth=0.5,
            borderRadius=3,
            spaceBefore=4,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="MdTableCell",
            parent=styles["Normal"],
            fontSize=9.5,
            leading=12,
        )
    )
    return styles


def _format_inline(text: str) -> str:
    placeholders: dict[str, str] = {}

    def save(fragment: str) -> str:
        key = f"__TOKEN_{len(placeholders)}__"
        placeholders[key] = fragment
        return key

    text = re.sub(
        r"`([^`]+)`",
        lambda m: save(f'<font name="{MONO_FONT_NAME}" backcolor="#f2f2f2">{escape(m.group(1))}</font>'),
        text,
    )
    text = re.sub(r"\*\*([^*]+)\*\*", lambda m: save(f"<b>{escape(m.group(1))}</b>"), text)
    text = re.sub(r"\*([^*]+)\*", lambda m: save(f"<i>{escape(m.group(1))}</i>"), text)

    escaped = escape(text)
    for key, value in placeholders.items():
        escaped = escaped.replace(key, value)
    return escaped.replace("\n", "<br/>")


def _table_rows(lines: list[str]) -> list[list[str]]:
    rows: list[list[str]] = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        rows.append(cells)
    return rows


def _is_table_separator(line: str) -> bool:
    stripped = line.strip().strip("|").replace(":", "").replace("-", "")
    return stripped == ""


def _make_table(lines: list[str], styles: StyleSheet1) -> Table:
    rows = _table_rows(lines)
    if len(rows) >= 2 and _is_table_separator(lines[1]):
        rows = [rows[0]] + rows[2:]

    formatted_rows = [
        [Paragraph(_format_inline(cell), styles["MdTableCell"]) for cell in row]
        for row in rows
    ]
    table = Table(formatted_rows, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.black),
                ("FONTNAME", (0, 0), (-1, -1), FONT_NAME),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f9fbfd")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def markdown_to_story(markdown_text: str, title: str | None = None):
    styles = build_styles()
    story = []
    if title:
        story.append(Paragraph(_format_inline(title), styles["Title"]))
        story.append(Spacer(1, 0.35 * cm))

    lines = markdown_text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if not stripped:
            index += 1
            continue

        if stripped == "---":
            story.append(Spacer(1, 0.15 * cm))
            index += 1
            continue

        if stripped == CODE_FENCE:
            code_lines = []
            index += 1
            while index < len(lines) and lines[index].strip() != CODE_FENCE:
                code_lines.append(lines[index])
                index += 1
            story.append(Preformatted("\n".join(code_lines), styles["MdCode"]))
            story.append(Spacer(1, 0.2 * cm))
            index += 1
            continue

        if stripped == "\\pagebreak":
            story.append(PageBreak())
            index += 1
            continue

        if stripped.startswith("|") and index + 1 < len(lines) and _is_table_separator(lines[index + 1]):
            table_lines = [lines[index], lines[index + 1]]
            index += 2
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index])
                index += 1
            story.append(_make_table(table_lines, styles))
            story.append(Spacer(1, 0.25 * cm))
            continue

        if stripped.startswith(("- ", "* ")):
            items = []
            while index < len(lines) and lines[index].strip().startswith(("- ", "* ")):
                item_text = lines[index].strip()[2:].strip()
                items.append(ListItem(Paragraph(_format_inline(item_text), styles["Normal"])))
                index += 1
            story.append(ListFlowable(items, bulletType="bullet", leftIndent=18))
            story.append(Spacer(1, 0.15 * cm))
            continue

        ordered_match = re.match(r"^\d+\.\s+(.*)$", stripped)
        if ordered_match:
            items = []
            while index < len(lines):
                match = re.match(r"^\d+\.\s+(.*)$", lines[index].strip())
                if not match:
                    break
                items.append(ListItem(Paragraph(_format_inline(match.group(1)), styles["Normal"])))
                index += 1
            story.append(ListFlowable(items, bulletType="1", leftIndent=18))
            story.append(Spacer(1, 0.15 * cm))
            continue

        if stripped.startswith("### "):
            story.append(Paragraph(_format_inline(stripped[4:]), styles["Heading3"]))
            story.append(Spacer(1, 0.12 * cm))
            index += 1
            continue

        if stripped.startswith("## "):
            story.append(Paragraph(_format_inline(stripped[3:]), styles["Heading2"]))
            story.append(Spacer(1, 0.14 * cm))
            index += 1
            continue

        if stripped.startswith("# "):
            story.append(Paragraph(_format_inline(stripped[2:]), styles["Heading1"]))
            story.append(Spacer(1, 0.18 * cm))
            index += 1
            continue

        paragraph_lines = [stripped]
        index += 1
        while index < len(lines):
            candidate = lines[index].strip()
            if not candidate or candidate.startswith(("#", "- ", "* ", "|")) or candidate == CODE_FENCE:
                break
            if re.match(r"^\d+\.\s+", candidate) or candidate == "\\pagebreak":
                break
            paragraph_lines.append(candidate)
            index += 1
        story.append(Paragraph(_format_inline(" ".join(paragraph_lines)), styles["Normal"]))
        story.append(Spacer(1, 0.15 * cm))

    return story


def markdown_to_pdf_bytes(markdown_text: str, title: str | None = None) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        title=title or "Documento Markdown",
    )
    story = markdown_to_story(markdown_text, title=title)
    doc.build(story)
    return buffer.getvalue()
