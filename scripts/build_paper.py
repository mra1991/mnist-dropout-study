"""Typeset the editable project manuscript and its evidence figures as a PDF."""

import argparse
from pathlib import Path
import re
from xml.sax.saxutils import escape, quoteattr

from matplotlib import get_data_path
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image as PdfImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle


TITLE = "Dropout Rate and Training Duration in MNIST Digit Classification"
AUTHOR = "Mohammadreza Abolhassani"
INK = colors.HexColor("#172c3a")
TEAL = colors.HexColor("#006f66")
MUTED = colors.HexColor("#496071")
WASH = colors.HexColor("#eef5f3")
RULE = colors.HexColor("#d4e5e3")
FIGURE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")


def typography():
    """Register embedded fonts and define the document's reading hierarchy."""
    folder = Path(get_data_path()) / "fonts" / "ttf"
    for name, filename in (
        ("Serif", "DejaVuSerif.ttf"), ("SerifBold", "DejaVuSerif-Bold.ttf"),
        ("Sans", "DejaVuSans.ttf"), ("SansBold", "DejaVuSans-Bold.ttf"),
    ):
        pdfmetrics.registerFont(TTFont(name, str(folder / filename)))
    pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="SerifBold",
                                  italic="Serif", boldItalic="SerifBold")
    return {
        "title": ParagraphStyle("Title", fontName="SerifBold", fontSize=30, leading=36,
                                textColor=INK, spaceAfter=14),
        "heading": ParagraphStyle("Heading", fontName="SerifBold", fontSize=24, leading=29,
                                  textColor=INK, spaceBefore=13, spaceAfter=11, keepWithNext=True),
        "subheading": ParagraphStyle("Subheading", fontName="SansBold", fontSize=12, leading=15,
                                     textColor=TEAL, spaceBefore=9, spaceAfter=5, keepWithNext=True),
        "body": ParagraphStyle("Body", fontName="Serif", fontSize=10.5, leading=15.8,
                               textColor=INK, spaceAfter=9),
        "author": ParagraphStyle("Author", fontName="SansBold", fontSize=12, leading=17,
                                 textColor=INK, spaceAfter=3),
        "label": ParagraphStyle("Label", fontName="Sans", fontSize=10, leading=14,
                                textColor=TEAL, spaceAfter=10),
        "caption": ParagraphStyle("Caption", fontName="Sans", fontSize=8.8, leading=12.8,
                                  textColor=MUTED, spaceAfter=10),
        "reference": ParagraphStyle("Reference", fontName="Serif", fontSize=9.2, leading=13.4,
                                    textColor=INK, spaceAfter=7),
    }


def rich_text(text):
    """Render bold Markdown and clickable HTTP citations as ReportLab paragraphs."""
    # ReportLab paragraph markup needs escaping before applying controlled formatting.
    result = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(text))
    return LINK.sub(lambda match: f'<link color="#006f66" href={quoteattr(match[2])}>'
                                  f'{match[1]}</link>', result)


def scientific_table(lines):
    """Keep column widths fixed so the result and method tables fit the page."""
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    # The second Markdown line specifies alignment and has no printed cells.
    records = [rows[0], *rows[2:]]
    widths = {
        3: (121, 183, 182),
        4: (92, 169, 73, 152),
        6: (97, 51, 93, 93, 76, 76),
    }[len(records[0])]
    table = Table(records, colWidths=widths, repeatRows=1, hAlign="LEFT", spaceAfter=11)
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "SansBold"),
        ("FONTNAME", (0, 1), (-1, -1), "Sans"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.4),
        ("TEXTCOLOR", (0, 0), (-1, -1), INK),
        ("BACKGROUND", (0, 0), (-1, 0), WASH),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, WASH]),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, TEAL),
        ("TOPPADDING", (0, 0), (-1, -1), 5.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
    ]))
    return table


def scientific_figure(source, filename):
    """Scale the corresponding generated PNG proportionally within the text frame."""
    path = (source.parent / filename).resolve()
    with Image.open(path) as image:
        width, height = image.size
    factor = min(486 / width, 234 / height)
    figure = PdfImage(str(path), width * factor, height * factor, hAlign="CENTER")
    figure.spaceAfter = 5
    return figure


def flowables(source):
    """Translate Markdown paragraphs, tables, images and page-break comments."""
    styles = typography()
    items = []
    for block in source.read_text(encoding="utf-8").strip().split("\n\n"):
        block = block.strip()
        if block == "<!-- pagebreak -->":
            items.append(PageBreak())
        elif block.startswith("|"):
            items.append(scientific_table(block.splitlines()))
        elif match := FIGURE.fullmatch(block):
            items.append(scientific_figure(source, match[2]))
        else:
            # The Markdown remains readable independently of the PDF layout.
            style = "body"
            for marker, heading in (("### ", "subheading"), ("## ", "heading"), ("# ", "title")):
                if block.startswith(marker):
                    block, style = block[len(marker):], heading
                    break
            if AUTHOR in block and block.startswith("**"):
                style = "author"
                block = AUTHOR
            elif block == "Project paper":
                style = "label"
            elif block.startswith("**Figure "):
                style = "caption"
            elif re.match(r"^\[\d+\] ", block):
                style = "reference"
            items.append(Paragraph(rich_text(block), styles[style]))
    return items


def folio(canvas, document):
    """Add a running paper title and a page number outside the reading frame."""
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.line(52, 38, 560, 38)
    canvas.setFillColor(MUTED)
    canvas.setFont("Sans", 8)
    canvas.drawString(52, 24, "DROPOUT RATE AND TRAINING DURATION IN MNIST")
    canvas.drawRightString(560, 24, str(document.page))
    canvas.restoreState()


def main():
    """Build the publication from the Markdown source and generated figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("paper/manuscript.md"))
    parser.add_argument("--output", type=Path, default=Path("docs/paper.pdf"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(args.output), pagesize=(612, 792), leftMargin=55, rightMargin=55,
        topMargin=43, bottomMargin=53, title=TITLE, author=AUTHOR,
        subject="A matched-seed investigation of dropout and checkpoint horizons on MNIST",
        keywords="MNIST, dropout, validation, neural networks, reproducibility",
    )
    document.build(flowables(args.source), onFirstPage=folio, onLaterPages=folio)


if __name__ == "__main__":
    main()
