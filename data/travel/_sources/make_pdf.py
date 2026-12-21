# -*- coding: utf-8 -*-
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "pylib"))

from lxml import html as lhtml
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, ListFlowable, ListItem
from reportlab.lib.enums import TA_CENTER

SRC = BASE / "三亚亲子游景点清单.html"
OUT = BASE.parent / "docs" / "景点-三亚亲子游景点清单.pdf"

pdfmetrics.registerFont(TTFont("SimHei", "C:/Windows/Fonts/simhei.ttf"))

def style(name, **kw):
    base = dict(fontName="SimHei", fontSize=10.5, leading=17, wordWrap="CJK",
                textColor=colors.HexColor("#222222"), spaceAfter=3)
    base.update(kw)
    return ParagraphStyle(name, **base)

s_h1 = style("h1", fontSize=18, leading=26, alignment=TA_CENTER, spaceAfter=10)
s_h2 = style("h2", fontSize=13, leading=20, spaceBefore=8, spaceAfter=4,
             textColor=colors.HexColor("#2f7d6d"))
s_body = style("body")
s_li = style("li", spaceAfter=2)
s_note = style("note", fontSize=9, leading=14, textColor=colors.HexColor("#555555"))

doc = SimpleDocTemplate(str(OUT), pagesize=A4,
                        leftMargin=16 * mm, rightMargin=16 * mm,
                        topMargin=18 * mm, bottomMargin=18 * mm,
                        title="景点-三亚亲子游景点清单", author="旅游知识库演示资料")

tree = lhtml.parse(str(SRC))
body = tree.find("body")
story = []

def add_para(el, st):
    text = (el.text_content() or "").strip()
    if text:
        story.append(Paragraph(text, st))

for el in body:
    tag = el.tag.lower()
    if tag == "h1":
        add_para(el, s_h1)
    elif tag == "h2":
        add_para(el, s_h2)
    elif tag == "p":
        cls = el.get("class") or ""
        add_para(el, s_note if "note" in cls else s_body)
    elif tag in ("ol", "ul"):
        items = []
        for li in el.findall("li"):
            items.append(ListItem(Paragraph((li.text_content() or "").strip(), s_li), leftIndent=4))
        bullet = "1" if tag == "ol" else "bullet"
        story.append(ListFlowable(items, bulletType=bullet, leftIndent=14, bulletFontName="SimHei",
                                  bulletFontSize=10.5, spaceAfter=4))

doc.build(story)
print("PDF OK:", OUT, OUT.stat().st_size, "bytes")
