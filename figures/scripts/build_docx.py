#!/usr/bin/env python3
"""Build school-formatted PatchCore_Thesis_V5.2_Review.docx from finalized Markdown.

Reuses baseline DOCX styles, cover page, school logo, originality statement, 3 section
definitions, native display OMML formulas (原生公式片段.xml), and math_inline.py parser.
Never touches baseline files.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from lxml import etree
from PIL import Image
from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

EXP2 = Path("/home/k/projects/exeriment/exeriment2")
OUT = EXP2 / "thesis-v2-3090-20261129"
V52_DIR = EXP2 / "thesis-v5.2-author-review"
BASE_DOCX = EXP2 / "thesis-v5.2-targeted-polish-20261126/01_毕业论文V5.2_定向精修审阅候选.docx"
MD_PATH = OUT / "PatchCore_Thesis_V2.md"
DOCX_PATH = OUT / "PatchCore_Thesis_V2.docx"

assert hashlib.sha256(BASE_DOCX.read_bytes()).hexdigest() == "6326e0ad50cce833ffe8421ac77abeb2c4be7b4c95dceba13dbb073cf55a6860"

CFG = json.loads((V52_DIR / "config/school-format.json").read_text(encoding="utf-8"))
formula_root = etree.parse(str(V52_DIR / "evidence/原生公式片段.xml"))
maths = {int(e.get("index")): e[0] for e in formula_root.getroot()}
exec((V52_DIR / "scripts/math_inline.py").read_text(encoding="utf-8"), globals())

md_text = MD_PATH.read_text(encoding="utf-8")
md_lines = md_text.splitlines()


def display_heading(t: str) -> str:
    t = re.sub(r"^第([1-7])章", r"第 \1 章", t)
    t = re.sub(r"^附录([ABC])", r"附录 \1", t)
    return t


# Split Markdown into front-matter (Chinese Abstract + English Abstract) and Body (Chapter 1 -> Acknowledgement)
ch1_line = next(i for i, ln in enumerate(md_lines) if ln.strip() == "# 第 1 章 绪论")
front_md = "\n".join(md_lines[:ch1_line])
body_lines = md_lines[ch1_line:]

# Extract all Heading 1/2/3 in body for TOC & bookmarks
heads = []
for raw in body_lines:
    s = raw.strip()
    if s.startswith("#"):
        lev = len(s) - len(s.lstrip("#"))
        if lev <= 3:
            heads.append({"level": lev, "title": display_heading(s[lev:].strip())})

toc = [h for h in heads if h["level"] <= 2]
bookids = {h["title"]: (i + 1, f"head_{i + 1}") for i, h in enumerate(toc)}
(OUT / "qa/headings.json").write_text(json.dumps(heads, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def font(run, size=None, bold=None, ea="宋体"):
    run.font.name = "Times New Roman"
    run.font.color.rgb = RGBColor(0, 0, 0)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    pr = run._element.get_or_add_rPr()
    rf = pr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        pr.insert(0, rf)
    for tag, val in [("eastAsia", ea), ("ascii", "Times New Roman"), ("hAnsi", "Times New Roman")]:
        rf.set(qn("w:" + tag), val)
    return run


def field(p, instruction: str, cache: str = "1", size: float = 9):
    for kind, txt in [("begin", None), ("instr", instruction), ("separate", None), ("text", cache), ("end", None)]:
        r = font(p.add_run(), size)
        x = OxmlElement("w:instrText" if kind == "instr" else "w:t" if kind == "text" else "w:fldChar")
        if kind in ("instr", "text"):
            x.text = txt
            x.set(qn("xml:space"), "preserve")
        else:
            x.set(qn("w:fldCharType"), kind)
        r._r.append(x)


def setup_sec(sec, header=False, fmt=None):
    sec.page_width = Cm(CFG["page_cm"][0])
    sec.page_height = Cm(CFG["page_cm"][1])
    sec.top_margin = Cm(CFG["margins_cm"]["top"])
    sec.bottom_margin = Cm(CFG["margins_cm"]["bottom"])
    sec.left_margin = Cm(CFG["margins_cm"]["left"])
    sec.right_margin = Cm(CFG["margins_cm"]["right"])
    sec.header_distance = Cm(CFG["header_cm"])
    sec.footer_distance = Cm(CFG["footer_cm"])
    sec.gutter = Cm(0)
    sec.header.is_linked_to_previous = False
    sec.footer.is_linked_to_previous = False
    p = sec.header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if header:
        font(p.add_run("河南工学院本科毕业设计（论文）"), 9)
        pb = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "4")
        bottom.set(qn("w:color"), "000000")
        pb.append(bottom)
        p._p.get_or_add_pPr().append(pb)
    if fmt:
        pg = sec._sectPr.find(qn("w:pgNumType"))
        if pg is None:
            pg = OxmlElement("w:pgNumType")
            sec._sectPr.append(pg)
        pg.set(qn("w:fmt"), fmt)
        pg.set(qn("w:start"), "1")
        p = sec.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        field(p, " PAGE ", "1")


def inline(p, text: str, size=12, bold=False, ea="宋体", refs=True):
    tokens = re.split(r"(\$[^$]+\$|\*\*[^*]+\*\*|`[^`]+`|\[\d+(?:[，,–-]\d+)*\])", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("$") and tok.endswith("$"):
            p._p.append(_me("oMath", *_MathParser(tok[1:-1]).seq()))
        elif tok.startswith("**"):
            font(p.add_run(tok[2:-2]), size, True, ea)
        elif tok.startswith("`"):
            font(p.add_run(tok[1:-1]), size, bold, ea)
        else:
            r = font(p.add_run(tok), size, bold, ea)
            if refs and re.fullmatch(r"\[\d+(?:[，,–-]\d+)*\]", tok):
                r.font.superscript = True


doc = Document()
setup_sec(doc.sections[0])
for name in ["Normal", "Body Text", "Caption"]:
    s = doc.styles[name]
    s.font.name = "Times New Roman"
    s.font.size = Pt(12 if name != "Caption" else 10.5)
    s._element.get_or_add_rPr().append(OxmlElement("w:rFonts"))
    rf = s._element.rPr.find(qn("w:rFonts"))
    rf.set(qn("w:eastAsia"), "宋体")
    rf.set(qn("w:ascii"), "Times New Roman")
    rf.set(qn("w:hAnsi"), "Times New Roman")
    s.paragraph_format.line_spacing = Pt(22)
    s.paragraph_format.space_after = Pt(0)
for i in range(1, 4):
    s = doc.styles["Heading " + str(i)]
    s.font.color.rgb = RGBColor(0, 0, 0)
    s.paragraph_format.space_before = Pt(17 if i == 1 else 13)
    s.paragraph_format.space_after = Pt(17 if i == 1 else 13)
    s.paragraph_format.keep_with_next = True
    s.paragraph_format.line_spacing = Pt(22)
    s.font.name = "Times New Roman"
    s.font.size = Pt({1: 16, 2: 15, 3: 14}[i])
    s._element.get_or_add_rPr().find(qn("w:rFonts")).set(qn("w:eastAsia"), "黑体")


def para(text="", style=None, size=12, indent=True):
    p = doc.add_paragraph(style=style)
    p.paragraph_format.first_line_indent = Pt(24 if indent else 0)
    p.paragraph_format.line_spacing = Pt(CFG["body_line_pt"])
    p.paragraph_format.space_after = Pt(0)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.widow_control = True
    if indent:
        ind = p._p.get_or_add_pPr().find(qn("w:ind"))
        ind.set(qn("w:firstLineChars"), "200")
    inline(p, text, size=size, refs=not text.startswith("["))
    return p


def heading(text: str, level: int = 1, bookmark: bool = True):
    text = display_heading(text)
    p = doc.add_paragraph(style="Heading " + str(level))
    p.paragraph_format.first_line_indent = Pt(0)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if level == 1 else WD_ALIGN_PARAGRAPH.LEFT
    inline(p, text, size={1: 16, 2: 15, 3: 14}[level], bold=True, ea="黑体", refs=False)
    if bookmark and text in bookids:
        id_, name = bookids[text]
        s = OxmlElement("w:bookmarkStart")
        s.set(qn("w:id"), str(id_))
        s.set(qn("w:name"), name)
        e = OxmlElement("w:bookmarkEnd")
        e.set(qn("w:id"), str(id_))
        p._p.insert(1, s)
        p._p.append(e)
    return p


def cover_line(text, size=14, bold=False, ea="宋体", height=29, after=0, before=0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.line_spacing = Pt(height)
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    font(p.add_run(text), size, bold, ea)
    return p


# 1. Cover & Originality Statement (identical to school baseline)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.line_spacing = 1
p.paragraph_format.space_before = Pt(27)
p.paragraph_format.space_after = Pt(29)
p.add_run().add_picture(str(V52_DIR / "assets/school-logo.jpg"), width=Cm(8.88))
cover_line("毕 业 设 计（论 文）", 24, False, height=32, after=38)
p = cover_line(CFG["title_cn"], 22, True, "黑体", height=28, after=8)
p.style = doc.styles["Title"]
cover_line(CFG["title_en"], 18, True, height=22, after=18)
for label, value in CFG["author_fields"].items():
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.line_spacing = Pt(29)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.left_indent = Cm(2.6)
    font(p.add_run(label.ljust(8, "　") + "："), 14)
    r = font(p.add_run(value if value else "________________________"), 14)
    r.underline = bool(value)
cover_line("年    月    日", 14, height=22, before=27)
doc.add_page_break()

p = heading("毕业设计（论文）原创性声明和使用授权说明", level=1, bookmark=False)
p.paragraph_format.space_before = Pt(17)
p.paragraph_format.space_after = Pt(20)


def statement_heading(t, before=0):
    return cover_line(t, 16, True, "黑体", height=22, before=before, after=10)


def statement_body(t):
    p = para(t, size=14)
    p.paragraph_format.line_spacing = Pt(27)
    p.paragraph_format.first_line_indent = Pt(28)
    p._p.get_or_add_pPr().find(qn("w:ind")).set(qn("w:firstLineChars"), "200")
    p.paragraph_format.space_after = Pt(12)


statement_heading("原创性声明")
statement_body(
    "本人郑重承诺：所呈交的毕业设计（论文），是我个人在指导教师的指导下进行的研究工作及取得的成果。"
    "尽我所知，除文中特别加以标注和致谢的地方外，不包含其他人或组织已经发表或公布过的研究成果，"
    "也不包含我为获得河南工学院及其它教育机构的学位或学历而使用过的材料。对本研究提供过帮助和做出过贡献的个人或集体，"
    "均已在文中作了明确的说明并表示了谢意。"
)
cover_line("作 者 签 名：____________    日 期：__________", 14, height=27)
cover_line("指导教师签名：____________    日 期：__________", 14, height=27)
statement_heading("使用授权说明", before=25)
statement_body(
    "本人完全了解河南工学院关于收集、保存、使用毕业设计（论文）的规定，即：按照学校要求提交毕业设计（论文）的印刷本和电子版本；"
    "学校有权保存毕业设计（论文）的印刷本和电子版，并提供目录检索与阅览服务；学校可以采用影印、缩印、数字化或其它复制手段保存论文；"
    "在不以营利为目的前提下，学校可以公布论文的部分或全部内容。"
)
cover_line("作者签名：____________    日 期：__________", 14, height=27)

# 2. Chinese Abstract, English Abstract & TOC (Roman numerals)
setup_sec(doc.add_section(WD_SECTION_START.NEW_PAGE), fmt="upperRoman")
zh_abs, en_abs = front_md.split("# Abstract", 1)
for ai, at in enumerate([zh_abs, en_abs]):
    if ai:
        doc.add_page_break()
    title = CFG["title_cn"] if ai == 0 else CFG["title_en"]
    p = heading(title, level=1, bookmark=False)
    p.paragraph_format.space_before = Pt(17)
    chunks = [s.strip() for s in re.split(r"\n\s*\n", at) if s.strip() and not s.startswith("#")]
    for ci, s in enumerate(chunks):
        label = None
        if ci == 0:
            label = "摘要：" if ai == 0 else "Abstract: "
        if s.startswith("**关键词") or s.startswith("**Keywords") or s.startswith("**Key words"):
            label = "关键词：" if ai == 0 else "Key words: "
            s = re.sub(r"^\*\*[^*]+\*\*\s*", "", s)
        p = para("", indent=(ci > 0 and label is None))
        if label:
            font(p.add_run(label), 12, True, "黑体" if ai == 0 else "宋体")
        inline(p, s, refs=False)
        if label and ("关键词" in label or "Key words" in label):
            p.paragraph_format.space_before = Pt(22)

doc.add_page_break()
heading("目录", level=1, bookmark=False)
for h in toc:
    t = h["title"]
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = Pt(20)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.left_indent = Pt(24 if h["level"] == 2 else 0)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(16), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
    inline(p, t, 12, bold=(h["level"] == 1), ea=("黑体" if h["level"] == 1 else "宋体"), refs=False)
    p.add_run("\t")
    field(p, " PAGEREF " + bookids[t][1] + " \\h ", "1", 12)


# 3. Tailored three-line table widths summing strictly to 16.0 cm for all 13 tables in refined thesis
CUSTOM_WIDTHS = {
    "表2.1": [2.8, 3.3, 3.3, 3.3, 3.3],
    "表3.1": [3.0, 4.6, 8.4],
    "表3.2": [3.2, 4.3, 4.3, 4.2],
    "表3.3": [2.4, 2.35, 2.35, 2.25, 2.25, 2.2, 2.2],
    "表3.4": [2.4, 2.35, 2.35, 2.25, 2.25, 2.2, 2.2],
    "表4.1": [3.4, 4.4, 4.4, 3.8],
    "表4.2": [1.8, 3.1, 2.3, 2.1, 2.1, 2.3, 2.3],
    "表5.1": [1.2, 1.8, 8.6, 4.4],
    "表5.2": [5.0, 3.8, 3.8, 3.4],
    "表5.3": [3.4, 2.6, 10.0],
    "表6.1": [3.2, 6.2, 6.6],
    "表6.2": [2.0, 4.2, 3.0, 3.4, 3.4],
    "表6.3": [9.4, 6.6],
    "表6.4": [2.4, 1.6, 2.8, 2.6, 3.2, 3.4],
    "表6.5": [2.2, 3.0, 2.4, 2.9, 2.6, 2.9],
    "表6.6": [4.6, 3.0, 3.0, 2.8, 2.6],
    "表6.7": [2.3, 1.2, 2.0, 2.0, 2.0, 2.2, 1.6, 2.7],
    "表6.8": [1.0, 3.2, 3.0, 2.8, 3.0, 3.0],
    "表6.9": [3.6, 2.0, 1.9, 2.0, 2.0, 2.3, 2.2],
    "表6.10": [2.0, 2.4, 2.0, 1.9, 2.1, 1.9, 3.7],
    "表A1": [3.6, 2.6, 3.9, 5.9],
    "表B1": [4.6, 11.4],
    "表C1": [1.4, 3.4, 1.9, 1.9, 2.3, 1.7, 3.4],
    "表C2": [1.9, 1.0, 2.5, 2.8, 2.2, 1.9, 3.7],
}

CENTER_TABLES = {"表2.1", "表3.2", "表3.3", "表3.4", "表4.1", "表4.2", "表6.2", "表6.4", "表6.5", "表6.6", "表6.7", "表6.8", "表6.9", "表6.10", "表C1", "表C2"}

# Figure width & max-height table (preserving exact baseline dimensions + clean single-page fit for Fig 5.4)
FIG_SPECS = {
    "fig2.1_fig2_1_data_examples.png": (16.0, 17.0),
    "fig3.1_reflow.png": (15.0, 17.0),
    "fig3.2_reflow.png": (16.0, 17.0),
    "fig3.3_screw_spatial_competition.png": (15.0, 17.0),
    "fig4.1_02-01_patchcore_scientific.png": (16.0, 17.0),
    "fig4.2_04-02_crop_geometry.png": (14.0, 17.0),
    "fig4.3_fig4_3_normal_bank.png": (16.0, 17.0),
    "fig5.1_fig5_1_architecture.png": (16.0, 17.0),
    "fig5.2_fig5_2_detection_workflow.png": (16.0, 17.0),
    "fig5.4_fig5_4_current_defect.png": (15.0, 17.0),
    "fig5_4_history_management.png": (15.0, 15.5),
    "fig6_1_fullshot_localization.png": (16.0, 17.0),
    "fig4.4_abc_geometry.png": (16.0, 17.0),
    "fig6_2_fov_coverage.png": (16.0, 17.0),
    "fig6_4_case_grid_glue.png": (16.0, 17.0),
    "fig6_5_case_screw_scratch.png": (16.0, 17.0),
    "figC1_capacity.png": (16.0, 17.0),
    "figC2_fiveclass_ac.png": (16.0, 17.0),
    "figC3_case_cable_normal.png": (16.0, 17.0),
}


def add_three_line_table(rows: list[list[str]], caption: str):
    n = len(rows[0])
    tb = doc.add_table(rows=0, cols=n)
    tb.alignment = WD_TABLE_ALIGNMENT.CENTER
    tb.autofit = False
    m_cap = re.match(r"^(表(?:[0-9]+\.[0-9]+|[ABC][0-9]+))", caption)
    tab_id = m_cap.group(1) if m_cap else ""
    widths = CUSTOM_WIDTHS.get(tab_id, [16.0 / n] * n)
    assert abs(sum(widths) - 16.0) < 1e-6, f"Widths for {tab_id} do not sum to 16.0: {widths}"
    for c, w in zip(tb.columns, widths):
        c.width = Cm(w)
    props = tb._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ["top", "bottom", "left", "right", "insideH", "insideV"]:
        el = OxmlElement("w:" + edge)
        el.set(qn("w:val"), "single" if edge in ("top", "bottom") else "nil")
        el.set(qn("w:sz"), "10")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    props.append(borders)

    for ri, row in enumerate(rows):
        cells = tb.add_row().cells
        trpr = cells[0]._tc.getparent().get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
        if ri == 0:
            trpr.append(OxmlElement("w:tblHeader"))
        for ci, (cell, txt, w) in enumerate(zip(cells, row, widths)):
            cell.width = Cm(w)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tcpr = cell._tc.get_or_add_tcPr()
            mar = OxmlElement("w:tcMar")
            for side in ["top", "bottom", "left", "right"]:
                e = OxmlElement("w:" + side)
                e.set(qn("w:w"), "70")
                e.set(qn("w:type"), "dxa")
                mar.append(e)
            tcpr.append(mar)
            if ri == 0:
                bd = OxmlElement("w:tcBorders")
                e = OxmlElement("w:bottom")
                e.set(qn("w:val"), "single")
                e.set(qn("w:sz"), "6")
                bd.append(e)
                tcpr.append(bd)
            p = cell.paragraphs[0]
            p.paragraph_format.first_line_indent = Pt(0)
            p.paragraph_format.line_spacing = Pt(16)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.keep_together = True
            if len(rows) <= 11:
                p.paragraph_format.keep_with_next = ri < len(rows) - 1
            if tab_id in CENTER_TABLES:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            elif tab_id == "表6.3":
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (ri == 0 or ci == 1) else WD_ALIGN_PARAGRAPH.LEFT
            elif tab_id == "表6.1":
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (ri == 0 or ci == 0) else WD_ALIGN_PARAGRAPH.LEFT
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ri == 0 else WD_ALIGN_PARAGRAPH.LEFT
            if tab_id == "表3.2" and " / " in txt:
                txt = txt.replace(" / ", "\n")
            if tab_id == "表3.1":
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (ri == 0 or ci <= 1) else WD_ALIGN_PARAGRAPH.LEFT
            if tab_id in ("表3.3", "表3.4"):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (ri == 0 or ci >= 1) else WD_ALIGN_PARAGRAPH.LEFT
            if tab_id == "表5.2" and ci == 0 and "/image/" in txt:
                txt = txt.replace("/image/", "/\nimage/")
            if tab_id in ("表6.7", "表6.9") and txt.strip() == "FPR@TPR=1.0":
                txt = "FPR@TPR\n=1.0"
            inline(p, txt, 10.5, bold=(ri == 0), refs=False)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = Pt(22)
    font(p.add_run(""), 12)


def add_equation(raw: str):
    tag = re.search(r"\\tag\{([^}]+)\}", raw).group(1)
    mapping = {"2-1": [1], "2-2": [2], "2-3": [3, 4], "4-1": [6], "4-2": [0], "4-3": [7], "4-4": [8]}
    for ni, idx in enumerate(mapping[tag]):
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.keep_together = True
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(8), WD_TAB_ALIGNMENT.CENTER)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(16), WD_TAB_ALIGNMENT.RIGHT)
        p.add_run("\t")
        om = copy.deepcopy(maths[idx])
        p._p.append(om)
        if ni == len(mapping[tag]) - 1:
            font(p.add_run("\t(" + tag + ")"), 12)


# 4. Main Body (Chapter 1 -> References -> Appendices -> Blank Acknowledgement)
setup_sec(doc.add_section(WD_SECTION_START.NEW_PAGE), header=True, fmt="decimal")
current_h1 = ""
caption = ""
first_chapter = True
expect_fig_caption = False
last_fig_caption_p = None
last_tbl_after_p = None

i = 0
while i < len(body_lines):
    line = body_lines[i].strip()
    i += 1
    if line == "<!-- pagebreak -->":
        doc.add_page_break()
        continue
    if not line or line.startswith("<!--"):
        continue

    if line.startswith("#"):
        expect_fig_caption = False
        last_fig_caption_p = None
        lev = len(line) - len(line.lstrip("#"))
        txt = line[lev:].strip()
        newpage = False
        if lev == 1:
            current_h1 = display_heading(txt)
            newpage = not first_chapter
            first_chapter = False
        hp = heading(txt, lev, bookmark=True)
        if lev == 1 and newpage:
            hp.paragraph_format.page_break_before = True
        continue

    if line == "$$":
        expect_fig_caption = False
        last_fig_caption_p = None
        raw = []
        while i < len(body_lines) and body_lines[i].strip() != "$$":
            raw.append(body_lines[i])
            i += 1
        i += 1
        add_equation("\n".join(raw))
        continue

    if line.startswith("|"):
        expect_fig_caption = False
        last_fig_caption_p = None
        rows = []
        while True:
            cells = [x.strip() for x in line.strip("|").split("|")]
            if not all(re.fullmatch(r":?-+:?", v or "x") for v in cells):
                rows.append(cells)
            if i >= len(body_lines) or not body_lines[i].strip().startswith("|"):
                break
            line = body_lines[i].strip()
            i += 1
        add_three_line_table(rows, caption)
        continue

    m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", line)
    if m_img:
        rel_path = m_img.group(2)
        path = OUT / rel_path
        if not path.is_file():
            raise FileNotFoundError(path)
        im = Image.open(path)
        w, h = im.size
        maxw, maxh = FIG_SPECS.get(path.name, (16.0, 17.0))
        width = min(maxw, maxh * w / h)
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent = Cm((16.0 - width) / 2.0)
        p.paragraph_format.right_indent = Pt(0)
        p._p.get_or_add_pPr().find(qn("w:ind")).set(qn("w:firstLineChars"), "0")
        picrun = font(p.add_run(), 12)
        picrun.add_picture(str(path), width=Cm(width))
        for node in p._p.xpath(".//wp:docPr"):
            node.set("descr", m_img.group(1))
            node.set("title", rel_path)
        expect_fig_caption = True
        continue

    next_nonempty = next((body_lines[k].strip() for k in range(i, len(body_lines)) if body_lines[k].strip()), "")
    is_fig_cap = expect_fig_caption and bool(re.match(r"^图(?:[0-9]+\.[0-9]+|[ABC][0-9]+)\s", line))
    is_tbl_cap = bool(re.match(r"^表(?:[0-9]+\.[0-9]+|[ABC][0-9]+)\s", line)) and next_nonempty.startswith("|")
    expect_fig_caption = False

    if is_fig_cap or is_tbl_cap:
        p = para(line, indent=False, size=10.5)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        has_fig_note = is_fig_cap and next_nonempty.startswith("注：")
        p.paragraph_format.space_after = Pt(3 if has_fig_note else (22 if is_fig_cap else 6))
        if is_tbl_cap or has_fig_note:
            p.paragraph_format.keep_with_next = True
        if is_tbl_cap:
            caption = line
        last_fig_caption_p = p if is_fig_cap else None
        continue

    if line.startswith("注："):
        note = para(line, size=10.5, indent=False)
        note.paragraph_format.line_spacing = Pt(16)
        note.paragraph_format.space_after = Pt(22 if last_fig_caption_p is not None else 12)
        note.paragraph_format.keep_together = True
        last_fig_caption_p = None
        continue

    last_fig_caption_p = None
    if current_h1 == "参考文献" and re.match(r"^\[\d+\]\s+", line):
        # Insert soft line break before long URL / DOI if needed so justified lines never get wide word gaps
        ref_line = line
        if " https://" in ref_line:
            ref_line = ref_line.replace(" https://", "\nhttps://")
        elif " DOI: " in ref_line and (ref_line.startswith("[2] ") or ref_line.startswith("[4] ") or ref_line.startswith("[10] ")):
            ref_line = ref_line.replace(" DOI: ", "\nDOI: ")
        p = para(ref_line, indent=False, size=12)
        p.paragraph_format.first_line_indent = Pt(-24)
        p.paragraph_format.left_indent = Pt(24)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        ind = p._p.get_or_add_pPr().find(qn("w:ind"))
        ind.attrib.pop(qn("w:firstLineChars"), None)
        ind.set(qn("w:hangingChars"), "200")
        continue

    para(line)

# Footer & document-wide compatibility settings matching school baseline
st = doc.styles["Footer"]
st.font.name = "Times New Roman"
st.font.size = Pt(9)
st._element.get_or_add_rPr().find(qn("w:rFonts")).set(qn("w:eastAsia"), "宋体")

for sec in doc.sections:
    grid = sec._sectPr.find(qn("w:docGrid"))
    if grid is not None:
        sec._sectPr.remove(grid)
for el in doc.styles.element.xpath(".//w:pBdr"):
    el.getparent().remove(el)
for el in doc.element.xpath(".//w:pBdr"):
    if el.getparent().getparent().tag == qn("w:p"):
        el.getparent().remove(el)

settings = doc.settings.element
compat_wrap = settings.find(qn("w:compat"))
if compat_wrap is None:
    compat_wrap = OxmlElement("w:compat")
    settings.append(compat_wrap)
compat_wrap.append(OxmlElement("w:doNotExpandShiftReturn"))
up = OxmlElement("w:updateFields")
up.set(qn("w:val"), "true")
settings.append(up)
settings.append(OxmlElement("w:doNotUseHTMLParagraphAutoSpacing"))

doc.core_properties.title = CFG["title_cn"]
doc.core_properties.author = ""
doc.core_properties.last_modified_by = ""
doc.core_properties.subject = ""
for shape in doc.inline_shapes:
    for side in ["distL", "distR", "distT", "distB"]:
        shape._inline.set(side, "0")

doc.save(str(DOCX_PATH))
print(
    json.dumps(
        {
            "docx": str(DOCX_PATH),
            "sections": len(doc.sections),
            "headings": len(heads),
            "toc_entries": len(toc),
            "tables": len(doc.tables),
            "inline_shapes": len(doc.inline_shapes),
        },
        ensure_ascii=False,
    )
)
