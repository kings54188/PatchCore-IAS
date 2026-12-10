#!/usr/bin/env python3
"""V2 acceptance gate: markdown / docx / PDF three-way checks per revision spec §5."""
from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from lxml import etree
from pypdf import PdfReader

OUT = Path(__file__).resolve().parents[1]
MD_PATH = OUT / "PatchCore_Thesis_V2.md"
DOCX_PATH = OUT / "PatchCore_Thesis_V2.docx"
PDF_PATH = sys.argv[1] if len(sys.argv) > 1 else OUT / "PatchCore_Thesis_V2.pdf"

md = MD_PATH.read_text(encoding="utf-8")
doc = Document(str(DOCX_PATH))
pdf = PdfReader(str(PDF_PATH))
pages = [p.extract_text() or "" for p in pdf.pages]

checks: list[dict] = []


def check(name, ok, detail=""):
    checks.append({"item": name, "status": "PASS" if ok else "FAIL", "detail": detail})


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


# ---------- 1. forbidden tokens ----------
forbidden = ["阀值", "间值", "Patch Core", "ζ=1.0", "E1-0", "[PENDING_", "[待填", "臂"]
docx_text = "\n".join(p.text for p in doc.paragraphs) + "\n" + "\n".join(
    c.text for t in doc.tables for row in t.rows for c in row.cells
)
pdf_text = "\n".join(pages)
for term in forbidden:
    check(f"禁词清零: {term}", term not in md and term not in docx_text and term not in pdf_text)

# ---------- 2. citation order ----------
nums = [int(x) for x in re.findall(r"\[(\d+)\]", md)]
seen: list[int] = []
for n in nums:
    if n not in seen:
        seen.append(n)
check("引文编号首次出现顺序 1..19", seen == list(range(1, 20)), str(seen))

# ---------- 3. table captions & references ----------
_lines = md.splitlines()
tab_caps = []
for _i, _ln in enumerate(_lines):
    _m = re.match(r"^表((?:[0-9]+\.[0-9]+)|(?:[ABC][0-9]+))\s", _ln.strip())
    if _m:
        _nxt = next((x.strip() for x in _lines[_i + 1:] if x.strip()), "")
        if _nxt.startswith("|"):
            tab_caps.append(_m.group(1))
tab_refs = set(re.findall(r"表((?:[0-9]+\.[0-9]+)|(?:[ABC][0-9]+))", md))
expected_tabs = (
    ["2.1", "3.1", "3.2", "3.3", "3.4", "4.1", "4.2", "5.1", "5.2", "5.3"]
    + ["6.%d" % i for i in range(1, 11)]
    + ["A1", "B1", "C1", "C2"]
)
check("表题齐全且无重复", sorted(tab_caps) == sorted(expected_tabs), f"caps={tab_caps}")
check("表号引用均可解析", tab_refs <= set(expected_tabs), f"unresolved={tab_refs - set(expected_tabs)}")
check("所有表均有正文引用", set(expected_tabs) <= tab_refs, f"missing_ref={set(expected_tabs) - tab_refs}")

# ---------- 4. figure captions & images ----------
fig_caps = []
for _i, _ln in enumerate(_lines):
    _m = re.match(r"^图((?:[0-9]+\.[0-9]+)|(?:[ABC][0-9]+))\s", _ln.strip())
    if _m:
        _prev = next((x.strip() for x in reversed(_lines[:_i]) if x.strip()), "")
        if _prev.startswith("!["):
            fig_caps.append(_m.group(1))
expected_figs = (
    ["2.1", "3.1", "3.2", "3.3", "4.1", "4.2", "4.3", "5.1", "5.2", "5.3", "5.4"]
    + ["6.%d" % i for i in range(1, 6)]
    + ["C1", "C2", "C3"]
)
check("图题齐全且无重复", sorted(fig_caps) == sorted(expected_figs), f"caps={fig_caps}")
imgs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md)
missing_imgs = [p for p in imgs if not (OUT / p).is_file()]
check("全部插图文件存在", not missing_imgs, str(missing_imgs))
check("docx 图片数量与 md 一致（含封面校徽）", len(doc.inline_shapes) == len(imgs) + 1, f"docx={len(doc.inline_shapes)} md={len(imgs)}+logo")

# ---------- 5. tables in docx vs md ----------
md_table_blocks = len(re.findall(r"^\|\s*:?-{3,}", md, flags=re.M))
check("docx 表格数量与 md 一致", len(doc.tables) == md_table_blocks, f"docx={len(doc.tables)} md={md_table_blocks}")
empty_cells = 0
for t in doc.tables:
    for row in t.rows:
        for c in row.cells:
            if not c.text.strip():
                empty_cells += 1
check("三线表无空白单元格", empty_cells == 0, f"empty={empty_cells}")

# ---------- 6. headings / TOC ----------
heads = []
body = md.split("# 第 1 章 绪论", 1)[1]
for line in body.splitlines():
    s = line.strip()
    if s.startswith("## ") and not s.startswith("### "):
        heads.append(re.sub(r"^##\s+", "", s))
pdf_heads = [h for h in heads]
check("二级标题数量", len(heads) >= 30, str(len(heads)))

# ---------- 7. TOC page cache consistency ----------
toc_json = OUT / "qa/toc-check.json"
if toc_json.is_file():
    t = json.loads(toc_json.read_text())
    check("目录页码缓存收敛(changed=0)", t.get("changed_caches", 1) == 0, json.dumps(t.get("changed_caches")))
    check("目录条目数与标题一致", t.get("toc_count") == len(t.get("entries", [])))
else:
    check("目录检查结果存在", False, "missing qa/toc-check.json")

# ---------- 8. body page numbering & header ----------
body_start = next(
    (i for i, p in enumerate(pages) if i > 3 and any(norm(l) == "第1章绪论" for l in p.splitlines())),
    None,
)
check("PDF 定位到正文起始页", body_start is not None, f"body_start={body_start}")
if body_start:
    body_pages = pages[body_start:]
    check("正文页数不少于 42", len(body_pages) >= 42, f"pages={len(body_pages)}")
    body_text = "\n".join(body_pages)
    check("页眉统一（正文含校名）", body_text.count("河南工学院本科毕业设计（论文）") >= len(body_pages) - 2,
          f"count={body_text.count('河南工学院本科毕业设计（论文）')}")

# ---------- 9. formula tags ----------
with zipfile.ZipFile(DOCX_PATH) as z:
    xml = z.read("word/document.xml")
doc_root = etree.fromstring(xml)
ns = {"m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
      "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
omath = doc_root.xpath("//m:oMath", namespaces=ns)
check("公式对象数量 ≥ 7", len(omath) >= 7, f"oMath={len(omath)}")
for tag in ["2-1", "2-2", "2-3", "4-1", "4-2", "4-3", "4-4"]:
    check(f"公式({tag}) 出现在 PDF", f"({tag})" in pdf_text)

# ---------- 10. privacy blanks ----------
cfgj = json.loads((OUT.parent / "thesis-v5.2-author-review/config/school-format.json").read_text(encoding="utf-8"))
author_fields = cfgj.get("author_fields", {})
check("封面个人信息字段全部留空", all(not v for v in author_fields.values()), str(author_fields))
cover_text = pages[0]
check("封面含下划线占位", "________" in cover_text)
ack_page = pages[-1]
_ignore = {"致谢", "河南工学院本科毕业设计（论文）", str(len(pages) - body_start) if body_start else ""}
ack_lines = [ln.strip() for ln in ack_page.splitlines() if ln.strip() and ln.strip() not in _ignore and not ln.strip().isdigit()]
check("致谢页保持空白正文", ack_lines == [], str(ack_lines[:5]))

# ---------- 11. figures referenced in PDF captions ----------
for cap in ["图6.2", "图6.4", "图6.5", "图C1", "图C2", "图C3"]:
    check(f"新版图题出现在 PDF: {cap}", cap in pdf_text)

# ---------- 12. key V2 numbers spot check ----------
for token in ["0.9938", "0.6148", "0.9410", "0.5974", "0.9394", "2.6755", "-0.1257", "0.0760", "3.41"]:
    check(f"V2 数字出现: {token}", token in pdf_text)

result = {
    "checks": checks,
    "summary": {
        "pass": sum(1 for c in checks if c["status"] == "PASS"),
        "fail": sum(1 for c in checks if c["status"] == "FAIL"),
    },
    "pages": len(pages),
    "body_start": body_start,
}
(OUT / "qa/acceptance_v2.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result["summary"], ensure_ascii=False))
for c in checks:
    if c["status"] == "FAIL":
        print("FAIL:", c["item"], "->", c["detail"])
sys.exit(0 if result["summary"]["fail"] == 0 else 1)
