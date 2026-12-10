#!/usr/bin/env python3
"""2-pass LibreOffice PDF export + exact TOC PAGEREF sync + comprehensive V8.1 audit gate."""
import json
import re
import subprocess
import zipfile
from pathlib import Path
import fitz
from lxml import etree

THESIS_DIR = Path("/home/k/projects/exeriment/论文正式版初稿")
DOCX = THESIS_DIR / "PatchCore_V8.1_final.docx"
PDF = THESIS_DIR / "PatchCore_V8.1_final.pdf"
GATE_OUT = THESIS_DIR / "gate_v8.1.json"

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s).replace("：", ":").replace("（", "(").replace("）", ")")


def export_pdf(docx_path: Path, out_dir: Path):
    res = subprocess.run(
        ["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(out_dir), str(docx_path)],
        capture_output=True, text=True, check=True,
    )
    return res.stdout


def extract_pdf_pages(pdf_path: Path) -> list[str]:
    doc = fitz.open(str(pdf_path))
    pages = [page.get_text("text") for page in doc]
    doc.close()
    return pages


def sync_toc_pages(docx_path: Path, pdf_path: Path):
    pages = extract_pdf_pages(pdf_path)
    body_start = next(
        i for i, p in enumerate(pages)
        if norm("第1章绪论") in norm(p) and norm("河南工学院本科毕业设计") in norm(p) and i > 3
    )

    with zipfile.ZipFile(docx_path, "r") as z:
        items = {n: z.read(n) for n in z.namelist()}
    root = etree.fromstring(items["word/document.xml"])
    body = root.find(W + "body")

    book = {}
    for p in body.iter(W + "p"):
        for b in p.findall(W + "bookmarkStart"):
            nm = b.get(W + "name")
            if nm and nm.startswith("head_"):
                book[nm] = "".join(t.text or "" for t in p.iter(W + "t")).strip()

    changed = 0
    missing = []
    entries = []
    for p in body.iter(W + "p"):
        instr = "".join(t.text or "" for t in p.iter(W + "instrText"))
        m = re.search(r"PAGEREF\s+(\S+)", instr)
        if not m:
            continue
        name = m.group(1)
        title = book.get(name)
        if not title:
            missing.append(name)
            continue
        target = norm(title)
        found = [i for i in range(body_start, len(pages)) if target in norm(pages[i])]
        if not found:
            missing.append(title)
            continue
        actual = found[0] - body_start + 1
        t_nodes = p.findall(".//" + W + "t")
        if t_nodes:
            cache = t_nodes[-1]
            if cache.text != str(actual):
                cache.text = str(actual)
                changed += 1
        entries.append((title, actual, found[0] + 1))

    items["word/document.xml"] = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
    with zipfile.ZipFile(docx_path, "w", zipfile.ZIP_DEFLATED) as zout:
        for n, data in items.items():
            zout.writestr(n, data)
    return len(pages), changed, missing, entries


def run_audit_gate(docx_path: Path, pdf_path: Path) -> dict:
    with zipfile.ZipFile(docx_path) as z:
        root = etree.fromstring(z.read("word/document.xml"))
    body = root.find(W + "body")
    kids = list(body)

    def full_text(node) -> str:
        return "".join(el_.text for el_ in node.iter() if etree.QName(el_).localname == "t" and el_.text)

    # 1. CN & EN Abstracts
    abs_cn_paras = []
    in_cn = False
    for node in kids:
        if etree.QName(node).localname != "p":
            continue
        txt = full_text(node).strip()
        if txt.startswith("摘要："):
            in_cn = True
        if in_cn:
            if txt.startswith("关键词"):
                break
            abs_cn_paras.append(txt)
    abs_cn_all = "".join(abs_cn_paras)
    abs_cn_body = abs_cn_all[len("摘要："):] if abs_cn_all.startswith("摘要：") else abs_cn_all
    abs_cn_body_chars = len(re.sub(r"\s+", "", abs_cn_body))
    abs_cn_word_count = len(re.findall(r"[\u4e00-\u9fff]", abs_cn_body)) + len(re.findall(r"[A-Za-z0-9_+.-]+", abs_cn_body))
    abs_cn_cjk_punct_word = len(re.findall(r"[\u4e00-\u9fff，。；：“”（）]", abs_cn_body)) + len(re.findall(r"[A-Za-z0-9_+.-]+", abs_cn_body))

    abs_en_paras = []
    in_en = False
    for node in kids:
        if etree.QName(node).localname != "p":
            continue
        txt = full_text(node).strip()
        if txt.startswith("Abstract:"):
            in_en = True
        if in_en:
            if txt.lower().startswith("key"):
                break
            abs_en_paras.append(txt)
    abs_en_all = " ".join(abs_en_paras)
    abs_en_body = abs_en_all[len("Abstract:"):].strip() if abs_en_all.startswith("Abstract:") else abs_en_all
    abs_en_words = len(abs_en_body.split())

    noise_tokens = ["0.8080", "0.9485", "0.1157", "0.0760", "7.63", "99.6%"]
    cn_noise = [tok for tok in noise_tokens if tok in abs_cn_all]
    en_noise = [tok for tok in noise_tokens if tok in abs_en_all]

    # 2. Check 2.3.1 bold prefixes
    bold_231_ok = {}
    for pref in ("1. D1（224×224 输入裁剪域）：", "2. Center（原图共同中心域）：", "3. Full（完整原图域）："):
        p = next(n for n in kids if etree.QName(n).localname == "p" and full_text(n).strip().startswith(pref))
        r0 = p.find(W + "r")
        r0_txt = full_text(r0)
        b_el = r0.find(f"{W}rPr/{W}b")
        is_b = b_el is not None and b_el.get(W + "val") != "0"
        r1 = p.findall(W + "r")[1]
        b1 = r1.find(f"{W}rPr/{W}b")
        r1_not_b = (b1 is None) or (b1.get(W + "val") == "0")
        bold_231_ok[pref] = (r0_txt == pref and is_b and r1_not_b)

    # 3. Chapters & Appendices
    h1s = []
    for node in kids:
        if etree.QName(node).localname != "p":
            continue
        ps = node.find(".//" + W + "pStyle")
        if ps is not None and ps.get(W + "val") == "Heading1":
            h1s.append(full_text(node).strip())
    appendices = [h for h in h1s if "附录" in h]

    # 4. Citations [1]-[19]
    first_seen = []
    non_sup_cites = []
    ref_idx = next(i for i, n in enumerate(kids) if etree.QName(n).localname == "p" and full_text(n).strip() == "参考文献")
    for node in kids[:ref_idx]:
        for r in node.iter(W + "r"):
            rtxt = "".join(t.text or "" for t in r.findall(W + "t"))
            for m in re.finditer(r"\[(\d+(?:[，,–-]\d+)*)\]", rtxt):
                va = r.find(".//" + W + "vertAlign")
                is_sup = va is not None and va.get(W + "val") == "superscript"
                if not is_sup:
                    non_sup_cites.append((rtxt, full_text(node)[:60]))
                for num in [int(x) for x in re.findall(r"\d+", m.group(1))]:
                    if num not in first_seen:
                        first_seen.append(num)

    # 5. Captions
    figs, tbls, codes, algos, eqs = [], [], [], [], []
    for node in kids:
        tag = etree.QName(node).localname
        txt = full_text(node).strip()
        if tag == "p":
            jc = node.find(".//" + W + "jc")
            is_centered = jc is not None and jc.get(W + "val") == "center"
            if is_centered and (m := re.match(r"^图\s*(\d+\.\d+)", txt)):
                figs.append(m.group(1))
            if is_centered and (m := re.match(r"^表\s*(\d+\.\d+)", txt)):
                tbls.append(m.group(1))
            if is_centered and (m := re.match(r"^代码\s*(\d+\.\d+)", txt)):
                codes.append(m.group(1))
            if m := re.match(r"^\((\d+-\d+)\)$", txt) or re.search(r"\((\d+-\d+)\)$", txt):
                if node.find(".//" + M + "oMath") is not None:
                    eqs.append(m.group(1))
        elif tag == "tbl":
            if m := re.match(r"^算法\s*(\d+\.\d+)", txt):
                algos.append(m.group(1))

    doc_all_txt = "\n".join(full_text(n) for n in kids[:ref_idx])
    broken_fig_refs = sorted(set(re.findall(r"图\s*(\d+\.\d+)", doc_all_txt)) - set(figs))
    broken_tbl_refs = sorted(set(re.findall(r"表\s*(\d+\.\d+)", doc_all_txt)) - set(tbls))

    # 6. Table OMML '<' check & RSS 280 check
    table_lt_omml = []
    for node in kids:
        if etree.QName(node).localname == "tbl":
            for om in node.findall(".//" + M + "oMath"):
                ot = full_text(om)
                if "<" in ot:
                    table_lt_omml.append(ot)
    rss_280_count = doc_all_txt.count("280–427") + doc_all_txt.count("280-427")
    rss_282_count = doc_all_txt.count("282–427")

    # 7. PDF scans: TOC match, orphan '注：', Table 4.1 + note same page, mojibake
    pages = extract_pdf_pages(pdf_path)
    body_start = next(
        i for i, p in enumerate(pages)
        if norm("第1章绪论") in norm(p) and norm("河南工学院本科毕业设计") in norm(p) and i > 3
    )
    book = {}
    for p in body.iter(W + "p"):
        for b in p.findall(W + "bookmarkStart"):
            nm = b.get(W + "name")
            if nm and nm.startswith("head_"):
                book[nm] = full_text(p).strip()
    toc_mismatches = []
    for p in body.iter(W + "p"):
        instr = "".join(t.text or "" for t in p.iter(W + "instrText"))
        m = re.search(r"PAGEREF\s+(\S+)", instr)
        if not m:
            continue
        title = book.get(m.group(1), "")
        found = [i for i in range(body_start, len(pages)) if norm(title) in norm(pages[i])]
        if not found:
            toc_mismatches.append((title, "NOT_FOUND_IN_PDF"))
            continue
        actual = str(found[0] - body_start + 1)
        cached = p.findall(".//" + W + "t")[-1].text
        if cached != actual:
            toc_mismatches.append((title, f"cached={cached} != actual={actual}"))

    orphan_notes = []
    mojibake = []
    t41_pages, t41_note_pages = [], []
    for idx, ptxt in enumerate(pages):
        lines = [l.strip() for l in ptxt.splitlines() if l.strip()]
        body_lines = [l for l in lines if l != "河南工学院本科毕业设计（论文）"]
        if body_lines and body_lines[0].startswith("注："):
            orphan_notes.append((idx + 1, body_lines[0][:60]))
        for ch in ["¿", "\ufffd", "□"]:
            if ch in ptxt:
                mojibake.append((idx + 1, repr(ch)))
        if "表4.1系统核心RESTAPI" in norm(ptxt):
            t41_pages.append(idx + 1)
        if "请求参数校验失败统一由框架映射为HTTP422" in norm(ptxt):
            t41_note_pages.append(idx + 1)

    forbidden = ["D1 crop224-empty-gt-v4", "crop224-empty-gt-v4", "M0 Full-shot"]
    found_forbidden = {k: doc_all_txt.count(k) for k in forbidden if doc_all_txt.count(k) > 0}

    return {
        "pdf_total_pages": len(pages),
        "body_start_pdf_page": body_start + 1,
        "abstract_cn_word_count": abs_cn_word_count,
        "abstract_cn_cjk_punct_words": abs_cn_cjk_punct_word,
        "abstract_cn_raw_chars": abs_cn_body_chars,
        "abstract_cn_noise_tokens": cn_noise,
        "abstract_en_words": abs_en_words,
        "abstract_en_noise_tokens": en_noise,
        "sec_2_3_1_bold_all_ok": all(bold_231_ok.values()),
        "sec_2_3_1_bold_detail": bold_231_ok,
        "table_4_1_pages": t41_pages,
        "table_4_1_note_pages": t41_note_pages,
        "table_4_1_same_page": bool(t41_pages and t41_pages == t41_note_pages),
        "pdf_orphan_notes": orphan_notes,
        "pdf_mojibake": mojibake,
        "table_lt_omml_remaining": table_lt_omml,
        "rss_280_remaining": rss_280_count,
        "rss_282_unified_count": rss_282_count,
        "appendix_count": len(appendices),
        "citations_1_to_19_strict_ascending": (first_seen == list(range(1, 20))),
        "non_superscript_citations": non_sup_cites,
        "figures_count": len(figs),
        "tables_count": len(tbls),
        "ch5_table_count": sum(1 for t in tbls if t.startswith("5.")),
        "broken_fig_refs": broken_fig_refs,
        "broken_tbl_refs": broken_tbl_refs,
        "forbidden_codenames_found": found_forbidden,
        "toc_mismatches": toc_mismatches,
    }


def main():
    print("[1/4] Pass-1 LibreOffice PDF export...")
    export_pdf(DOCX, THESIS_DIR)
    print("[2/4] Syncing TOC PAGEREF page numbers from Pass-1 PDF...")
    n_pages, changed, missing, entries = sync_toc_pages(DOCX, PDF)
    print(f"      pages={n_pages}, toc_entries={len(entries)}, changed={changed}, missing={missing}")
    assert not missing, f"Missing TOC targets: {missing}"
    print("[3/4] Pass-2 LibreOffice PDF export (with refreshed TOC)...")
    export_pdf(DOCX, THESIS_DIR)
    print("[4/4] Running comprehensive V8.1 audit gate...")
    report = run_audit_gate(DOCX, PDF)
    GATE_OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    # Strict assertions
    assert 400 <= report["abstract_cn_word_count"] <= 430
    assert 165 <= report["abstract_en_words"] <= 185
    assert not report["abstract_cn_noise_tokens"]
    assert not report["abstract_en_noise_tokens"]
    assert report["sec_2_3_1_bold_all_ok"]
    assert report["table_4_1_same_page"]
    assert not report["pdf_orphan_notes"]
    assert not report["pdf_mojibake"]
    assert not report["table_lt_omml_remaining"]
    assert report["rss_280_remaining"] == 0
    assert report["rss_282_unified_count"] == 3
    assert report["appendix_count"] == 0
    assert report["citations_1_to_19_strict_ascending"]
    assert not report["non_superscript_citations"]
    assert not report["broken_fig_refs"]
    assert not report["broken_tbl_refs"]
    assert not report["forbidden_codenames_found"]
    assert not report["toc_mismatches"]
    print("\nALL V8.1 GATES PASSED 100%!")


if __name__ == "__main__":
    main()
