#!/usr/bin/env python3
"""Two-pass LibreOffice PDF export + exact TOC page-number sync + comprehensive V8 audit gate."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import fitz  # PyMuPDF
from lxml import etree

THESIS_DIR = Path("/home/k/projects/exeriment/论文正式版初稿")
V8_DOCX = THESIS_DIR / "PatchCore_V8_final.docx"
V8_PDF = THESIS_DIR / "PatchCore_V8_final.pdf"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def lo_export_pdf(docx_path: Path, out_pdf: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="lo_v8_") as td:
        td_p = Path(td)
        profile = td_p / "lo_profile"
        cmd = [
            "soffice",
            f"-env:UserInstallation=file://{profile}",
            "--headless",
            "--convert-to",
            "pdf",
            "--outdir",
            str(td_p),
            str(docx_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        produced = td_p / (docx_path.stem + ".pdf")
        if not produced.is_file():
            raise RuntimeError(f"LibreOffice did not produce {produced}: {res.stderr}")
        shutil.copy2(produced, out_pdf)


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def extract_pdf_pages(pdf_path: Path) -> list[str]:
    doc = fitz.open(str(pdf_path))
    pages = [page.get_text("text") for page in doc]
    doc.close()
    return pages


def sync_toc_pages(docx_path: Path, pdf_path: Path) -> tuple[int, int, list[str], list[tuple[str, int, int]]]:
    pages = extract_pdf_pages(pdf_path)
    body_start = next(
        i for i, p in enumerate(pages)
        if norm("第1章绪论") in norm(p) and norm("河南工学院本科毕业设计") in norm(p) and i > 3
    )

    with zipfile.ZipFile(docx_path) as z:
        items = {n: z.read(n) for n in z.namelist()}
    root = etree.fromstring(items["word/document.xml"])
    body = root.find(W + "body")

    book: dict[str, str] = {}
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
        out = []
        for el_ in node.iter():
            ln = etree.QName(el_).localname
            if ln == "t" and el_.text:
                out.append(el_.text)
        return "".join(out)

    # 1. Abstract char count (excluding spaces)
    abs_paras = []
    in_abs = False
    for node in kids:
        if etree.QName(node).localname != "p":
            continue
        txt = full_text(node).strip()
        if txt.startswith("摘要："):
            in_abs = True
        if in_abs:
            if txt.startswith("关键词"):
                break
            abs_paras.append(txt)
    abs_all = "".join(abs_paras)
    abs_body = abs_all[len("摘要："):] if abs_all.startswith("摘要：") else abs_all
    abs_chars_body = len(re.sub(r"\s+", "", abs_body))
    abs_chars_full = len(re.sub(r"\s+", "", abs_all))

    # 2. Chapters & Appendices
    h1s = []
    for node in kids:
        if etree.QName(node).localname != "p":
            continue
        ps = node.find(".//" + W + "pStyle")
        if ps is not None and ps.get(W + "val") == "Heading1":
            h1s.append(full_text(node).strip())
    appendices = [h for h in h1s if "附录" in h]

    # 3. Citations [1]-[19] order & 100% superscript in body (before 参考文献)
    first_seen = []
    non_sup_cites = []
    ref_idx = next(i for i, n in enumerate(kids) if etree.QName(n).localname == "p" and full_text(n).strip() == "参考文献")
    for node in kids[:ref_idx]:
        for r in node.iter(W + "r"):
            rtxt = "".join(t.text or "" for t in r.findall(W + "t"))
            for m in re.finditer(r"\[(\d+(?:[，,–-]\d+)*)\]", rtxt):
                # Check superscript
                va = r.find(".//" + W + "vertAlign")
                is_sup = va is not None and va.get(W + "val") == "superscript"
                if not is_sup:
                    non_sup_cites.append((rtxt, full_text(node)[:60]))
                nums = [int(x) for x in re.findall(r"\d+", m.group(1))]
                for num in nums:
                    if num not in first_seen:
                        first_seen.append(num)
    cites_strictly_ascending = (first_seen == list(range(1, 20)))

    # 4. Captions & sequence continuity (Figures, Tables, Code, Algorithm, Equations)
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

    # Check in-text references to figures/tables against defined captions
    doc_all_txt = "\n".join(full_text(n) for n in kids[:ref_idx])
    ref_figs = set(re.findall(r"图\s*(\d+\.\d+)", doc_all_txt))
    ref_tbls = set(re.findall(r"表\s*(\d+\.\d+)", doc_all_txt))
    broken_fig_refs = sorted(ref_figs - set(figs))
    broken_tbl_refs = sorted(ref_tbls - set(tbls))

    # 5. Forbidden internal codenames
    forbidden = ["D1 crop224-empty-gt-v4", "crop224-empty-gt-v4", "M0 Full-shot"]
    found_forbidden = {k: doc_all_txt.count(k) for k in forbidden if doc_all_txt.count(k) > 0}

    # 6. Verify TOC page numbers against final PDF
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

    report = {
        "pdf_total_pages": len(pages),
        "body_start_pdf_page": body_start + 1,
        "abstract_cn_body_chars": abs_chars_body,
        "abstract_cn_with_prefix_chars": abs_chars_full,
        "abstract_cn_in_380_430": (380 <= abs_chars_body <= 430 and 380 <= abs_chars_full <= 430),
        "h1_headings": h1s,
        "appendix_count": len(appendices),
        "citations_first_order": first_seen,
        "citations_1_to_19_strict_ascending": cites_strictly_ascending,
        "non_superscript_citations": non_sup_cites,
        "figures": figs,
        "tables": tbls,
        "ch5_table_count": len([t for t in tbls if t.startswith("5.")]),
        "codes": codes,
        "algorithms": algos,
        "equations": eqs,
        "broken_fig_refs": broken_fig_refs,
        "broken_tbl_refs": broken_tbl_refs,
        "forbidden_codenames_found": found_forbidden,
        "toc_mismatches": toc_mismatches,
    }
    return report


def main():
    print("[1/4] Pass-1 LibreOffice PDF export...", flush=True)
    lo_export_pdf(V8_DOCX, V8_PDF)

    print("[2/4] Syncing TOC PAGEREF page numbers from Pass-1 PDF...", flush=True)
    n_pages, changed, missing, entries = sync_toc_pages(V8_DOCX, V8_PDF)
    print(f"      pages={n_pages}, toc_entries={len(entries)}, changed={changed}, missing={missing}", flush=True)

    print("[3/4] Pass-2 LibreOffice PDF export (with refreshed TOC)...", flush=True)
    lo_export_pdf(V8_DOCX, V8_PDF)

    # Check if pass-2 shifted any pages; if so, sync one more time
    n_pages2, changed2, missing2, _ = sync_toc_pages(V8_DOCX, V8_PDF)
    if changed2 > 0:
        print(f"      Pass-2 shifted {changed2} TOC entries; re-exporting Pass-3 PDF...", flush=True)
        lo_export_pdf(V8_DOCX, V8_PDF)

    print("[4/4] Running comprehensive V8 audit gate...", flush=True)
    report = run_audit_gate(V8_DOCX, V8_PDF)
    gate_path = THESIS_DIR / "gate_v8.json"
    gate_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
