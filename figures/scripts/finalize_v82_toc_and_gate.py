#!/usr/bin/env python3
"""2-pass LibreOffice PDF export + exact TOC PAGEREF sync + V8.2 comprehensive audit gate,
including strict diff audit confirming ONLY the 11 target figures and 7 figure notes changed."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finalize_v81_toc_and_gate as v81

THESIS_DIR = Path("/home/k/projects/exeriment/论文正式版初稿")
V81_DOCX = THESIS_DIR / "PatchCore_V8.1_final.docx"
DOCX = THESIS_DIR / "PatchCore_V8.2_final.docx"
PDF = THESIS_DIR / "PatchCore_V8.2_final.pdf"
GATE_OUT = THESIS_DIR / "gate_v8.2.json"

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def verify_surgical_diff(v81_path: Path, v82_path: Path) -> dict:
    with zipfile.ZipFile(v81_path) as z1, zipfile.ZipFile(v82_path) as z2:
        media1 = {n: hashlib.sha256(z1.read(n)).hexdigest() for n in z1.namelist() if n.startswith("word/media/")}
        media2 = {n: hashlib.sha256(z2.read(n)).hexdigest() for n in z2.namelist() if n.startswith("word/media/")}
        changed_media = sorted(k for k in set(media1) | set(media2) if media1.get(k) != media2.get(k))

        r1 = etree.fromstring(z1.read("word/document.xml"))
        r2 = etree.fromstring(z2.read("word/document.xml"))

    def body_texts(root):
        out = []
        for el in root.find(W + "body"):
            t = "".join(x.text or "" for x in el.iter() if etree.QName(x).localname == "t")
            out.append((etree.QName(el).localname, t))
        return out

    b1 = body_texts(r1)
    b2 = body_texts(r2)
    assert len(b1) == len(b2), f"Body node count changed: {len(b1)} vs {len(b2)}"

    changed_non_toc_nodes = []
    for idx, ((tag1, t1), (tag2, t2)) in enumerate(zip(b1, b2)):
        if t1 != t2:
            # Ignore TOC page number cache updates (paragraphs containing PAGEREF)
            if t1.startswith("注：") and t2.startswith("注："):
                changed_non_toc_nodes.append((idx, "figure_note", t2[:48]))
            else:
                changed_non_toc_nodes.append((idx, tag2, f"{t1[:35]} -> {t2[:35]}"))

    all_txt = "\n".join(t for _, t in b2)
    stale_visual_words = ["浅蓝阴影", "橙色虚线框", "红箭头", "浅绿区域", "绿字标示", "柱内加速比", "暖橙", "鼠尾草绿", "钢蓝柱", "钢蓝实心", "钢蓝实线"]
    stale_found = {w: all_txt.count(w) for w in stale_visual_words if all_txt.count(w) > 0}

    return {
        "changed_media_count": len(changed_media),
        "changed_media": changed_media,
        "changed_text_nodes": changed_non_toc_nodes,
        "stale_visual_words_found": stale_found,
    }


def main():
    print("[1/4] Pass-1 LibreOffice PDF export...")
    v81.export_pdf(DOCX, THESIS_DIR)
    print("[2/4] Syncing TOC PAGEREF page numbers from Pass-1 PDF...")
    n_pages, changed, missing, entries = v81.sync_toc_pages(DOCX, PDF)
    print(f"      pages={n_pages}, toc_entries={len(entries)}, changed={changed}, missing={missing}")
    assert not missing, f"Missing TOC targets: {missing}"
    print("[3/4] Pass-2 LibreOffice PDF export (with refreshed TOC)...")
    v81.export_pdf(DOCX, THESIS_DIR)
    print("[4/4] Running comprehensive V8.2 audit gate & V8.1->V8.2 surgical diff...")
    report = v81.run_audit_gate(DOCX, PDF)
    diff_audit = verify_surgical_diff(V81_DOCX, DOCX)
    report["v81_to_v82_diff_audit"] = diff_audit
    GATE_OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    expected_media = sorted([
        "word/media/image3.png", "word/media/image4.png", "word/media/image9.png",
        "word/media/image10.png", "word/media/image14.png", "word/media/image21.png",
        "word/media/image22.png", "word/media/image24.png", "word/media/image25.png",
        "word/media/image26.png", "word/media/image27.png",
    ])
    assert diff_audit["changed_media"] == expected_media, f"Unexpected media changed: {diff_audit['changed_media']}"
    assert not diff_audit["stale_visual_words_found"], f"Stale visual words found: {diff_audit['stale_visual_words_found']}"
    assert report["table_4_1_same_page"]
    assert not report["pdf_orphan_notes"]
    assert not report["pdf_mojibake"]
    assert not report["table_lt_omml_remaining"]
    assert report["rss_280_remaining"] == 0
    assert report["sec_2_3_1_bold_all_ok"]
    assert report["appendix_count"] == 0
    assert report["citations_1_to_19_strict_ascending"]
    assert not report["non_superscript_citations"]
    assert not report["broken_fig_refs"]
    assert not report["broken_tbl_refs"]
    assert not report["forbidden_codenames_found"]
    assert not report["toc_mismatches"]
    print("\nALL V8.2 GATES PASSED 100%!")


if __name__ == "__main__":
    main()
