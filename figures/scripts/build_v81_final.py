#!/usr/bin/env python3
"""Surgical V8 -> V8.1 final polish script.
Reads PatchCore_V8_final.docx and applies ONLY the 6 requested refinements,
writing PatchCore_V8.1_final.docx (leaving V7 and V8 untouched)."""
import copy
import re
import zipfile
from pathlib import Path
from lxml import etree
from PIL import Image

ROOT = Path("/home/k/projects/exeriment")
THESIS_DIR = ROOT / "论文正式版初稿"
V8_DOCX = THESIS_DIR / "PatchCore_V8_final.docx"
V81_DOCX = THESIS_DIR / "PatchCore_V8.1_final.docx"
V8_ASSETS = THESIS_DIR / "build/assets/v8"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
XML_NS = "http://www.w3.org/XML/1998/namespace"

W = f"{{{W_NS}}}"
M = f"{{{M_NS}}}"


def node_text(el) -> str:
    return "".join(t.text or "" for t in el.iter() if etree.QName(t).localname == "t")


def make_run(text: str, sz: str = "24", bold: bool = False, vert_align: str = None,
             east_asia: str = "宋体", ascii_font: str = "Times New Roman") -> etree._Element:
    r = etree.Element(W + "r")
    rpr = etree.SubElement(r, W + "rPr")
    rf = etree.SubElement(rpr, W + "rFonts")
    rf.set(W + "ascii", ascii_font)
    rf.set(W + "hAnsi", ascii_font)
    rf.set(W + "eastAsia", east_asia)
    if bold:
        etree.SubElement(rpr, W + "b")
    else:
        b = etree.SubElement(rpr, W + "b")
        b.set(W + "val", "0")
    col = etree.SubElement(rpr, W + "color")
    col.set(W + "val", "000000")
    sz_el = etree.SubElement(rpr, W + "sz")
    sz_el.set(W + "val", sz)
    szcs = etree.SubElement(rpr, W + "szCs")
    szcs.set(W + "val", sz)
    if vert_align:
        va = etree.SubElement(rpr, W + "vertAlign")
        va.set(W + "val", vert_align)
    t = etree.SubElement(r, W + "t")
    t.set(f"{{{XML_NS}}}space", "preserve")
    t.text = text
    return r


def rebuild_para_from_template(template_p, runs: list) -> etree._Element:
    p = etree.Element(W + "p")
    ppr = template_p.find(W + "pPr")
    if ppr is not None:
        p.append(copy.deepcopy(ppr))
    for r in runs:
        p.append(r)
    return p


def replace_image_media(items: dict, root, rels_root, target_rel: str, new_img: Path, max_w_emu: int):
    items["word/" + target_rel] = new_img.read_bytes()
    with Image.open(new_img) as im:
        w_px, h_px = im.size
    cx = max_w_emu
    cy = int(round(max_w_emu * (h_px / w_px)))
    # Find rId(s) matching target_rel
    rids = {el.get("Id") for el in rels_root if el.get("Target") == target_rel}
    updated = 0
    for drawing in root.iter(W + "drawing"):
        blips = [b.get(f"{{{R_NS}}}embed") for b in drawing.iter(f"{{{A_NS}}}blip")]
        if any(rid in rids for rid in blips):
            for ext in drawing.iter(f"{{{WP_NS}}}extent"):
                ext.set("cx", str(cx))
                ext.set("cy", str(cy))
            for ext in drawing.iter(f"{{{A_NS}}}ext"):
                ext.set("cx", str(cx))
                ext.set("cy", str(cy))
            updated += 1
    assert updated == 1, f"Expected 1 drawing for {target_rel}, updated {updated}"
    print(f"[Fig replace] {target_rel} <- {new_img.name} ({w_px}x{h_px} px -> {cx}x{cy} EMU)")


def main():
    with zipfile.ZipFile(V8_DOCX, "r") as zin:
        items = {name: zin.read(name) for name in zin.namelist()}

    root = etree.fromstring(items["word/document.xml"])
    rels_root = etree.fromstring(items["word/_rels/document.xml.rels"])
    body = root.find(W + "body")

    def kids():
        return list(body)

    # =========================================================================
    # 1. REWRITE CHINESE & ENGLISH ABSTRACTS
    # =========================================================================
    cn_p1 = (
        "工业产品表面缺陷形态多样，正常样本易采集而缺陷样本稀缺且标注成本高。"
        "面向无 GPU 本地多类别质检需求，针对模型选型边界不清、中心裁剪易漏检边缘缺陷及部署端并发受限等问题，"
        "本文设计并实现了一套基于 PatchCore 的表面异常检测 Web 系统。"
    )
    cn_p2 = (
        "围绕 MVTec AD 五类工业对象，系统采用共享冻结骨干与按类解耦只读正常特征库架构，"
        "提取 WideResNet50-2 中间层局部特征并结合核心集采样完成异常评分与热图定位。"
        "为兼顾检测节拍与边缘召回，系统集成 ONNX Runtime 推理加速，并在复用既有特征库的前提下构建"
        "“标准中心裁剪 + 重叠四窗口边缘复核”双模式工作台，配套可选参考阈值提示、批量队列排检、"
        "交互式热图检视以及 SQLite WAL 分离存储与 CSV 导出。"
    )
    cn_p3 = (
        "开发验证集与独立保留测试集上的实验表明，PatchCore 在正常样本充分条件下具备突出的空间定位优势与稳定泛化能力；"
        "双模式分工与融合后处理在找回规则纹理边缘缺陷的同时有效抑制了边角误报；"
        "系统通过全部 48 项回归与故障恢复测试，在无 GPU 平台上兼顾交互响应与并发读写稳定性，"
        "并量化了工装偏角与光照波动的部署容差边界，验证了系统的工程实用性。"
    )
    cn_body_raw = cn_p1 + cn_p2 + cn_p3
    cn_body_chars = len(re.sub(r"\s+", "", cn_body_raw))
    cn_word_count = len(re.findall(r"[\u4e00-\u9fff]", cn_body_raw)) + len(re.findall(r"[A-Za-z0-9_+.-]+", cn_body_raw))
    cn_cjk_punct_word = len(re.findall(r"[\u4e00-\u9fff，。；：“”（）]", cn_body_raw)) + len(re.findall(r"[A-Za-z0-9_+.-]+", cn_body_raw))
    print(f"[1. CN Abstract] word_count={cn_word_count}, cjk+punct+word={cn_cjk_punct_word}, raw_chars={cn_body_chars}")
    assert 400 <= cn_word_count <= 430, f"CN Word-style count out of [400,430]: {cn_word_count}"

    en_p1 = (
        "Industrial surface defects vary widely in appearance, whereas normal samples are easily acquired "
        "and defective ones are scarce and costly to annotate. Addressing GPU-free local multi-category "
        "inspection—including unclear model boundaries, center-crop edge misses, and concurrency "
        "bottlenecks—this thesis designs and implements a PatchCore-based surface anomaly detection web system."
    )
    en_p2 = (
        "Built for five MVTec AD industrial categories, the system pairs a shared frozen WideResNet50-2 "
        "backbone with per-category decoupled read-only normal memory banks, combining intermediate local "
        "features and coreset subsampling for anomaly scoring and heatmap localization. To balance throughput "
        "and edge recall, it integrates ONNX Runtime acceleration and a shared-bank dual-mode workbench "
        "(standard center crop and overlapping four-window edge review), alongside optional reference-threshold "
        "prompts, batch queue inspection, interactive heatmap viewing, SQLite WAL separated storage, and CSV export."
    )
    en_p3 = (
        "Evaluations on the development and isolated holdout sets confirm PatchCore's spatial localization "
        "advantage and stable generalization with sufficient normal references. The dual-mode workflow and "
        "fused post-processing recover regular-texture edge defects while suppressing border false positives. "
        "Passing all 48 regression and fault-recovery tests, the system delivers responsive, concurrency-safe "
        "GPU-free operation and quantifies fixture-angle and illumination tolerances, validating its engineering practicality."
    )
    en_words = len((en_p1 + " " + en_p2 + " " + en_p3).split())
    print(f"[1. EN Abstract] words={en_words}")
    assert 165 <= en_words <= 185, f"EN abstract words out of [165, 185]: {en_words}"

    # Replace CN abstract (3 paragraphs starting at "摘要：")
    k = kids()
    i_cn = next(i for i, n in enumerate(k) if etree.QName(n).localname == "p" and node_text(n).strip().startswith("摘要："))
    assert node_text(k[i_cn + 3]).strip().startswith("关键词"), f"Unexpected node after CN abstract: {node_text(k[i_cn + 3])}"
    new_cn_1 = rebuild_para_from_template(k[i_cn], [make_run("摘要：", sz="24", bold=True), make_run(cn_p1, sz="24", bold=False)])
    new_cn_2 = rebuild_para_from_template(k[i_cn + 1], [make_run(cn_p2, sz="24", bold=False)])
    new_cn_3 = rebuild_para_from_template(k[i_cn + 2], [make_run(cn_p3, sz="24", bold=False)])
    body.replace(k[i_cn], new_cn_1)
    body.replace(k[i_cn + 1], new_cn_2)
    body.replace(k[i_cn + 2], new_cn_3)

    # Replace EN abstract (3 paragraphs starting at "Abstract:")
    k = kids()
    i_en = next(i for i, n in enumerate(k) if etree.QName(n).localname == "p" and node_text(n).strip().startswith("Abstract:"))
    assert node_text(k[i_en + 3]).strip().lower().startswith("key"), f"Unexpected node after EN abstract: {node_text(k[i_en + 3])}"
    new_en_1 = rebuild_para_from_template(k[i_en], [make_run("Abstract: ", sz="24", bold=True), make_run(en_p1, sz="24", bold=False)])
    new_en_2 = rebuild_para_from_template(k[i_en + 1], [make_run(en_p2, sz="24", bold=False)])
    new_en_3 = rebuild_para_from_template(k[i_en + 2], [make_run(en_p3, sz="24", bold=False)])
    body.replace(k[i_en], new_en_1)
    body.replace(k[i_en + 1], new_en_2)
    body.replace(k[i_en + 2], new_en_3)

    # =========================================================================
    # 2. FIX SECTION 2.3.1 BOLD PREFIXES (1. D1 / 2. Center / 3. Full + colon)
    # =========================================================================
    k = kids()
    targets_231 = [
        ("1. D1（224×224 输入裁剪域）：", "D1（224×224 输入裁剪域）"),
        ("2. Center（原图共同中心域）：", "Center（原图共同中心域）"),
        ("3. Full（完整原图域）：", "Full（完整原图域）"),
    ]
    fixed_231 = 0
    for prefix_bold, marker in targets_231:
        p = next(n for n in k if etree.QName(n).localname == "p" and node_text(n).strip().startswith(prefix_bold))
        # Walk children in order; accumulate text until we have consumed len(prefix_bold),
        # keeping all remaining runs and OMML children untouched.
        ppr = p.find(W + "pPr")
        children = [c for c in list(p) if c is not ppr]
        # Grab run formatting template from first run
        first_r = next(c for c in children if etree.QName(c).localname == "r")
        tpl_rpr = first_r.find(W + "rPr")

        def make_styled_run(text_val: str, is_bold: bool):
            r = etree.Element(W + "r")
            rpr = copy.deepcopy(tpl_rpr) if tpl_rpr is not None else etree.Element(W + "rPr")
            for b_old in list(rpr.findall(W + "b")):
                rpr.remove(b_old)
            for bcs_old in list(rpr.findall(W + "bCs")):
                rpr.remove(bcs_old)
            if is_bold:
                etree.SubElement(rpr, W + "b")
                etree.SubElement(rpr, W + "bCs")
            else:
                b_el = etree.SubElement(rpr, W + "b")
                b_el.set(W + "val", "0")
            r.append(rpr)
            t_el = etree.SubElement(r, W + "t")
            t_el.set(f"{{{XML_NS}}}space", "preserve")
            t_el.text = text_val
            return r

        new_children = [make_styled_run(prefix_bold, True)]
        to_skip = len(prefix_bold)
        for ch in children:
            if to_skip <= 0:
                new_children.append(copy.deepcopy(ch))
                continue
            if etree.QName(ch).localname == "r":
                r_txt = node_text(ch)
                if len(r_txt) <= to_skip:
                    to_skip -= len(r_txt)
                else:
                    rem = r_txt[to_skip:]
                    to_skip = 0
                    new_children.append(make_styled_run(rem, False))
            else:
                # Non-run (should not appear inside prefix)
                new_children.append(copy.deepcopy(ch))
        assert to_skip == 0, f"Failed to consume prefix {prefix_bold}"
        for ch in list(p):
            if ch is not ppr:
                p.remove(ch)
        for ch in new_children:
            p.append(ch)
        fixed_231 += 1
        print(f"[2. 2.3.1 bold] Fixed: {prefix_bold}")
    assert fixed_231 == 3

    # =========================================================================
    # 3. REPLACE FIG 4.1 (media/image9.png) & FIG 4.2 (media/image10.png)
    # =========================================================================
    replace_image_media(items, root, rels_root, "media/image9.png",
                        V8_ASSETS / "fig4_1_system_architecture.png", max_w_emu=5760000)
    replace_image_media(items, root, rels_root, "media/image10.png",
                        V8_ASSETS / "fig4_2_detection_workflow.png", max_w_emu=5760000)

    # =========================================================================
    # 4. PREVENT TABLE 4.1 ORPHAN NOTE LINE (tighten padding + keepNext)
    # =========================================================================
    k = kids()
    i_t41_cap = next(i for i, n in enumerate(k) if etree.QName(n).localname == "p" and node_text(n).strip().startswith("表4.1"))
    t41 = k[i_t41_cap + 1]
    assert etree.QName(t41).localname == "tbl"
    t41_note = k[i_t41_cap + 2]
    assert node_text(t41_note).strip().startswith("注：")

    # Tighten cell top/bottom margins (70 -> 45 dxa) and paragraph line spacing (320 -> 275 dxa)
    for tc in t41.findall(".//" + W + "tc"):
        tcmar = tc.find(f"{W}tcPr/{W}tcMar")
        if tcmar is not None:
            for side in ("top", "bottom"):
                el = tcmar.find(W + side)
                if el is not None:
                    el.set(W + "w", "45")
        for p in tc.findall(W + "p"):
            sp = p.find(f"{W}pPr/{W}spacing")
            if sp is not None:
                sp.set(W + "line", "275")
            for sz_el in p.findall(f".//{W}rPr/{W}sz"):
                sz_el.set(W + "val", "18")
            for szcs_el in p.findall(f".//{W}rPr/{W}szCs"):
                szcs_el.set(W + "val", "18")

    # Ensure last row of Table 4.1 keeps next with the note paragraph
    trs = t41.findall(W + "tr")
    for p in trs[-1].findall(".//" + W + "p"):
        ppr = p.find(W + "pPr")
        if ppr is None:
            ppr = etree.Element(W + "pPr")
            p.insert(0, ppr)
        if ppr.find(W + "keepNext") is None:
            ppr.insert(0, etree.Element(W + "keepNext"))
    # Keep note slightly compact vertically
    note_sp = t41_note.find(f"{W}pPr/{W}spacing")
    if note_sp is not None:
        note_sp.set(W + "before", "40")
        note_sp.set(W + "after", "60")
    print("[4. Table 4.1] Tightened cell padding to 45 dxa, line=275, sz=18, last-row keepNext=True")

    # =========================================================================
    # 5. FIX < 10^-3 OMML MOJIBAKE RISK IN TABLE 5.4 AND TABLE 5.5 LAST ROWS
    # =========================================================================
    k = kids()
    replaced_lt_omml = 0
    for tbl_prefix in ("表5.4", "表5.5"):
        i_cap = next(i for i, n in enumerate(k) if etree.QName(n).localname == "p" and node_text(n).strip().startswith(tbl_prefix))
        tbl = k[i_cap + 1]
        assert etree.QName(tbl).localname == "tbl"
        for p in tbl.findall(".//" + W + "p"):
            for om in list(p.findall(M + "oMath")):
                ot = node_text(om)
                if "<" in ot and "10" in ot and "3" in ot:
                    # Infer run size from sibling run in same paragraph
                    sib_sz = "18"
                    sib_r = p.find(W + "r")
                    if sib_r is not None:
                        s_el = sib_r.find(f"{W}rPr/{W}sz")
                        if s_el is not None and s_el.get(W + "val"):
                            sib_sz = s_el.get(W + "val")
                    idx = list(p).index(om)
                    p.remove(om)
                    p.insert(idx, make_run("< 10", sz=sib_sz, bold=False))
                    p.insert(idx + 1, make_run("−3", sz=sib_sz, bold=False, vert_align="superscript"))
                    replaced_lt_omml += 1
                    print(f"[5. OMML fix] Replaced {repr(ot)} in {tbl_prefix} with plain '< 10' + sup '−3' (sz={sib_sz})")
    assert replaced_lt_omml == 2, f"Expected 2 '< 10^-3' OMML replacements, got {replaced_lt_omml}"

    # =========================================================================
    # 6. UNIFY SECTION 6.2 ITEM (3) RSS DELTA (280-427 -> 282-427 MiB)
    # =========================================================================
    k = kids()
    fixed_62 = 0
    for n in k:
        if etree.QName(n).localname == "p" and "280–427 MiB" in node_text(n):
            for t_el in n.iter(W + "t"):
                if t_el.text and "280–427" in t_el.text:
                    t_el.text = t_el.text.replace("280–427", "282–427")
                    fixed_62 += 1
    assert fixed_62 == 1, f"Expected 1 replacement of '280–427' in 6.2, got {fixed_62}"
    print("[6. Ch 6.2 RSS] Unified '约 280–427 MiB' -> '约 282–427 MiB'")

    # Save V8.1 docx
    items["word/document.xml"] = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
    with zipfile.ZipFile(V81_DOCX, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, data in items.items():
            zout.writestr(name, data)
    print(f"Successfully built {V81_DOCX} ({V81_DOCX.stat().st_size / 1048576:.2f} MiB)")


if __name__ == "__main__":
    main()
