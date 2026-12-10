#!/usr/bin/env python3
"""Build PatchCore_V8.2_final.docx from PatchCore_V8.1_final.docx.
ONLY replaces the 11 redrawn publication-grade figures (Fig 4.1, 4.2, 5.1, 5.2,
5.4, 5.6, 5.7, 5.8, 5.9, 5.10, 5.15) and updates visual-description clauses in
affected figure notes ('注：'). Leaves all body prose, abstracts, tables,
citations, and all other figures 100% untouched.
"""
import copy
import zipfile
from pathlib import Path
from lxml import etree
from PIL import Image

THESIS_DIR = Path("/home/k/projects/exeriment/论文正式版初稿")
V81_DOCX = THESIS_DIR / "PatchCore_V8.1_final.docx"
V82_DOCX = THESIS_DIR / "PatchCore_V8.2_final.docx"
V82_ASSETS = THESIS_DIR / "build/assets/v82"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
XML_NS = "http://www.w3.org/XML/1998/namespace"
W = f"{{{W_NS}}}"


def node_text(el) -> str:
    return "".join(t.text or "" for t in el.iter() if etree.QName(t).localname == "t")


def replace_image_media(items: dict, root, rels_root, target_rel: str, new_img: Path, width_emu: int, max_h_emu: int = None):
    items["word/" + target_rel] = new_img.read_bytes()
    with Image.open(new_img) as im:
        w_px, h_px = im.size
    cx = width_emu
    cy = int(round(width_emu * (h_px / w_px)))
    if max_h_emu is not None and cy > max_h_emu:
        cy = max_h_emu
        cx = int(round(max_h_emu * (w_px / h_px)))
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
    assert updated == 1, f"Expected 1 drawing for {target_rel}, got {updated}"
    print(f"[Replace Fig] {target_rel:16s} <- {new_img.name:34s} ({w_px}x{h_px} -> {cx}x{cy} EMU)")


def replace_para_text_preserving_style(p, new_text: str):
    ppr = p.find(W + "pPr")
    first_r = p.find(W + "r")
    tpl_rpr = copy.deepcopy(first_r.find(W + "rPr")) if (first_r is not None and first_r.find(W + "rPr") is not None) else None
    for ch in list(p):
        if ch is not ppr:
            p.remove(ch)
    r = etree.SubElement(p, W + "r")
    if tpl_rpr is not None:
        r.append(tpl_rpr)
    t = etree.SubElement(r, W + "t")
    t.set(f"{{{XML_NS}}}space", "preserve")
    t.text = new_text


def main():
    with zipfile.ZipFile(V81_DOCX, "r") as zin:
        items = {name: zin.read(name) for name in zin.namelist()}

    root = etree.fromstring(items["word/document.xml"])
    rels_root = etree.fromstring(items["word/_rels/document.xml.rels"])
    body = root.find(W + "body")
    kids = list(body)

    # 1. Replace ONLY the 11 target figures (all other 12 figures remain 100% untouched)
    replacements = [
        ("media/image9.png",  "fig4_1_system_architecture.png", 5760000, 3250000),
        ("media/image10.png", "fig4_2_detection_workflow.png",  5760000, 2950000),
        ("media/image3.png",  "fig5_1_fullshot_models.png",     5550000, 2200000),
        ("media/image4.png",  "fig5_2_fewshot_models.png",      5550000, 2200000),
        ("media/image25.png", "fig5_4_coreset_dual_axis.png",   5550000, 2300000),
        ("media/image26.png", "fig5_6_onnx_dual_mode.png",      5550000, 2250000),
        ("media/image21.png", "fig5_7_concurrency_schemes.png", 5688000, 2750000),
        ("media/image22.png", "fig5_8_wal_vs_delete_storage.png", 5550000, 2300000),
        ("media/image27.png", "fig5_9_robustness_angle_light.png", 5550000, 2400000),
        ("media/image14.png", "fig5_10_fov_coverage.png",       5550000, 2600000),
        ("media/image24.png", "fig5_15_holdout_agg2.png",       5688000, 2750000),
    ]
    for target_rel, fname, w_emu, max_h in replacements:
        replace_image_media(items, root, rels_root, target_rel, V82_ASSETS / fname, w_emu, max_h)

    # 2. Sync ONLY affected figure notes ('注：') where old badges/colors/arrows were mentioned
    note_updates = [
        (
            "注：钢蓝柱为 PatchCore，暖橙柱为 AnomalyDINO",
            "注：深藏青实心柱为 PatchCore，砖赭红斜纹柱为 AnomalyDINO，灰绿反斜纹柱为 EfficientAD-S；(a) 为五类图像 AUROC（正文另给出排除 grid 后的四类宏平均作为补充），(b)、(c) 分别为五类 D1 汇总 Pixel AP 与 D1 AU-PRO@0.30 宏平均。",
        ),
        (
            "注：钢蓝实心圆为 PatchCore，暖橙空心方为 AnomalyDINO",
            "注：深藏青实心圆为 PatchCore，砖赭红空心方为 AnomalyDINO；横轴为 1 张与 4 张正常参考图，误差棒为三组参考组合的样本标准差，共用同一批 182 张开发验证图像。",
        ),
        (
            "注：左轴（钢蓝实线）为 3 个独立随机种子的 D1 汇总像素 AP",
            "注：左轴（深藏青实线）为 3 个独立随机种子的 D1 汇总像素 AP 均值 ± 样本标准差，右轴（砖赭红虚线）为剔除预热图后的 GPU FAISS 检索均值耗时（ms/图）；灰色垂直虚线标示 10% 默认核心集比例。",
        ),
        (
            "注：(a) 五类代表样本单窗 10 轮均值耗时与柱内加速比",
            "注：(a) 五类代表样本单窗 10 轮均值耗时（4 线程）；(b) 升级后本地 Web 服务在标准模式与边缘复核模式下的模型预测与 HTTP 端到端实测均值耗时。",
        ),
        (
            "注：测试环境为 8 逻辑核 CPU、14.9 GiB 内存，每方案 5 轮独立隔离",
            "注：测试环境为 8 逻辑核 CPU、14.9 GiB 内存，每方案 5 轮独立隔离、100 次含跨类切换混合请求/轮；误差棒为 5 轮样本标准差。",
        ),
        (
            "注：基于冻结 M0 特征库于 dev_182 开发验证集（metal_nut 36 张",
            "注：基于冻结 M0 特征库于 dev_182 开发验证集（metal_nut 36 张、cable 45 张）实测；深藏青实心标记对应 metal_nut，砖赭红空心标记对应 cable，实线/虚线/点划线依次区分 Image AUROC、AU-PRO@0.30 与 Pixel AP；(a) 灰色垂直虚线标示 ±5° 推荐工装定位边界，(b) 展示 ±20% 亮度波动下的指标稳定性。",
        ),
        (
            "注：基于 421 张独立保留测试集实测（五类宏平均图像 AUROC 由 0.9918",
            "注：基于 421 张独立保留测试集实测（五类宏平均图像 AUROC 由 0.9918 升至 0.9936，FPR@TPR=1.0 由 0.1157 降至 0.0760）；(a) 展示正常–异常分数间隔 Margin；(b) 展示零漏检门槛下的正常图像越界误报比例 FPR@TPR=1.0。",
        ),
    ]
    for prefix, new_note in note_updates:
        matches = [n for n in kids if etree.QName(n).localname == "p" and node_text(n).strip().startswith(prefix)]
        assert len(matches) == 1, f"Expected 1 note matching {prefix!r}, got {len(matches)}"
        replace_para_text_preserving_style(matches[0], new_note)
        print(f"[Sync Note] Updated: {prefix[:32]}...")

    # Save V8.2 docx
    items["word/document.xml"] = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
    with zipfile.ZipFile(V82_DOCX, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, data in items.items():
            zout.writestr(name, data)
    print(f"Successfully built {V82_DOCX} ({V82_DOCX.stat().st_size / 1048576:.2f} MiB)")


if __name__ == "__main__":
    main()
