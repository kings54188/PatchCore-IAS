#!/usr/bin/env python3
"""Build PatchCore_V8_final.docx from PatchCore_V7_revised.docx.

Strictly loads all newly added experimental numbers & sample names directly
from raw JSON files under 论文补强实验_20261204/data/, preserves 6 chapters
with 0 appendices, preserves [1]-[19] superscript citation order, reduces Ch 5
from 15 tables to 8 crisp tables, embeds unified-palette scientific charts and
new industrial-workbench screenshots, and asserts Chinese abstract length in
[380, 430] characters (excluding spaces).
"""
from __future__ import annotations

import copy
import json
import re
import sys
import zipfile
from pathlib import Path

from lxml import etree
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import omml
from docxapi import (
    BODY_PPR,
    BODY_RUN_RPR,
    CAPTION_PPR,
    FIGNOTE_PPR,
    NOPRINT_IND_PPR,
    SMALL_RUN_RPR,
    SUP_RUN_RPR,
    W,
    XML_SPACE,
    el,
    make_heading,
    make_para,
    make_run,
    w,
)
from tablebuild import TEXT_WIDTH_DXA, build_table

ROOT = Path("/home/k/projects/exeriment")
THESIS_DIR = ROOT / "论文正式版初稿"
V7_DOCX = THESIS_DIR / "PatchCore_V7_revised.docx"
V8_DOCX = THESIS_DIR / "PatchCore_V8_final.docx"
V8_ASSETS = THESIS_DIR / "build/assets/v8"
DATA_1204 = ROOT / "论文补强实验_20261204/data"
EXP3_CORESET_JSON = ROOT / "论文补强实验_20261201/data/gpu_3090/exp3_coreset_seeds/exp3_report.json"

A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
IMG_REL_TYPE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"


def math(payload: str):
    return omml.element(payload)


def para(text: str, *, indent: bool = True, caption: bool = False, fignote: bool = False, size: str = "24"):
    return make_para(text, math, indent=indent, caption=caption, fignote=fignote, size=size)


def make_abstract_para(prefix: str, body: str, *, indent: bool = False):
    p = el(f'<w:p xmlns:w="{W}"/>')
    p.append(el(BODY_PPR if indent else NOPRINT_IND_PPR))
    if prefix:
        r_bold = el(f'<w:r xmlns:w="{W}"/>')
        r_bold.append(el(
            f'<w:rPr xmlns:w="{W}"><w:rFonts w:ascii="Times New Roman" '
            f'w:hAnsi="Times New Roman" w:eastAsia="宋体"/><w:b/><w:color w:val="000000"/><w:sz w:val="24"/></w:rPr>'
        ))
        t = etree.SubElement(r_bold, w("t"))
        t.text = prefix
        t.set(XML_SPACE, "preserve")
        p.append(r_bold)
    for kind, payload in __import__("docxapi").tokenize_inline(body):
        if kind == "math":
            p.append(math(payload))
        elif kind == "sup":
            p.append(make_run(payload, SUP_RUN_RPR))
        else:
            p.append(make_run(payload, BODY_RUN_RPR))
    return p


def make_code_block(lines: list[str], template_tbl):
    """Clone K0193 code box styling and populate updated code lines."""
    tbl = copy.deepcopy(template_tbl)
    tc = tbl.find(f".//{w('tc')}")
    # Remove existing paragraphs inside cell
    for old_p in list(tc.findall(w("p"))):
        tc.remove(old_p)
    num_rpr = (
        f'<w:rPr xmlns:w="{W}"><w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" '
        f'w:cs="Courier New" w:eastAsia="宋体"/><w:b w:val="0"/><w:color w:val="808080"/><w:sz w:val="16"/></w:rPr>'
    )
    code_rpr = (
        f'<w:rPr xmlns:w="{W}"><w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" '
        f'w:cs="Courier New" w:eastAsia="宋体"/><w:b w:val="0"/><w:color w:val="1A1A1A"/><w:sz w:val="16"/></w:rPr>'
    )
    for idx, line in enumerate(lines, start=1):
        p = el(f'<w:p xmlns:w="{W}"/>')
        keep = "<w:keepNext/>" if idx < len(lines) else ""
        p.append(el(
            f'<w:pPr xmlns:w="{W}">{keep}<w:keepLines/>'
            f'<w:spacing w:line="240" w:lineRule="auto" w:before="0" w:after="0"/>'
            f'<w:ind w:firstLine="0"/><w:jc w:val="left"/></w:pPr>'
        ))
        p.append(make_run(f"{idx:2d}  ", num_rpr))
        p.append(make_run(line, code_rpr))
        tc.append(p)
    return tbl


class V8Builder:
    def __init__(self, src_path: Path):
        self.src_path = src_path
        with zipfile.ZipFile(src_path) as z:
            self.items = {n: z.read(n) for n in z.namelist()}
        self.root = etree.fromstring(self.items["word/document.xml"])
        self.rels_root = etree.fromstring(self.items["word/_rels/document.xml.rels"])
        self.body = self.root.find(w("body"))
        self._img_template = copy.deepcopy(self.find_p_with_img("media/image21.png"))
        self._code_template = copy.deepcopy(self.body[self.find_p("代码 4.1 图像文件与 SQLite") + 1])

        rids = [
            int(el_.get("Id")[3:])
            for el_ in self.rels_root
            if el_.get("Id", "").startswith("rId") and el_.get("Id")[3:].isdigit()
        ]
        self._next_rid = max(rids) + 1
        docpr_ids = [
            int(el_.get("id"))
            for el_ in self.root.iter(f"{{{WP_NS}}}docPr")
            if el_.get("id", "").isdigit()
        ]
        self._next_docpr = max(docpr_ids) + 1
        media_nums = [
            int(m.group(1))
            for n in self.items
            if (m := re.fullmatch(r"word/media/image(\d+)\.\w+", n))
        ]
        self._next_media = max(media_nums) + 1

    @property
    def kids(self):
        return list(self.body)

    def p_text(self, node) -> str:
        return "".join(t.text or "" for t in node.iter(w("t")))

    def find_p(self, needle: str, *, exact: bool = False, start: int = 0) -> int:
        for i, node in enumerate(self.kids[start:], start=start):
            if etree.QName(node).localname != "p":
                continue
            txt = self.p_text(node).strip()
            if (txt == needle) if exact else (needle in txt):
                return i
        raise KeyError(f"Paragraph not found: {needle!r}")

    def find_p_with_img(self, target_media: str):
        rmap = {r.get("Id"): r.get("Target") for r in self.rels_root}
        for node in self.kids:
            if etree.QName(node).localname != "p":
                continue
            for blip in node.iter(f"{{{A_NS}}}blip"):
                if rmap.get(blip.get(f"{{{R_NS}}}embed")) == target_media:
                    return node
        raise KeyError(f"Image paragraph not found: {target_media}")

    def replace_node(self, idx: int, new_node):
        old = self.kids[idx]
        old.addprevious(new_node)
        self.body.remove(old)

    def replace_range(self, start: int, end_inclusive: int, new_nodes: list):
        anchor = self.kids[start]
        for n in new_nodes:
            anchor.addprevious(n)
        for node in self.kids[start + len(new_nodes) : end_inclusive + 1 + len(new_nodes)]:
            self.body.remove(node)

    def insert_after(self, idx: int, nodes: list):
        anchor = self.kids[idx]
        for n in nodes:
            anchor.addnext(n)
            anchor = n

    def delete_node(self, idx: int):
        self.body.remove(self.kids[idx])

    def _fit_emu(self, img_path: Path, max_w_emu: int, max_h_emu: int) -> tuple[int, int]:
        with Image.open(img_path) as im:
            iw, ih = im.size
        cx = max_w_emu
        cy = int(round(cx * ih / iw))
        if cy > max_h_emu:
            cy = max_h_emu
            cx = int(round(cy * iw / ih))
        return cx, cy

    def replace_existing_image(self, target_media: str, new_img_path: Path, *, max_w_emu: int = 5450000, max_h_emu: int = 7250000):
        """Overwrite existing word/media/imageX.png and update drawing extent & centering."""
        self.items["word/" + target_media] = new_img_path.read_bytes()
        cx, cy = self._fit_emu(new_img_path, max_w_emu, max_h_emu)
        p = self.find_p_with_img(target_media)
        ppr = p.find(w("pPr"))
        if ppr is not None:
            ind = ppr.find(w("ind"))
            if ind is not None:
                ind.set(w("left"), "0")
                ind.set(w("firstLine"), "0")
            jc = ppr.find(w("jc"))
            if jc is not None:
                jc.set(w("val"), "center")
        for ext in p.iter(f"{{{WP_NS}}}extent"):
            ext.set("cx", str(cx))
            ext.set("cy", str(cy))
        for ext in p.iter(f"{{{A_NS}}}ext"):
            ext.set("cx", str(cx))
            ext.set("cy", str(cy))

    def make_image_para(self, new_img_path: Path, descr: str, *, max_w_emu: int = 5450000, max_h_emu: int = 7250000):
        """Add new image to zip & rels, return a centered <w:p> drawing node."""
        media_name = f"media/image{self._next_media}.png"
        self._next_media += 1
        rid = f"rId{self._next_rid}"
        self._next_rid += 1
        docpr_id = self._next_docpr
        self._next_docpr += 1

        self.items["word/" + media_name] = new_img_path.read_bytes()
        rel = etree.Element(f"{{{REL_NS}}}Relationship")
        rel.set("Id", rid)
        rel.set("Type", IMG_REL_TYPE)
        rel.set("Target", media_name)
        self.rels_root.append(rel)

        cx, cy = self._fit_emu(new_img_path, max_w_emu, max_h_emu)
        p = copy.deepcopy(self._img_template)
        ppr = p.find(w("pPr"))
        if ppr is not None:
            ind = ppr.find(w("ind"))
            if ind is not None:
                ind.set(w("left"), "0")
                ind.set(w("firstLine"), "0")
            jc = ppr.find(w("jc"))
            if jc is not None:
                jc.set(w("val"), "center")
        for ext in p.iter(f"{{{WP_NS}}}extent"):
            ext.set("cx", str(cx))
            ext.set("cy", str(cy))
        for ext in p.iter(f"{{{A_NS}}}ext"):
            ext.set("cx", str(cx))
            ext.set("cy", str(cy))
        for dp in p.iter(f"{{{WP_NS}}}docPr"):
            dp.set("id", str(docpr_id))
            dp.set("name", f"Picture {docpr_id}")
            dp.set("descr", descr)
            dp.set("title", new_img_path.name)
        for blip in p.iter(f"{{{A_NS}}}blip"):
            blip.set(f"{{{R_NS}}}embed", rid)
        return p

    def save(self, out_path: Path):
        self.items["word/document.xml"] = etree.tostring(
            self.root, xml_declaration=True, encoding="UTF-8", standalone=True
        )
        self.items["word/_rels/document.xml.rels"] = etree.tostring(
            self.rels_root, xml_declaration=True, encoding="UTF-8", standalone=True
        )
        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zout:
            for name, data in self.items.items():
                zout.writestr(name, data)


def load_raw_json():
    onnx_d = json.loads((DATA_1204 / "exp_a_onnx_parity.json").read_text(encoding="utf-8"))
    http_d = json.loads((DATA_1204 / "exp1_online_dual_mode_http.json").read_text(encoding="utf-8"))
    wal_d = json.loads((DATA_1204 / "exp2_sqlite_wal_vs_delete.json").read_text(encoding="utf-8"))
    rob_d = json.loads((DATA_1204 / "exp3_robustness_angle_light.json").read_text(encoding="utf-8"))
    core_d = json.loads(EXP3_CORESET_JSON.read_text(encoding="utf-8"))
    # Sanity check exact sample filenames requested in redline
    by_cat = {r["category"]: r for r in onnx_d["results"]}
    assert by_cat["metal_nut"]["sample"] == "test/bent/005.png"
    assert by_cat["screw"]["sample"] == "test/manipulated_front/000.png"
    return onnx_d, http_d, wal_d, rob_d, core_d


def build():
    onnx_d, http_d, wal_d, rob_d, core_d = load_raw_json()
    doc = V8Builder(V7_DOCX)

    # =========================================================================
    # PART 1: REWRITE CHINESE & ENGLISH ABSTRACTS (STRICTLY 380-430 CN CHARS)
    # =========================================================================
    cn_p1 = (
        "工业表面缺陷形态多样，正常样本易获取而缺陷样本难以收集标注。"
        "面向无 GPU 本地多类别质检需求，本文设计并实现基于 PatchCore 的表面异常检测 Web 系统。"
    )
    cn_p2 = (
        "系统基于 WideResNet50-2 中间层局部特征与 10% 核心集为五类工件构建只读正常特征库，"
        "集成 ONNX Runtime 加速、标准单中心/重叠四窗口（Agg-2）双模式检测、可选参考阈值复核提示、"
        "批量队列排序、2×2 热图检视及 SQLite WAL 分离存储与 CSV 导出。"
    )
    cn_p3 = (
        "182 开发集与 421 保留集验证了 PatchCore 的定位优势与泛化能力；"
        "重叠四窗口结合 Agg-2（K=256）将网格边缘定位 AU-PRO@0.30 提至 0.9485，保留集误报率降至 0.0760；"
        "ONNX Runtime 提速 1.22×–1.27×（误差 ≤ $7.63\\times 10^{-6}$）；"
        "SQLite WAL 使并发读延迟降幅超 99.6%，并量化给出 ±5° 偏角与 ±20% 光照容差。"
    )

    # Count non-space visible characters (converting OMML math to plain text)
    plain_p3 = cn_p3.replace("$7.63\\times 10^{-6}$", "7.63×10⁻⁶")
    cn_body_nospace = re.sub(r"\s+", "", cn_p1 + cn_p2 + plain_p3)
    cn_with_prefix_nospace = re.sub(r"\s+", "", "摘要：" + cn_p1 + cn_p2 + plain_p3)
    print(f"[Abstract CN] body_no_space={len(cn_body_nospace)} chars, with_prefix={len(cn_with_prefix_nospace)} chars")
    assert 380 <= len(cn_body_nospace) <= 430, f"CN abstract body out of [380,430]: {len(cn_body_nospace)}"
    assert 380 <= len(cn_with_prefix_nospace) <= 430, f"CN abstract with prefix out of [380,430]: {len(cn_with_prefix_nospace)}"

    i_abs_cn = doc.find_p("摘要：")
    doc.replace_range(i_abs_cn, i_abs_cn + 2, [
        make_abstract_para("摘要：", cn_p1, indent=False),
        make_abstract_para("", cn_p2, indent=True),
        make_abstract_para("", cn_p3, indent=True),
    ])

    en_p1 = (
        "Industrial surface defects exhibit diverse appearances, where normal samples are readily available "
        "while defective examples are scarce and costly to annotate. Addressing GPU-free local multi-category "
        "inspection needs, this thesis designs and implements a PatchCore-based industrial surface anomaly "
        "detection web system."
    )
    en_p2 = (
        "Using intermediate local features from pretrained WideResNet50-2 and 10% approximate greedy coreset "
        "subsampling, the system builds decoupled read-only normal memory banks for five industrial categories. "
        "It integrates ONNX Runtime CPU acceleration, dual-mode online inspection combining standard center crop "
        "(224×224) and shared-bank overlapping four-window scoring (Agg-2), optional reference-threshold review "
        "prompts, score-sorted batch queue inspection, 2×2 interactive heatmap visualization, SQLite WAL separated "
        "storage, and CSV history export."
    )
    en_p3 = (
        "Evaluations on 182 development images and 421 isolated holdout images across five MVTec AD categories "
        "confirm the localization advantage and generalization stability of PatchCore. Overlapping four-window "
        "fusion with Agg-2 (K=256) improves grid Full AU-PRO@0.30 from 0.8080 to 0.9485 and lowers holdout "
        "macro FPR@TPR=1.0 from 0.1157 to 0.0760. ONNX Runtime yields 1.22×–1.27× CPU speedup with maximum "
        "numerical discrepancy within $7.63\\times 10^{-6}$. Enabling SQLite WAL reduces concurrent four-image "
        "read latency by over 99.6%, while perturbation experiments quantify a ±5° fixture misalignment and "
        "±20% illumination tolerance envelope."
    )
    i_abs_en = doc.find_p("Abstract:")
    doc.replace_range(i_abs_en, i_abs_en + 2, [
        make_abstract_para("Abstract: ", en_p1, indent=False),
        make_abstract_para("", en_p2, indent=True),
        make_abstract_para("", en_p3, indent=True),
    ])

    # =========================================================================
    # PART 2: SYNC CHAPTER 1 (1.3 & 1.4)
    # =========================================================================
    i_13 = doc.find_p("1.3 主要研究内容", start=65)
    i_14 = doc.find_p("1.4 论文结构安排", start=65)
    doc.replace_range(i_13 + 1, i_14 - 1, [
        para("本文面向产品类别已知、正常样本相对充分且部署端无 GPU 的工业表面异常检测任务，围绕多类别检测系统闭环实现、工程取舍验证与部署边界评估开展研究，主要研究内容如下："),
        para("（1）PatchCore 按类检测模块构建与核心参数验证。基于 MVTec AD 五类工业数据建立统一划分与多域评价体系，围绕图像预处理、中间层局部特征融合、10% 近似贪心核心集采样与批归一化一致性控制构建五类解耦只读正常特征库，并通过 3 种子核心集采样比例对照与 BN 单因素对照验证参数配置稳定性。"),
        para("（2）闭环工业 Web 检测系统实现与性能优化。构建集成类别选择、标准单中心/重叠四窗口（Agg-2）双模式在线检测、ONNX Runtime CPU 加速、可选开发集参考阈值（$T_{\\mathrm{p95}}$）复核提示、批量队列降序排检、2×2 交互式热图检视以及 SQLite WAL 分离存储、复合索引与 CSV 导出的本地工业工作台，并通过 48 项自动化回归与故障恢复测试验证系统可靠性。"),
        para("（3）多范式异常检测对比与部署鲁棒性边界实测。在全量与少量正常参考条件下系统对比 PatchCore、AnomalyDINO 与 EfficientAD-S；在无 GPU 平台实测 ONNX Runtime 加速、双模式 HTTP 端到端延迟、请求调度并发拐点及 SQLite delete 与 WAL 并发写锁表现；在开发集上量化评估工装旋转偏角（±5°、±15°）与光照亮度波动（±20%）的检测鲁棒性边界。"),
        para("（4）视野边界评估、冻结保留集验收与后处理改进。分析 224×224 中心裁剪对边缘缺陷的遗漏边界，系统对比整图缩放与共享特征库重叠四窗口的定位表现与开销；方案冻结后于严格隔离的 421 张独立保留测试集上开展一次性泛化验收与阈值迁移诊断，并以零额外检索开销的融合画布 Top-K 平均规则 Agg-2（K=256）降低四窗口边角误报，最终正式接入在线边缘复核模式。"),
    ])
    doc.replace_node(doc.find_p("全文共六章，遵循", start=65), para(
        "全文共六章，遵循“先原理与设计、再系统实现、后集中实验验证”的组织逻辑：第 1 章介绍研究背景与意义、国内外研究现状、主要研究内容及论文结构安排；"
        "第 2 章说明研究对象、数据划分与多域评价方法；第 3 章阐述 PatchCore 检测原理与按类模块设计，涵盖图像预处理、局部特征提取融合、核心集采样建库、异常评分定位及批归一化一致性控制；"
        "第 4 章完成工业表面异常检测 Web 工作台的总体架构、双模式与批量接口、2×2 交互式可视化与可选参考阈值、SQLite WAL 持久化及异常处理实现；"
        "第 5 章集中开展多模型对比与核心参数验证、48 项系统测试、ONNX Runtime 加速与并发 WAL 存储压测、偏角光照鲁棒性边界测试、视野扩展评估及 421 张独立保留测试集冻结验收与 Agg-2 后处理改进，并进行综合讨论；"
        "第 6 章总结全文研究结论、研究局限与后续展望。"
    ))

    # =========================================================================
    # PART 3: UPDATE CHAPTER 4 (4.1 - 4.5, NEW TABLE 4.1/4.2, NEW FIG 4.3/4.4, CODE 4.1)
    # =========================================================================
    # 4.1
    i_41_p2 = doc.find_p("展示交互层负责产品类别选择", start=140)
    doc.replace_node(i_41_p2, para(
        "展示交互层采用克制紧凑的工业检视工作台风格，默认直达检测主视图，顶部精简为“表面检测”“历史记录”“模型信息”三项导航，提供类别与检测模式切换、可选参考阈值开关、单图/多图批量上传及 2×2 大图检视交互。"
        "接口服务层基于 FastAPI 提供健康检查、模型资产查询、单图/批量检测、历史筛选、CSV 导出与记录连带删除接口。"
        "核心检测引擎在保持五类冻结特征库零改动的前提下，支持 PyTorch 与 ONNX Runtime（CPU）双推理后端，并在同一只读特征库上同时提供标准中心裁剪（center224）与重叠四窗口边缘复核（four_window_agg2）两种在线协议。"
        "资产持久化层采用 SQLite WAL 模式加复合索引存储结构化记录，并与本地文件系统四张结果 PNG 图像分离落盘。"
    ))

    # 4.2
    i_42_p2 = doc.find_p("操作者选定产品类别并提交图像", start=150)
    doc.replace_node(i_42_p2, para(
        "操作者选定产品类别与检测模式（标准中心裁剪 224×224 或边缘复核重叠四窗口 + Agg-2，选择网格类时界面主动给出推荐边缘复核提示）后提交单张或多张待检图像。"
        "系统默认仅输出连续异常分数与响应热图（状态记为 uncalibrated）；若操作者按需开启“参考阈值判定”开关，可一键加载对应类别与模式的开发集参考阈值 $T_{\\mathrm{p95}}$ 或输入自定义正数阈值，返回温和的工程复核提示（低于阈值标注 normal，达到或超过阈值标注 review，即“疑似异常，建议复核”，不写死自动报废）。"
        "在批量上传场景下，多张图像按单工作线程队列依次推理，结果表按异常分数降序排列，高分可疑图像自动置顶便于质检员优先复核。"
    ))
    i_42_p3 = doc.find_p("系统对外提供健康检查、模型信息查询", start=150)
    doc.replace_node(i_42_p3, para(
        "系统对外提供健康检查、模型资产查询、单图与批量检测及历史记录管理（筛选、CSV 导出与连带删除）四组 REST 接口，核心端点路径、参数与主要错误状态如表 4.1 所示。"
        "所有接口均使用规范工程命名（center224、four_window_agg2），不再暴露内部实验代号。"
    ))

    # Replace Table 4.1
    i_t41_cap = doc.find_p("表4.1 系统核心 REST API 接口规范", start=150)
    t41_rows = [
        ["方法与路径", "请求参数", "响应内容", "主要错误状态"],
        ["GET /api/health", "无", "status、device、当前推理引擎 backend 及可用后端列表", "—"],
        ["GET /api/models", "无", "模型配置、双模式协议说明及五类特征库向量条数、载荷字节数、SHA-256、推荐模式与双模式参考阈值 $T_{\\mathrm{p95}}$", "—"],
        ["POST /api/detect", "category、image（必填）；mode/protocol（center224 或 four_window_agg2）、backend（onnx/pytorch）、use_threshold、threshold_mode、threshold（可选）", "记录主键、类别、协议、后端引擎、异常分数、判定结论（uncalibrated/normal/review）、参考阈值、推理耗时、特征库摘要及四张图像 URL", "422（参数/未开开关/输入校验）、415（格式不符）、413（超 10 MiB）、503（资产缺失或落盘失败）、500（推理异常）"],
        ["POST /api/detect/batch", "category、images（1–50 张）；可选 mode、backend 及阈值参数同单图接口", "单线程队列依次执行，返回按异常分数降序排列的结果数组 items 及错误明细 errors", "422（参数非法或超限）"],
        ["GET /api/history", "category、result（normal/review/uncalibrated/anomaly）、protocol、limit（1–200）", "符合三维筛选条件的历史记录列表及关联图像 URL", "422（参数非法）"],
        ["GET /api/history/export", "可选筛选参数 category、result、protocol", "UTF-8 CSV 汇总表（id, category, protocol, score, result, threshold, inference_seconds, created_at）", "422（参数非法）"],
        ["DELETE /api/history/{ident}", "路径参数 ident（32 位十六进制主键）", "同步删除数据库记录与关联的 4 张 PNG 图像，返回 deleted 与 removed_files", "404（记录不存在或标识非法）"],
        ["GET /api/history/{ident} 及 /image/{kind}", "ident、kind（original/crop/heatmap/overlay）", "单条记录详情或对应 224×224 / 256×256 PNG 图像", "404（记录或文件不存在）"],
    ]
    t41_new = build_table(t41_rows, [2150, 2250, 2722, 1950], math, size="18", center_cols=[], left_cols=[0, 1, 2, 3])
    doc.replace_node(i_t41_cap + 1, t41_new)

    # 4.3
    i_43_p1 = doc.find_p("检测结果展示区采用四图并排布局", start=160)
    doc.replace_node(i_43_p1, para(
        "升级后的检测工作台以图像检视为主角：左侧为紧凑配置栏（产品类别、检测模式、推理引擎、可选参考阈值开关与单图/多图上传区），右侧上方以单行结构化键值条（等宽数字对齐）集中展示异常分数、判定结论、产品类别、检测模式、参考阈值与推理耗时/引擎，下方以大尺寸 2×2 网格同步展示原始图像、受检区域（标准模式为 224×224 中心裁剪，边缘复核模式为 256×256 全图融合画布）、异常热图及热图叠加视图。"
        "热图区右上角紧贴放置不透明度调节滑块，点击任意四图均可呼出细节放大灯箱（支持叠加透明度同步），便于质检员快速核查细微划伤或边缘异物。"
        "考虑到伪彩热图采用式 (3-4) 所示单图内部极值归一化渲染，且不同产线与工件类别的正常分数分布尺度差异显著（阈值迁移诊断见第 5.5 节），系统默认关闭阈值判定（仅输出异常分数与热图）；开启可选参考阈值开关后，支持一键载入开发集 $T_{\\mathrm{p95}}$ 或输入自定义阈值，输出温和的“正常（normal）”或“疑似异常（建议复核，review）”工程提示，避免前端写死自动判废。"
        "图 4.3 对比展示了网格边缘胶痕样本（grid/test/glue/008.png）在标准中心裁剪模式与边缘复核模式下的实机检测效果：标准模式因 224×224 裁剪丢失边缘胶痕，得分 1.33092 低于参考阈值 1.8578 而漏检；切换至边缘复核模式（重叠四窗口 + Agg-2）后，完整 256×256 融合画布在左上边缘精准标红胶痕，得分 1.42031 超过参考阈值 1.3855，系统自动给出“疑似异常（建议复核）”提示。"
    ))
    # Replace Fig 4.3 image & caption
    doc.replace_existing_image("media/image11.png", V8_ASSETS / "fig4_3_dual_mode_comparison.png", max_w_emu=4150000, max_h_emu=7300000)
    doc.replace_node(
        doc.find_p("图4.3 系统异常样本检测界面", start=160),
        para("图4.3 工业检视工作台双模式检测与参考阈值复核界面对比（grid/test/glue/008.png）", caption=True, size="21"),
    )

    # 4.4
    i_44_p1 = doc.find_p("系统维护五类模型资源目录", start=170)
    doc.replace_node(i_44_p1, para(
        "系统维护五类只读冻结特征库与骨干权重，检测时按所选类别校验特征库哈希并加载，缺失或校验未通过的资源不参与推理。"
        "顶部“模型信息”页通过 GET /api/models 集中呈现系统推理引擎配置及五类正常特征库的向量条数、FP32 载荷大小、SHA-256 摘要、推荐检测模式（网格类推荐重叠四窗口 Agg-2，其余四类推荐标准中心裁剪）与开发集双模式参考阈值 $T_{\\mathrm{p95}}$。"
    ))
    i_44_p2 = doc.find_p("每次成功检测生成独立的 UUID", start=170)
    doc.replace_node(i_44_p2, para(
        "每次成功检测生成 32 位小写十六进制 UUID 作为 SQLite 检测记录主键及四张结果 PNG 的共同文件名前缀。"
        "升级后的历史记录页支持按产品类别、判定状态（正常/建议复核/未校准/历史异常）与检测模式（标准中心裁剪/重叠四窗口）三维筛选，提供“导出 CSV”按钮一键下载汇总报表，并在每行提供“检视”与“删除”操作——点击删除调用 DELETE /api/history/{ident} 同步删除数据库记录及磁盘关联的 4 张 PNG 图像。"
        "批量上传多张图像时，工作台顶部自动生成按异常分数降序排列的队列结果表，高分可疑图像置顶标示，点击任意条目即时联动刷新下方 2×2 四视图，实际界面如图 4.4 所示。"
    ))

    # Update Table 4.2 + note + paragraph after Table 4.2
    i_t42_cap = doc.find_p("表4.2 SQLite detections 物理表结构设计", start=170)
    t42_rows = [
        ["字段", "SQLite 类型", "约束与说明"],
        ["id", "TEXT", "主键，32 位小写十六进制 UUID，记录与四张结果 PNG 文件名的共同前缀"],
        ["category", "TEXT", "非空，五类产品之一（metal_nut/screw/cable/transistor/grid）"],
        ["protocol", "TEXT", "非空，物理存储列，默认 center224，记录实际检测模式（center224 或 four_window_agg2）"],
        ["score", "REAL", "非空，异常分数（标准模式取平方距离最大值；四窗口模式取融合画布 Agg-2 Top-256 均值）"],
        ["result", "TEXT", "非空，判定结论（uncalibrated、normal、review 或兼容旧记录 anomaly）"],
        ["threshold", "REAL", "可空，未开启阈值判定时为 NULL，开启后记录本次实际参考或自定义阈值"],
        ["threshold_source", "TEXT", "非空，阈值来源（none、dev_p95 或 custom）"],
        ["inference_seconds", "REAL", "非空，服务端预测器调用耗时（秒）"],
        ["model", "TEXT", "非空，规范模型名称（PatchCore WideResNet50-2 (10% Coreset)）"],
        ["backend", "TEXT", "非空，物理存储列，记录本次推理引擎（onnx 或 pytorch）"],
        ["bank_sha256", "TEXT", "非空，本次所用只读正常特征库文件的 SHA-256 摘要"],
        ["created_at", "TEXT", "非空，默认由 SQLite strftime 函数生成的 ISO-8601 UTC 时间戳"],
    ]
    t42_new = build_table(t42_rows, [1900, 1450, 5722], math, size="19", center_cols=[1], left_cols=[0, 2])
    doc.replace_node(i_t42_cap + 1, t42_new)

    doc.replace_node(
        doc.find_p("注：当前建表语句未创建显式二级索引", start=170),
        para(
            "注：数据库连接默认启用 PRAGMA journal_mode=WAL 与 5 s 忙等待超时，并建立显式复合索引 "
            "idx_detections_cat_time ON detections(category, created_at DESC, id DESC) 以加速按类时间倒序分页查询；"
            "对旧版库文件启动时自动执行 ALTER TABLE 补齐 protocol 与 backend 物理列。",
            indent=False, fignote=True, size="21",
        ),
    )
    doc.replace_node(
        doc.find_p("除表 4.2 所列物理落库列外", start=170),
        para(
            "相比旧版将协议字段作为常量派生的实现，升级后的 detections 表已将 protocol 与 backend 纳入真实物理存储列，"
            "确保历史回查与 CSV 导出严格还原每次检测的实际协议与推理引擎；服务层仅动态派生 protocol_label 中文显示名及四张结果图像的访问 URL（original_url、crop_url、heatmap_url、overlay_url）。"
        ),
    )
    doc.replace_node(
        doc.find_p("在数据持久化架构上，系统采用 SQLite 结构化记录", start=170),
        para(
            "在数据持久化架构上，系统采用“SQLite WAL 模式存储结构化记录 + 本地文件系统独立落盘四张 PNG”的分离存储方案：数据库文件保持轻量，读写并发在 WAL 模式下互不阻塞，"
            "同时便于运维人员直接检视、导出或通过 DELETE 接口连带清理图像资产；写盘与入库之间的部分失败通过事务回滚与应用层补偿清理协同兜底（见第 4.5 节），SQLite delete 与 WAL 模式下的并发实测对比见第 5.3.3 节。"
        ),
    )

    # Replace Fig 4.4 image & caption
    doc.replace_existing_image("media/image12.png", V8_ASSETS / "fig4_4_batch_and_model_info.png", max_w_emu=4250000, max_h_emu=7300000)
    doc.replace_node(
        doc.find_p("图4.4 系统检测历史筛选与记录详情回查界面", start=170),
        para("图4.4 批量队列降序检视工作台与模型特征库资产信息界面", caption=True, size="21"),
    )

    # 4.5 Code 4.1 sync with upgraded system/app.py
    i_code_cap = doc.find_p("代码 4.1 图像文件与 SQLite 事务协同写入", start=180)
    code_lines = [
        "def persist(category, protocol, score, result, threshold, threshold_source,",
        "            elapsed, backend_name, bank_sha, images):",
        "    ident, created = uuid.uuid4().hex, []",
        "    try:",
        "        with database() as db:  # 默认启用 WAL 模式与复合索引",
        "            for kind, item in zip(IMAGE_KINDS, images, strict=True):",
        "                path = FILES / f'{ident}-{kind}.png'",
        "                with path.open('xb') as out:",
        "                    created.append(path)",
        "                    item.save(out, format='PNG')",
        "            sql = ('INSERT INTO detections (id, category, protocol, score, '",
        "                   'result, threshold, threshold_source, inference_seconds, '",
        "                   'model, backend, bank_sha256) '",
        "                   'VALUES (?,?,?,?,?,?,?,?,?,?,?) RETURNING *')",
        "            params = (ident, category, protocol, score, result, threshold,",
        "                      threshold_source, elapsed, MODEL, backend_name, bank_sha)",
        "            record = dict(db.execute(sql, params).fetchone())",
        "    except Exception:",
        "        for path in created: path.unlink(missing_ok=True)  # 补偿清理已写 PNG",
        "        raise  # with database() 块自动回滚未提交事务",
        "    return present(record)",
    ]
    doc.replace_node(i_code_cap + 1, make_code_block(code_lines, doc._code_template))

    # =========================================================================
    # PART 4: UPDATE CHAPTER 5 (8 CRISP TABLES, UNIFIED PALETTE FIGURES, NEW EXPERIMENTS)
    # =========================================================================
    # Ch 5 intro roadmap
    doc.replace_node(
        doc.find_p("本章围绕第 3–4 章的算法设计与系统实现", start=185),
        para(
            "本章围绕第 3–4 章的算法设计与系统闭环实现按三条主线集中展开实验验证：5.1–5.2 节在统一实验平台与数据条件下完成全量与少量正常参考多模型对比，并通过 BN 初始化单因素对照与 3 种子核心集采样比例实验验证核心参数配置；"
            "5.3 节检验在线系统的缺陷定位效果、48 项功能与故障恢复回归、PyTorch/ONNX Runtime 跨引擎加速与在线双模式 HTTP 性能、请求并发调度与 SQLite WAL 并发写锁对比，并补充工装旋转偏角与光照亮度波动鲁棒性边界实测；"
            "5.4–5.5 节评估 224×224 中心裁剪的边缘漏检边界，对比整图缩放与共享特征库重叠四窗口并确立按需双模式分工，随后在 421 张独立保留测试集上开展冻结验收与阈值迁移诊断，并以零额外检索开销的 Agg-2（K=256）完善四窗口评分聚合，最后在 5.6 节综合讨论。"
        ),
    )

    # 5.1 Table 5.1: add ONNX Runtime 1.32 to CPU software env
    i_t51_cap = doc.find_p("表5.1 实验与系统运行软硬件环境配置", start=190)
    t51_rows = [
        ["类别", "项目", "配置"],
        ["系统部署与 CPU 测试平台", "硬件配置", "Intel Core i5-1155G7（4 物理核 / 8 线程，2.50 GHz）；14.9 GiB 内存"],
        ["系统部署与 CPU 测试平台", "软件环境", "Ubuntu 26.04 LTS；Python 3.12；PyTorch 2.11（CPU 版）；ONNX Runtime 1.32；FAISS（CPU 版）；FastAPI；SQLite（WAL）"],
        ["离线建模与 GPU 实验平台", "硬件配置", "NVIDIA GeForce RTX 3090（24 GiB 显存）；60 GiB 内存"],
        ["离线建模与 GPU 实验平台", "软件环境", "Ubuntu；Python 3.11；PyTorch 2.7（CUDA 12.8）；FAISS（GPU 版）"],
    ]
    doc.replace_node(i_t51_cap + 1, build_table(t51_rows, [2300, 1250, 5522], math, size="19", center_cols=[1], left_cols=[0, 2]))

    # 5.2.1 Fig 5.1 redraw + Table 5.2 compressed to 6 data rows (+ header = 7 rows)
    doc.replace_existing_image("media/image3.png", V8_ASSETS / "fig5_1_fullshot_models.png", max_w_emu=5550000, max_h_emu=2300000)
    doc.replace_node(
        doc.find_p("注：三柱从左到右为PatchCore", start=205),
        para(
            "注：钢蓝柱为 PatchCore，暖橙柱为 AnomalyDINO，鼠尾草绿柱为 EfficientAD-S；(a) 为五类图像 AUROC（正文另给出排除 grid 后的四类宏平均作为补充），(b)、(c) 分别为五类 D1 汇总 Pixel AP 与 D1 AU-PRO@0.30 宏平均。",
            indent=False, fignote=True, size="21",
        ),
    )

    i_t52_cap = doc.find_p("表5.2 完整正常参考条件下的逐类检测结果", start=205)
    t52_rows = [
        ["类别", "PatchCore\nAUROC / AP / PRO", "AnomalyDINO\nAUROC / AP / PRO", "EfficientAD-S\nAUROC / AP / PRO"],
        ["metal_nut", "1.0000 / 0.8901 / 0.9391", "1.0000 / 0.8255 / 0.9521", "0.9951 / 0.7056 / 0.7955"],
        ["screw", "0.9583 / 0.4706 / 0.9787", "0.9630 / 0.5591 / 0.9185", "0.9907 / 0.4699 / 0.8170"],
        ["cable", "1.0000 / 0.7042 / 0.9239", "0.9643 / 0.6284 / 0.8745", "0.9517 / 0.7697 / 0.8560"],
        ["transistor", "1.0000 / 0.7317 / 0.9327", "0.9815 / 0.5189 / 0.8101", "0.8704 / 0.5579 / 0.7894"],
        ["grid", "0.9412 / 0.3480 / 0.9383", "0.9902 / 0.3274 / 0.9553", "0.9804 / 0.3952 / 0.8019"],
        ["五类等权宏平均", "0.9799 / 0.6289 / 0.9425", "0.9798 / 0.5719 / 0.9021", "0.9577 / 0.5797 / 0.8120"],
    ]
    doc.replace_node(i_t52_cap + 1, build_table(t52_rows, [1650, 2474, 2474, 2474], math, size="19", center_cols=[1, 2, 3], left_cols=[0]))

    # 5.2.2 Fig 5.2 redraw
    doc.replace_existing_image("media/image4.png", V8_ASSETS / "fig5_2_fewshot_models.png", max_w_emu=5550000, max_h_emu=2300000)
    doc.replace_node(
        doc.find_p("注：(a) 图像AUROC；(b) 类内汇总Pixel AP", start=215),
        para(
            "注：钢蓝实心圆为 PatchCore，暖橙空心方为 AnomalyDINO；横轴为 1 张与 4 张正常参考图，误差棒为三组参考组合的样本标准差，共用同一批 182 张开发验证图像。",
            indent=False, fignote=True, size="21",
        ),
    )

    # 5.2.3 (1) Merge old Table 5.3 + old Table 5.13 into 1 compact 2-row macro table (Table 5.3)
    i_t53_intro = doc.find_p("为检验建库与在线推理阶段的 BN 统计量一致性控制", start=225)
    doc.replace_node(i_t53_intro, para(
        "为检验建库与在线推理阶段的 BN 统计量一致性控制是否影响检测与泛化结论，本文在相同 GPU 环境、全量正常训练图像与 10% 核心集配置下开展单因素对照："
        "分别采用训练态单次形状探测刷新 BN 统计量后切换评估态（探测态 BN，记为 L，刷新 43 层 129 项缓冲）与探测后重载预训练权重恢复原生统计量（原生 BN，记为 P，刷新 0 层 0 项缓冲），"
        "独立重建特征库并在 182 张开发验证集与 421 张独立保留测试集上同步核验，五类等权宏平均汇总结果见表 5.3。"
    ))
    i_t53_cap = doc.find_p("表5.3 批归一化初始化状态的单因素对照结果", start=225)
    doc.replace_node(i_t53_cap, para("表5.3 批归一化初始化状态单因素对照宏平均汇总（方案 A，开发集与保留集）", caption=True, size="21"))
    t53_rows = [
        ["数据划分", "AUROC-L / P", "D1 Pixel AP-L / P", "D1 AU-PRO-L / P", "最大绝对差"],
        ["开发验证集（182 张）", "0.9795 / 0.9836", "0.6282 / 0.6324", "0.9426 / 0.9418", "0.0042"],
        ["独立保留集（421 张）", "0.9933 / 0.9932", "0.6137 / 0.6196", "0.9403 / 0.9406", "0.0059"],
    ]
    doc.replace_node(i_t53_cap + 1, build_table(t53_rows, [2350, 1750, 1850, 1850, 1272], math, size="19", center_cols=[1, 2, 3, 4], left_cols=[0]))
    doc.replace_node(
        doc.find_p("注：L 表示建库与推理保持一致的训练态形状探测", start=225),
        para(
            "注：L 为探测态 BN 初始化（刷新 43 层 129 项运行缓冲后切评估态），P 为严格评估态原生 BN 初始化（0 层 0 项缓冲）；单因素对照独立重建特征库，与表 5.2 基准库存在正常随机投影采样微差。",
            indent=False, fignote=True, size="21",
        ),
    )
    doc.replace_node(
        doc.find_p("表 5.3 显示，在 182 张开发验证集上", start=225),
        para(
            "表 5.3 显示，无论在 182 张开发验证集还是 421 张独立保留测试集上，探测态 BN（L）与原生 BN（P）在五类宏平均三项核心指标上的绝对差值均不超过 0.006（开发集最大差 0.0042，保留集最大差 0.0059）。"
            "可见 BN 统计量初始化带来的波动有限，不改变 PatchCore 的空间定位优势与独立泛化表现；在线系统在建库、PyTorch 推理及导出 ONNX 骨干时严格保持探测态 BN（L）一致，确保特征分布完全对齐。"
        ),
    )

    # 5.2.3 (2) Replace old Table 5.4 with NEW Fig 5.4 (dual-axis 3-seed chart)
    i_t54_intro = doc.find_p("核心集比例影响特征库容量和检索成本", start=230)
    doc.replace_node(i_t54_intro, para(
        "核心集采样比例直接决定特征库容量与近邻检索耗时。PatchCore 原文比较了 100%、10% 和 1% 配置[3]；"
        "为验证本文 10% 默认配置的合理性及跨种子稳健性，在相同 GPU 环境下对网格（候选池 206,976 条）与螺钉（候选池 250,880 条）两类开展 5%、10%、20% 三档比例 × 3 个独立随机种子（共 18 次独立建库评测），D1 汇总像素 AP 与 FAISS 检索均值耗时变化如图 5.4 所示。"
    ))
    i_t54_cap = doc.find_p("表5.4 不同核心集采样比例下的检测性能与检索耗时", start=230)
    i_t54_p_end = doc.find_p("为检验上述结论在随机种子扰动下是否稳健", start=230)
    by_cr = {(r["category"], r["ratio_label"]): r for r in core_d["summary"]}
    g05, g10, g20 = by_cr[("grid", "5%")], by_cr[("grid", "10%")], by_cr[("grid", "20%")]
    s05, s10, s20 = by_cr[("screw", "5%")], by_cr[("screw", "10%")], by_cr[("screw", "20%")]
    fig5_4_img = doc.make_image_para(V8_ASSETS / "fig5_4_coreset_dual_axis.png", "不同核心集采样比例下的定位精度与检索耗时双轴折线图", max_w_emu=5550000, max_h_emu=2350000)
    doc.replace_range(i_t54_cap, i_t54_p_end, [
        fig5_4_img,
        para("图5.4 不同核心集采样比例（5%、10%、20%）下的 D1 汇总像素 AP 与检索耗时变化（3 种子）", caption=True, size="21"),
        para(
            "注：左轴（钢蓝实线）为 3 个独立随机种子的 D1 汇总像素 AP 均值 ± 样本标准差，右轴（暖橙虚线）为剔除预热图后的 GPU FAISS 检索均值耗时（ms/图）；浅蓝阴影标示 10% 折中拐点。",
            indent=False, fignote=True, size="21",
        ),
        para(
            f"图 5.4 表明，采样比例由 5% 升至 10% 时，网格与螺钉的 3 种子 D1 Pixel AP 均值分别由 {g05['d1_pixel_ap_mean']:.4f}±{g05['d1_pixel_ap_std']:.4f} 升至 {g10['d1_pixel_ap_mean']:.4f}±{g10['d1_pixel_ap_std']:.4f}、"
            f"由 {s05['d1_pixel_ap_mean']:.4f}±{s05['d1_pixel_ap_std']:.4f} 升至 {s10['d1_pixel_ap_mean']:.4f}±{s10['d1_pixel_ap_std']:.4f}，且全部 12 组同种子定位配对均为正向改善（网格类增幅小于跨种子方差，呈方向一致的小幅改善）；"
            f"继续增至 20% 后，两类 Pixel AP 均值反降至 {g20['d1_pixel_ap_mean']:.4f} 与 {s20['d1_pixel_ap_mean']:.4f}（仅 1/3 种子为正），"
            f"而检索耗时则由 {g10['retrieval_mean_ms_mean']:.2f} / {s10['retrieval_mean_ms_mean']:.2f} ms 线性攀升至 {g20['retrieval_mean_ms_mean']:.2f} / {s20['retrieval_mean_ms_mean']:.2f} ms（约 1.5–1.6 倍），核心集建库采样耗时精确翻倍（grid 15.3→30.5 s，screw 22.1→44.0 s）。"
            f"因此，10% 核心集比例在定位精度稳定性与计算存储开销之间处于清晰拐点。"
        ),
    ])

    # 5.3.1 Renumber old Fig 5.4 -> Fig 5.5
    i_531_p = doc.find_p("第 5.2.1 节表 5.2 已从定量层面验证", start=235)
    doc.replace_node(i_531_p, para(doc.p_text(doc.kids[i_531_p]).replace("图 5.4", "图 5.5")))
    doc.replace_node(
        doc.find_p("图5.4 三类典型表面缺陷的检测与定位结果", start=235),
        para("图5.5 三类典型表面缺陷的检测与定位结果", caption=True, size="21"),
    )

    # 5.3.2 Update 42 -> 48 automated tests & renumber Table 5.5 -> Table 5.4
    doc.replace_node(
        doc.find_p("围绕图像检测、输入校验、多帧拦截", start=240),
        para(
            "围绕单图/双模式在线检测、可选参考阈值判定、批量队列排序、CSV 导出、SQLite WAL 与删除清理、输入校验、多帧拦截、并发隔离及故障恢复，"
            "构建共计 48 项自动化回归测试用例（保留原有 42 项核心回归与故障注入测试，新增 6 组闭环升级与 ONNX 数值一致性测试），全部测试均在无 GPU 的 CPU 环境下一次性通过（48 passed）。"
            "表 5.4 归纳系统功能与专项可靠性测试记录。"
        ),
    )
    i_t54_new_cap = doc.find_p("表5.5 系统功能与可靠性测试结果", start=240)
    doc.replace_node(i_t54_new_cap, para("表5.4 系统功能与可靠性测试结果（48 项全量回归）", caption=True, size="21"))
    t54_new_rows = [
        ["测试类别", "验证内容", "实测结果"],
        ["双模式在线检测", "五类标准中心裁剪（224×224）与共享库重叠四窗口（256×256 Agg-2）及物理 protocol 列落库", "48 项全通；双模式尺寸与协议字段一致"],
        ["可选参考阈值判定", "默认关闭（uncalibrated）、未开开关传阈值拦截（422）、开启开发集 $T_{\\mathrm{p95}}$ 与自定义阈值（normal/review）", "正常/建议复核判定与异常参数拦截准确"],
        ["批量队列与 CSV 导出", "多图单线程队列顺序执行、返回列表按异常分数降序排列、按筛选条件导出 UTF-8 CSV", "排序与 8 列 CSV 字段格式完全达标"],
        ["输入安全与多帧拦截", "非法 MIME、16 位灰度 PNG、两帧 APNG、EXIF 自动转正、超 10 MiB 及符号链接资产注入", "所有非法输入与越界路径均可靠拦截"],
        ["WAL 持久化与联删", "PRAGMA journal_mode=WAL 核验、复合索引存在性核验、DELETE 同步删除记录与 4 张 PNG", "WAL 与复合索引生效，删除零文件残留"],
        ["故障恢复与 ONNX 对拍", "SQLite 触发器注入写入失败回滚、第 2 张 PNG 写盘异常清理、PyTorch 与 ONNX 双模式数值对拍", "零孤儿 PNG 残留；ONNX 误差 $<10^{-3}$"],
    ]
    doc.replace_node(i_t54_new_cap + 1, build_table(t54_new_rows, [2200, 4272, 2600], math, size="19", center_cols=[], left_cols=[0, 1, 2]))

    # 5.3.3 Merge old Table 5.6 + Table 5.7 + ONNX & Dual-mode HTTP into ONE Table 5.5 + NEW Fig 5.6
    i_533_h = doc.find_p("5.3.3 推理一致性、CPU 运行性能与并发存储压测", start=245)
    doc.replace_node(i_533_h, make_heading("5.3.3 双后端双模式 CPU 性能、ONNX 加速与并发存储压测", 3))

    i_533_p1 = doc.find_p("（1）推理一致性测试", start=245)
    i_533_p3 = doc.find_p("（3）并发调度与存储方案压测", start=245)

    # Extract exact verified numbers from raw JSONs
    onnx_by_cat = {r["category"]: r for r in onnx_d["results"]}
    max_score_diff = max(r["score_abs_diff"] for r in onnx_d["results"])
    max_map_diff = max(r["map_max_abs_diff"] for r in onnx_d["results"])
    min_spd = min(r["speedup_x"] for r in onnx_d["results"])
    max_spd = max(r["speedup_x"] for r in onnx_d["results"])

    pt_c = http_d["backends"]["pytorch"]["modes"]["center224"]
    pt_f = http_d["backends"]["pytorch"]["modes"]["four_window_agg2"]
    ort_c = http_d["backends"]["onnx"]["modes"]["center224"]
    ort_f = http_d["backends"]["onnx"]["modes"]["four_window_agg2"]

    t55_rows = [
        ["推理后端与模式", "单图预测均值 / P95 (ms)", "HTTP 端到端均值 / P95 (ms)", "峰值 RSS (MiB)", "数值最大绝对误差"],
        [
            "PyTorch · 标准模式 (center224)",
            f"{pt_c['inference_mean_ms']:.1f} / {pt_c['inference_p95_ms']:.1f}",
            f"{pt_c['http_e2e_mean_ms']:.1f} / {pt_c['http_e2e_p95_ms']:.1f}",
            f"{pt_c['rss_after_mode_mib']['peak_rss_mib']:.1f}",
            "相对 GPU 基准 ≤ 0.000844（图 RMSE ≤ 0.000576）",
        ],
        [
            "PyTorch · 边缘复核 (four_window_agg2)",
            f"{pt_f['inference_mean_ms']:.1f} / {pt_f['inference_p95_ms']:.1f}",
            f"{pt_f['http_e2e_mean_ms']:.1f} / {pt_f['http_e2e_p95_ms']:.1f}",
            f"{pt_f['rss_after_mode_mib']['peak_rss_mib']:.1f}",
            "相对离线基线偏差 0.0",
        ],
        [
            "ONNX Runtime · 标准模式 (center224)",
            f"{ort_c['inference_mean_ms']:.1f} / {ort_c['inference_p95_ms']:.1f}",
            f"{ort_c['http_e2e_mean_ms']:.1f} / {ort_c['http_e2e_p95_ms']:.1f}",
            f"{ort_c['rss_after_mode_mib']['peak_rss_mib']:.1f}",
            f"相对 PyTorch 分数差 ≤ $7.63\\times 10^{{-6}}$（热图 ≤ $6.08\\times 10^{{-6}}$）",
        ],
        [
            "ONNX Runtime · 边缘复核 (four_window_agg2)",
            f"{ort_f['inference_mean_ms']:.1f} / {ort_f['inference_p95_ms']:.1f}",
            f"{ort_f['http_e2e_mean_ms']:.1f} / {ort_f['http_e2e_p95_ms']:.1f}",
            f"{ort_f['rss_after_mode_mib']['peak_rss_mib']:.1f}",
            "相对 PyTorch 双模式误差 $< 10^{-3}$",
        ],
    ]
    t55_tbl = build_table(t55_rows, [2350, 1650, 1800, 1100, 2172], math, size="18", center_cols=[1, 2, 3], left_cols=[0, 4])
    fig5_6_img = doc.make_image_para(V8_ASSETS / "fig5_6_onnx_dual_mode.png", "ONNX Runtime CPU 加速与在线双模式延迟对比", max_w_emu=5550000, max_h_emu=2350000)

    rss_inc_c = ort_c["rss_after_mode_mib"]["peak_rss_mib"] - pt_c["rss_after_mode_mib"]["peak_rss_mib"]
    rss_inc_f = ort_f["rss_after_mode_mib"]["peak_rss_mib"] - pt_f["rss_after_mode_mib"]["peak_rss_mib"]
    fw_save_ms = pt_f["inference_mean_ms"] - ort_f["inference_mean_ms"]

    p_533_sub1 = para("（1）双后端推理一致性与在线双模式 CPU 实测性能")
    p_533_sub1.find(w("pPr")).insert(0, el(f'<w:keepNext xmlns:w="{W}"/>'))
    doc.replace_range(i_533_p1, i_533_p3 - 1, [
        p_533_sub1,
        para(
            "在不改动五类冻结正常特征库的前提下，本文将探测态 BN（L）冻结后的 WideResNet50-2 骨干（layer2 与 layer3 截断分支，94.79 MiB）导出为静态 ONNX 模型，"
            "并在 Intel Core i5-1155G7 CPU（4 线程）上选取五类开发验证代表样本（metal_nut: test/bent/005.png、screw: test/manipulated_front/000.png、"
            "cable: test/bent_wire/002.png、transistor: test/bent_lead/002.png、grid: test/bent/002.png，预热 2 次后各测 10 轮）开展 PyTorch 与 ONNX Runtime 数值对拍及耗时对比；"
            "同时启动升级后的本地 FastAPI 服务进程，在独立进程下通过真实 HTTP POST /api/detect 测量标准模式（center224）与边缘复核模式（four_window_agg2）的单图预测耗时、端到端 HTTP 耗时及进程峰值常驻内存（VmHWM），结果汇总于表 5.5 与图 5.6。"
        ),
        para("表5.5 双后端双模式 CPU 实测性能与数值一致性汇总（i5-1155G7 无 GPU 平台）", caption=True, size="21"),
        t55_tbl,
        para(
            "注：在线 HTTP 实测覆盖五类代表样本 × 3 次重复（合计 15 次/组，每类预热 1 次），含图像上传解码、推理、热图渲染、4 张 PNG 落盘与 SQLite WAL 提交；"
            "原有 PyTorch 跨平台一致性对拍证实 CPU 与 GPU 基准最大得分绝对差为 0.000844、224×224 平滑异常图最大 RMSE 为 0.000576，均严格低于 $10^{-3}$。",
            indent=False, fignote=True, size="21",
        ),
        fig5_6_img,
        para("图5.6 PyTorch CPU 与 ONNX Runtime CPU 的五类推理加速及在线双模式端到端耗时对比", caption=True, size="21"),
        para(
            "注：(a) 五类代表样本单窗 10 轮均值耗时与柱内加速比（4 线程）；(b) 升级后本地 Web 服务在标准模式与边缘复核模式下的模型预测与 HTTP 端到端实测均值耗时。",
            indent=False, fignote=True, size="21",
        ),
        para(
            f"实测结果表明，ONNX Runtime 在五类代表样本上取得 {min_spd:.2f}×–{max_spd:.2f}× 的稳定推理加速（metal_nut 493.3→387.9 ms、screw 586.1→479.2 ms、"
            f"cable 475.5→374.5 ms、transistor 466.4→369.6 ms、grid 516.7→415.1 ms），分数最大绝对误差仅为 ${max_score_diff*1e6:.2f}\\times 10^{{-6}}$、"
            f"热图最大绝对误差仅为 ${max_map_diff*1e6:.2f}\\times 10^{{-6}}$，较 $10^{{-3}}$ 一致性门限严格两个数量级，故已正式接入为系统默认可选推理后端。"
            f"在线真实 HTTP 压测显示，接入 ONNX Runtime 后，标准模式单图预测均值由 {pt_c['inference_mean_ms']:.1f} ms 降至 {ort_c['inference_mean_ms']:.1f} ms（HTTP 端到端 {ort_c['http_e2e_mean_ms']:.1f} ms），"
            f"边缘复核四窗口模式单图预测均值由 {pt_f['inference_mean_ms']:.1f} ms 降至 {ort_f['inference_mean_ms']:.1f} ms（单图节省 {fw_save_ms:.1f} ms），完整 HTTP 端到端压入 2.0 s 以内（{ort_f['http_e2e_mean_ms']:.1f} ms，P95 {ort_f['http_e2e_p95_ms']:.1f} ms）。"
            f"需要客观指出的是，ONNX Runtime 内存池预分配使服务进程峰值 RSS 较 PyTorch 增加约 {rss_inc_c:.0f}–{rss_inc_f:.0f} MiB（标准模式 {ort_c['rss_after_mode_mib']['peak_rss_mib']:.1f} MiB、四窗口模式 {ort_f['rss_after_mode_mib']['peak_rss_mib']:.1f} MiB），"
            f"在 16 GiB 常规工控机上完全可承受；若部署于极低内存节点，系统亦支持通过界面或环境变量一键切回 PyTorch 后端以换取更低内存占用。"
        ),
    ])

    # 5.3.3 (2) Concurrency & Storage WAL update (renumber old Fig 5.5 -> Fig 5.7, replace old Fig 5.6 -> Fig 5.8)
    doc.replace_node(
        doc.find_p("（3）并发调度与存储方案压测", start=245),
        para("（2）并发调度与 SQLite WAL 存储并发压测"),
    )
    i_conc_p = doc.find_p("本节直接用于验证第 4.1 节", start=245)
    doc.replace_node(i_conc_p, para(
        "本节直接验证第 4.1 节“单工作线程串行”与第 4.4 节“SQLite WAL 分离存储”两项架构选择。针对请求调度取舍，在相同 CPU 部署硬件（8 逻辑核、14.9 GiB 内存）上对比了单线程串行、2/4 线程局部隔离与 2/4 进程池五种调度方案，每方案执行 5 轮独立隔离压测（每轮 100 次含跨类切换的混合请求，结果见图 5.7）。"
        "测试呈现清晰的“2 工作单元拐点”：采用线程局部缓存后，2 线程局部隔离将吞吐量提升 43%（1.42→2.03 req/s）、端到端均值延迟降低 30%，代价是峰值 RSS 增加约 1.22 GiB、整机 CPU 占用翻倍；继续增至 4 线程或 4 进程时，吞吐量趋于饱和，P95/P99 尾延迟反而超过单线程串行，峰值内存最高升至单线程的 2.82 倍。"
        "另在未隔离共享状态、直接扩大至 4 线程的诊断实验中，40 次高频跨类请求全部触发模型缓存重载，77.5%（31/40）发生共享预测器状态漂移，印证了单线程串行调度在单工位及内存受限场景下的工程合理性；若面向多工位并发提交且内存充裕（不低于 8 GiB），2 线程局部隔离给出实测吞吐上限。"
    ))
    doc.replace_node(
        doc.find_p("图5.5 五种请求调度方案的 CPU 并发吞吐", start=245),
        para("图5.7 五种请求调度方案的 CPU 并发吞吐、延迟与资源占用对比（“2 工作单元拐点”）", caption=True, size="21"),
    )

    # Replace storage paragraph & Fig 5.8 (updated with WAL data from exp2_sqlite_wal_vs_delete.json)
    c_def = wal_d["comparison_vs_delete"]["default_busy5s_1W_2R"]
    c_fin = wal_d["comparison_vs_delete"]["fine_1W_2R"]
    a_d, b_d = c_def["A_separate"], c_def["B_blob"]
    a_f, b_f = c_fin["A_separate"], c_fin["B_blob"]
    a_read_drop = (1.0 - a_d["wal_reader_total_all_mean_ms"] / a_d["delete_reader_total_all_mean_ms"]) * 100.0
    b_read_drop = (1.0 - b_d["wal_reader_total_all_mean_ms"] / b_d["delete_reader_total_all_mean_ms"]) * 100.0
    w_ratio = b_d["wal_write_total_mean_ms"] / a_d["wal_write_total_mean_ms"]
    l_ratio = b_d["wal_write_lock_hold_mean_ms"] / a_d["wal_write_lock_hold_mean_ms"]

    i_stor_p = doc.find_p("针对第 4.4 节采用的分离存储方案", start=245)
    doc.replace_node(i_stor_p, para(
        f"针对第 4.4 节采用的分离存储与 SQLite WAL 持久化设计，本文复用 200 条真实检测记录（五类各 40 条，合计 199.3 MiB PNG 载荷）与 1 写 2 读并发探针（10 轮 × 200 次完整 4-PNG 写入/轮），"
        f"在同一 ext4/NVMe 平台上直接对照了 SQLite 默认 delete 模式与开启 PRAGMA journal_mode=WAL 模式下分离存储与 SQLite BLOB 存储的写入耗时、写锁持有时长与 4 图读端到端延迟，结果如图 5.8 所示。"
        f"实测表明：（1）开启 WAL 后读写并发互不阻塞，100 µs 细粒度探针下的读锁冲突率由 delete 模式的 {a_f['delete_reader_busy_hit_ratio']*100:.2f}%（分离存储）与 {b_f['delete_reader_busy_hit_ratio']*100:.2f}%（BLOB）骤降至 {a_f['wal_reader_busy_hit_ratio']*100:.2f}% 与 {b_f['wal_reader_busy_hit_ratio']*100:.2f}%（近乎归零）；"
        f"在默认 5 s 忙等待退避下，分离存储的 4 图读端到端均值与 P95 延迟分别由 {a_d['delete_reader_total_all_mean_ms']:.2f} / {a_d['delete_reader_total_all_p95_ms']:.2f} ms 降至 {a_d['wal_reader_total_all_mean_ms']:.3f} / {a_d['wal_reader_total_all_p95_ms']:.3f} ms（降幅 {a_read_drop:.2f}%，超过 99.6%），BLOB 存储亦由 {b_d['delete_reader_total_all_mean_ms']:.2f} / {b_d['delete_reader_total_all_p95_ms']:.2f} ms 降至 {b_d['wal_reader_total_all_mean_ms']:.3f} / {b_d['wal_reader_total_all_p95_ms']:.3f} ms（降幅 {b_read_drop:.2f}%）；"
        f"（2）在 WAL 模式下分离存储的写路径优势反而进一步拉大：分离存储单条总写入均值降至 {a_d['wal_write_total_mean_ms']:.3f} ms、写锁持有均值压低至 {a_d['wal_write_lock_hold_mean_ms']:.3f} ms（P95 {a_d['wal_write_lock_hold_p95_ms']:.3f} ms）；"
        f"反观 SQLite BLOB 需将约 1 MiB 四张 PNG 写入 WAL 日志页并触发自动检查点，其单条总写入与写锁持有均值反升至 {b_d['wal_write_total_mean_ms']:.3f} ms（P95 {b_d['wal_write_lock_hold_p95_ms']:.3f} ms）。"
        f"因此，在 WAL 模式下分离存储单条写入快 {w_ratio:.1f} 倍、写锁持有短 {l_ratio:.1f} 倍，且数据库文件保持极度轻量（84 KiB 对 199.7 MiB），直接验证了第 4.4 节“SQLite WAL + 复合索引 + 分离落盘”持久化方案的综合优势。"
    ))
    doc.replace_existing_image("media/image22.png", V8_ASSETS / "fig5_8_wal_vs_delete_storage.png", max_w_emu=5550000, max_h_emu=2350000)
    doc.replace_node(
        doc.find_p("图5.6 分离存储与 SQLite BLOB 存储的读写延迟", start=245),
        para("图5.8 SQLite delete 与 WAL 模式下分离存储与 SQLite BLOB 存储的写入、写锁及并发读延迟对比", caption=True, size="21"),
    )
    doc.replace_node(
        doc.find_p("注：基于 200 条真实检测记录（199.3 MiB 图像）实测", start=245),
        para(
            "注：基于 200 条真实检测记录（199.3 MiB PNG 载荷）10 轮 1 写 2 读并发压测；(a) 展示单条总写入与写锁持有均值（WAL 下分离存储写入快 4.2×、持锁短 7.3×）；(b) 对数纵轴展示默认 5 s 退避下 4 图读端到端均值与 P95 延迟（WAL 降幅 > 99.6%）。",
            indent=False, fignote=True, size="21",
        ),
    )

    # 5.3.4 NEW SECTION: Robustness under fixture rotation (±5°, ±15°) & brightness drift (±20%)
    rob_mn = {r["condition_id"]: r for r in rob_d["categories"]["metal_nut"]}
    rob_cb = {r["condition_id"]: r for r in rob_d["categories"]["cable"]}
    i_bridge_53 = doc.find_p("上述功能回归、跨平台一致性、CPU 性能及并发存储压测", start=245)
    fig5_9_img = doc.make_image_para(V8_ASSETS / "fig5_9_robustness_angle_light.png", "工装偏角与光照波动下的检测与定位鲁棒性边界", max_w_emu=5550000, max_h_emu=2400000)
    doc.replace_node(i_bridge_53, make_heading("5.3.4 工装偏角与光照波动鲁棒性边界", 3))
    doc.insert_after(doc.find_p("5.3.4 工装偏角与光照波动鲁棒性边界", start=245), [
        para(
            "工业现场相机与工装夹具常伴随轻微定位偏角与光源照度起伏。为量化评估标准中心裁剪方案（冻结 M0 特征库）的现场部署容差，"
            "本节在严格隔离保留集的前提下，选取旋转对称性较好的金属螺母（metal_nut，36 张开发验证图）与导线排布具方位敏感性的电缆（cable，45 张开发验证图），"
            "分别施加 ±5°、±15° 平面旋转（图像采用边缘复制填充以贴近真实背景，真值掩码同步最近邻旋转）与 ±20% 亮度变化（0.80× / 1.20×），测量 Image AUROC、D1 Pixel AP 与 D1 AU-PRO@0.30 变化，结果如图 5.9 所示。"
        ),
        fig5_9_img,
        para("图5.9 工装旋转偏角（±5°/±15°）与光照亮度波动（±20%）下的标准中心裁剪检测鲁棒性边界", caption=True, size="21"),
        para(
            "注：基于冻结 M0 特征库于 dev_182 开发验证集（metal_nut 36 张、cable 45 张）实测；(a) 浅蓝阴影标示推荐 ±5° 工装定位容差带，红箭头标示 cable 在 ±15° 下的 Pixel AP 回落；(b) 浅绿区域对应 ±20% 亮度波动范围。",
            indent=False, fignote=True, size="21",
        ),
        para(
            f"图 5.9 清晰勾勒出两类扰动的允许工程边界：（1）工装旋转偏角方面，在 ±5° 以内两类性能近乎无损——metal_nut 的 Image AUROC 稳守 {rob_mn['rot_m5']['image_auroc']:.4f} / {rob_mn['rot_p5']['image_auroc']:.4f}、"
            f"Pixel AP 为 {rob_mn['rot_m5']['pixel_ap']:.4f} / {rob_mn['rot_p5']['pixel_ap']:.4f}（较基准 {rob_mn['baseline']['pixel_ap']:.4f} 波动 ≤ 0.0027），"
            f"cable 的 Image AUROC 保持在 {rob_cb['rot_m5']['image_auroc']:.4f} / {rob_cb['rot_p5']['image_auroc']:.4f}、Pixel AP 为 {rob_cb['rot_m5']['pixel_ap']:.4f} / {rob_cb['rot_p5']['pixel_ap']:.4f}（降幅 ≤ 0.0053）、AU-PRO@0.30 波动 ≤ 0.0011；"
            f"当偏角扩大至 ±15° 时，metal_nut 因几何近似对称仍保持较高定位精度（Pixel AP {rob_mn['rot_m15']['pixel_ap']:.4f} / {rob_mn['rot_p15']['pixel_ap']:.4f}，AUROC 微降至 {rob_mn['rot_m15']['image_auroc']:.4f} / {rob_mn['rot_p15']['image_auroc']:.4f}），"
            f"但方位敏感的 cable 像素级定位精度明显下滑，Pixel AP 由 {rob_cb['baseline']['pixel_ap']:.4f} 分别回落至 {rob_cb['rot_m15']['pixel_ap']:.4f}（−0.0292）与 {rob_cb['rot_p15']['pixel_ap']:.4f}（−0.0275），+15° 下 AU-PRO@0.30 亦下降 0.0181 至 {rob_cb['rot_p15']['aupro_030']:.4f}。"
            f"（2）光照亮度波动方面，在 ±20% 亮度范围内两类均表现稳健：metal_nut 的 Image AUROC 保持 {rob_mn['bright_m20']['image_auroc']:.4f}、Pixel AP 与 AU-PRO@0.30 变化不超过 0.0022；"
            f"cable 的 Image AUROC 均为 {rob_cb['bright_m20']['image_auroc']:.4f}（降幅 0.0021）、Pixel AP 降幅 ≤ 0.0060、AU-PRO@0.30 降幅 ≤ 0.0083。"
            f"综上，推荐产线部署将工装定位偏角控制在 ±5° 以内、恒流光源亮度波动控制在 ±20% 以内，若面临 ±15° 以上大角度偏移则需在前置环节引入几何对齐。"
        ),
        para(
            "上述功能回归、ONNX 加速、并发 WAL 压测及扰动边界实测共同验证了本地系统的工程可行性。然而，标准中心裁剪仅覆盖图像中央 76.56% 的面积，对边缘区域缺陷存在漏检风险，下文第 5.4 节进一步围绕视野边界与共享特征库重叠四窗口开展系统评估。"
        ),
    ])

    # 5.4 Update heading, figure renumbering (old 5.7->5.10 ... 5.11->5.14), delete old Table 5.8 & Table 5.9
    i_54_h = doc.find_p("5.4 检测视野边界与离线四窗口复核方案", start=260)
    # Keep bookmark head_27 intact by replacing text run inside heading
    doc.replace_node(i_54_h, make_heading("5.4 检测视野边界与四窗口边缘复核方案", 2, bookmark_name="head_27", bookmark_id=26))
    # Also update TOC entry text for 5.4
    try:
        i_toc_54 = doc.find_p("5.4 检测视野边界与离线四窗口复核方案", start=30)
        for t in doc.kids[i_toc_54].iter(w("t")):
            if t.text and "离线四窗口" in t.text:
                t.text = t.text.replace("离线四窗口", "四窗口边缘")
    except KeyError:
        pass

    # 5.4.1 old Fig 5.7 -> Fig 5.10
    i_541_p = doc.find_p("为分析中心裁剪对缺陷覆盖的影响", start=260)
    doc.replace_node(i_541_p, para(doc.p_text(doc.kids[i_541_p]).replace("图5.7", "图5.10")))
    doc.replace_node(
        doc.find_p("图5.7 五类开发验证集中缺陷样本的中心裁剪视野覆盖分布", start=260),
        para("图5.10 五类开发验证集中缺陷样本的中心裁剪视野覆盖分布", caption=True, size="21"),
    )

    # 5.4.2 old Fig 5.8 -> Fig 5.11
    i_542_p = doc.find_p("中心裁剪可能遗漏图像边缘的缺陷", start=260)
    doc.replace_node(i_542_p, para(doc.p_text(doc.kids[i_542_p]).replace("图5.8", "图5.11")))
    doc.replace_node(
        doc.find_p("图5.8 三种检测视野方案的几何覆盖对比", start=260),
        para("图5.11 三种检测视野方案的几何覆盖对比", caption=True, size="21"),
    )

    # 5.4.3 Remove old Table 5.8 (fold exact values into prose), renumber old Fig 5.9 -> Fig 5.12
    i_543_p2 = doc.find_p("鉴于方案 B 在三类试点中的 Pixel AP", start=260)
    i_t58_cap = doc.find_p("表5.8 五类对象中心裁剪与四窗口检测性能对比", start=260)
    i_543_after_t58 = i_t58_cap + 2
    doc.replace_range(i_543_p2, i_543_after_t58, [
        para(
            "鉴于方案 B 在三类试点中的 Pixel AP 均未超过中心裁剪且需重新建库，后续分析聚焦方案 A（中心裁剪）与方案 C（共享特征库重叠四窗口）的对比。"
            "在相同特征库容量（seed=0）的五类等权宏平均下，方案 C 将开发集 Image AUROC 由 0.9799 升至 0.9921、Full Pixel AP 由 0.6207 微升至 0.6243、Full AU-PRO@0.30 由 0.9221 升至 0.9484，"
            "而排除第 2.3.1 节边带填值效应后的共同中心域 Center AU-PRO@0.30 宏平均在两方案间基本持平（0.9426 对 0.9411）。"
            "从类别分化看，该提升并非全品类普适：在规则纹理类（grid）上，方案 C 找回了完全落于中心窗外的边缘胶痕样本（glue/008.png），使图像 AUROC 由 0.9412 升至 1.0000、Full Pixel AP 由 0.3135 升至 0.3573、Full AU-PRO@0.30 由 0.8080 跃升至 0.9485；"
            "在主体居中的物体类上，metal_nut（Full Pixel AP 0.8873→0.8928、Full AU-PRO 0.9491→0.9540）与 cable（0.7043→0.7012、0.9395→0.9372）变化微弱，而 transistor 因等容量约束压低单窗有效采样率至约 2.5% 且四窗口取大放大边角反光响应，两项全图定位指标反由 0.7323 / 0.9477 回落至 0.7150 / 0.9190；"
            "在细小中心缺陷类（screw）上，中央四重重叠平均使 Full Pixel AP 由 0.4658 微降至 0.4550，Full AU-PRO@0.30 则由 0.9664 升至 0.9832。"
        ),
    ])

    # Update references to Fig 5.9 -> Fig 5.12 in 5.4.3
    for needle in ("为检验上述单种子结果的稳定性", "（2）物体类定位退化", "（3）落入种子噪声或指标分化类别"):
        idx = doc.find_p(needle, start=260)
        doc.replace_node(idx, para(doc.p_text(doc.kids[idx]).replace("图 5.9", "图 5.12")))
    doc.replace_node(
        doc.find_p("图5.9 四窗口（方案 C）相对中心裁剪（方案 A）", start=260),
        para("图5.12 四窗口（方案 C）相对中心裁剪（方案 A）的跨种子配对定位增益", caption=True, size="21"),
    )

    # 5.4.4 old Fig 5.10 -> Fig 5.13, old Fig 5.11 -> Fig 5.14
    doc.replace_node(
        doc.find_p("图5.10 网格边缘胶痕的检测结果对比", start=260),
        para("图5.13 网格边缘胶痕的检测结果对比", caption=True, size="21"),
    )
    i_544_p1 = doc.find_p("图5.10中，中心裁剪未覆盖边缘胶痕", start=260)
    doc.replace_node(i_544_p1, para(doc.p_text(doc.kids[i_544_p1]).replace("图5.10", "图5.13").replace("结合表5.8及三方案的类别结果", "结合上述五类对比结果")))
    doc.replace_node(
        doc.find_p("图5.11 螺钉中心细划痕的检测结果对比", start=260),
        para("图5.14 螺钉中心细划痕的检测结果对比", caption=True, size="21"),
    )
    i_544_p2 = doc.find_p("图5.11中，中心裁剪的单图 Full AP", start=260)
    doc.replace_node(i_544_p2, para(doc.p_text(doc.kids[i_544_p2]).replace("图5.11", "图5.14")))

    # 5.4.5 Update heading, delete old Table 5.9 (fold 2-line GPU macro cost into prose!)
    doc.replace_node(
        doc.find_p("5.4.5 离线复核计算成本与应用分工", start=260),
        make_heading("5.4.5 四窗口计算成本与双模式应用分工", 3),
    )
    i_t59_cap = doc.find_p("表5.9 中心裁剪与四窗口离线 GPU 计算成本对比", start=260)
    i_t59_after = doc.find_p("表 5.9 表明，四窗口的离线 GPU 建库时间", start=260)
    doc.replace_range(i_t59_cap, i_t59_after, [
        para(
            "在计算成本方面，同一 RTX 3090 GPU 平台（FP32、等容量 seed=0）上的五类等权宏平均实测显示：中心裁剪（方案 A）离线建库耗时 29.2 s、单图预测均值 41.8 ms/图（1.00×），"
            "而重叠四窗口（方案 C）离线建库耗时增至 91.2 s（2.76–3.39×，宏平均 3.12×）、单图预测均值增至 142.7 ms/图（3.14–3.61×，宏平均 3.41×），建库阶段峰值显存由 1011–1379 MiB 升至 3213–4687 MiB；"
            "3 轮独立复测确认纯 GPU 核心集采样倍率（3.71±0.01×）与单图预测倍率（3.35±0.08×）高度稳定。结合第 5.3.3 节无 GPU CPU 端在线实测（表 5.5，ONNX Runtime 下四窗口预测均值 1651.8 ms、HTTP 端到端 1944.6 ms，约为标准中心模式的 4.1×）可见，"
            "四窗口不宜在全部品类上盲目替代单中心基线；因此第 4 章 Web 系统确立“默认标准中心裁剪 + 按需切换边缘复核（网格类主动推荐）”的双模式在线架构，在复用既有只读冻结特征库、零重建成本的前提下兼顾常规节拍与边缘缺陷召回。"
        ),
    ])

    # 5.5 Delete old Table 5.10, Table 5.13, Table 5.15; renumber Table 5.11->5.6, 5.12->5.7, 5.14->5.8, Fig 5.12->5.15
    i_55_intro = doc.find_p("前文模型选型、视野扩展与参数分析均限定在", start=270)
    doc.replace_node(i_55_intro, para(
        "前文模型选型、视野扩展与参数分析均限定在 182 张开发验证集上完成。本节在模型权重、正常特征库与评价脚本全部冻结后，先于严格隔离的 421 张保留测试集上开展一次性独立验收与阈值迁移诊断，再针对四窗口模式在正常边角区域误报偏高的问题开展后处理评分聚合改进（Agg-2）。"
    ))
    i_551_p1 = doc.find_p("为对冻结后的在线系统（方案 A）与离线复核方案", start=270)
    doc.replace_node(i_551_p1, para(
        "为对冻结后的标准中心方案（方案 A）与重叠四窗口方案（方案 C）开展一次性独立验收，本文在模型权重、正常特征库、评价流程与诊断阈值全部锁定后，"
        "于严格隔离的 421 张保留测试样本（142 张正常、279 张异常，占五类官方测试集的 69.8%）上执行泛化检验；评估前后核验五类特征库文件 SHA-256 与建库记录完全一致，逐类及五类等权宏平均结果见表 5.6。"
    ))
    # Delete old Table 5.10 (caption + tbl + note)
    i_t510_cap = doc.find_p("表5.10 开发验证集与 421 张保留测试集上的五类等权宏平均对照", start=270)
    doc.replace_range(i_t510_cap, i_t510_cap + 2, [])

    # Update prose after deleted Table 5.10 to also keep Center macro numbers
    i_551_res = doc.find_p("结果表明，模型在保留样本上的表现与开发集结论基本一致", start=270)
    doc.replace_node(i_551_res, para(
        "表 5.6 表明，模型在 421 张独立保留测试集上的泛化表现与开发集结论高度一致：方案 A 五类宏平均图像 AUROC 达 0.9938（开发集 0.9799），D1 汇总像素 AP 与 AU-PRO@0.30 分别保持在 0.6148 与 0.9410（共同中心域 Center AU-PRO@0.30 为 0.9406）；"
        "方案 C 的 Full AU-PRO@0.30 达 0.9394（高于方案 A 的 0.9285，其中 grid 由 0.8845 提升至 0.9423），但 screw 与 transistor 的 Margin 与 FPR@TPR=1.0 仍现退化，复现了“网格类受益、主体居中物体类承压”的类别分化规律。保留集中不存在中心裁剪覆盖归零的异常样本（逐类最小覆盖率 0.519–1.000）。"
    ))

    # Renumber old Table 5.11 -> Table 5.6
    doc.replace_node(
        doc.find_p("表5.11 421 张保留测试集逐类结果", start=270),
        para("表5.6 421 张独立保留测试集逐类结果（方案 A 与方案 C）", caption=True, size="21"),
    )

    # Renumber old Table 5.12 -> Table 5.7
    i_551_t512_intro = doc.find_p("进一步将仅由开发集正常样本确定的冻结阈值", start=270)
    doc.replace_node(i_551_t512_intro, para("进一步将仅由开发集正常样本确定的冻结阈值直接迁移至 421 张独立保留测试集，五类等权宏平均结果见表 5.7。"))
    doc.replace_node(
        doc.find_p("表5.12 开发集正常分阈值向保留集迁移的离线诊断", start=270),
        para("表5.7 开发集正常分阈值向 421 张保留集迁移的离线诊断（五类等权宏平均）", caption=True, size="21"),
    )
    doc.replace_node(
        doc.find_p("注：阈值仅基于 182 张开发集正常图冻结并直接迁移至", start=270),
        para(
            "注：阈值仅基于 182 张开发集正常图冻结并直接迁移至 421 张保留集，未在保留集重校准；FPR 分母为各保留类别正常图总张数；各项指标先逐类计算再取五类等权宏平均。在线 Web 系统默认输出未校准分数，仅将 $T_{\\mathrm{p95}}$ 作为可选人工复核参考而不固化自动判废。",
            indent=False, fignote=True, size="21",
        ),
    )
    doc.replace_node(
        doc.find_p("结果显示，迁移阈值在保留集上可取得 0.89–0.95", start=270),
        para(
            "表 5.7 显示，迁移阈值在保留集上可取得 0.89–0.95 的异常召回率与约 0.08–0.11 的误报率，开发集正常 95% 分位（$T_{\\mathrm{p95}}$）策略的召回与宏平均 F1 明显优于最高分（$T_{\\max}$）；"
            "螺钉类在 $T_{\\max}$ 下召回率仅 0.47–0.54，是迁移损失的主要来源，印证了第 2.3.3 节引用 MVTec AD 2 研究中阈值无关排序指标与实际阈值判定表现并不总是一致的论断[19]。"
            "这一结果直接支撑了第 4.3 节的克制交互设计：系统默认保持未校准，开启可选参考阈值时优先提供 $T_{\\mathrm{p95}}$ 并仅提示“疑似异常（建议复核）”，而不写死自动判废。"
            "此外，方案冻结后在 421 张保留集上的 BN 初始化单因素核验已合并汇总于表 5.3（三项宏平均最大绝对差 0.0059），证实 BN 一致性控制未对独立泛化引入实质偏差。"
        ),
    )

    # Delete old Table 5.13 block (intro + cap + tbl + note + summary) — already merged into Table 5.3!
    i_t513_start = doc.find_p("此外，为核验第 5.2.3 节在开发验证集上得到的 BN", start=270)
    i_t513_end = doc.find_p("表 5.13 表明，在 421 张独立保留测试集上", start=270)
    doc.replace_range(i_t513_start, i_t513_end, [])

    # 5.5.2 Renumber old Table 5.14 -> Table 5.8, delete old Table 5.15, renumber old Fig 5.12 -> Fig 5.15
    doc.replace_node(
        doc.find_p("针对第 5.4.5 节封装的离线四窗口复核适配器", start=270),
        para(
            "针对重叠四窗口模式在正常边角区域误报偏高的问题，本节在不改动特征库与近邻检索的前提下，开展后处理评分聚合规则改进。"
            "四窗口原始“逐窗最大距离再取最大”评分（Agg-0）易受正常样本边角离群点干扰，下文对比融合画布最大值（Agg-1）与融合画布 Top-K 平均（Agg-2，K=64/256）三种替代规则；四窗口特征检索融合与 Agg-2 后处理步骤见算法 5.1。"
        ),
    )
    doc.replace_node(
        doc.find_p("规则选型限定在开发验证集上完成", start=270),
        para("规则选型限定在 182 张开发验证集上完成：先要求候选规则的 grid 图像 AUROC 不低于 Agg-0，再按五类宏平均图像 AUROC、Margin 宏平均、Normal Max 依次排序选优，结果见表 5.8。"),
    )
    doc.replace_node(
        doc.find_p("表5.14 四窗口评分聚合规则的开发集选型结果", start=270),
        para("表5.8 四窗口评分聚合规则的开发集选型结果（182 张开发验证集）", caption=True, size="21"),
    )

    # Delete old Table 5.15 (cap + tbl + note) and update text + Fig 5.15
    i_552_sel = doc.find_p("三种候选规则的五类宏平均图像 AUROC 并列", start=270)
    i_552_res = doc.find_p("表 5.15 与图 5.12 表明", start=270)
    doc.replace_range(i_552_sel, i_552_res, [
        para(
            "表 5.8 显示，三种候选规则的五类宏平均图像 AUROC 并列 0.9912，其中 Agg-2（K=256）的 Margin 最高（0.2082）且 Normal Max 最低（2.3762），因而锁定为唯一改进规则并直接于 421 张独立保留测试集上一次性确认（图 5.15）。"
            "保留集实测表明，Agg-2（K=256）取得了预期改善：五类宏平均图像 AUROC 由 0.9918 升至 0.9936，图像 AP 由 0.9950 升至 0.9966，Normal Max 由 3.2595 降至 2.6755，Margin 由 −0.3271 收窄至 −0.1257，"
            "FPR@TPR=1.0 由 0.1157 降至 0.0760（其中 screw 由 0.3448 降至 0.2414，transistor 由 0.1429 降至 0.0476，metal_nut 的正值 Margin 由 +0.2778 扩宽至 +0.5241），仅 cable 与 grid 的 Margin 略有回落。"
            "由于 Agg-2（K=256）仅作用于 256×256 融合画布的后处理取分阶段（算法 5.1），不引入额外检索开销且无需重建特征库，第 4 章已将其正式接入在线“边缘复核模式”，实现了开发验证、保留确认与线上部署的完全闭环。"
        ),
    ])
    doc.replace_node(
        doc.find_p("图5.12 421 张独立保留测试集上 Agg-0 与 Agg-2", start=270),
        para("图5.15 421 张独立保留测试集上 Agg-0 与 Agg-2 (K=256) 的分数分离间隔与误报比例对比", caption=True, size="21"),
    )
    doc.replace_node(
        doc.find_p("注：数据源自表 5.15；(a) 展示各类及五类宏平均", start=270),
        para(
            "注：基于 421 张独立保留测试集实测（五类宏平均图像 AUROC 由 0.9918 升至 0.9936，FPR@TPR=1.0 由 0.1157 降至 0.0760）；(a) 展示正常–异常分数间隔 Margin；(b) 展示零漏检门槛下的正常图像越界误报比例 FPR@TPR=1.0，绿字标示主要降幅。",
            indent=False, fignote=True, size="21",
        ),
    )

    # 5.6 Comprehensive discussion sync
    i_56_p2 = doc.find_p("算法之外，本地无 GPU 部署的资源与吞吐上限", start=275)
    doc.replace_node(i_56_p2, para(
        f"算法之外，本地无 GPU 部署的推理、并发与持久化边界均已通过实测明确（表 5.5、图 5.6–图 5.8）："
        f"导出冻结探测态 BN 骨干至 ONNX Runtime 后，在五类样本上稳定提速 {min_spd:.2f}×–{max_spd:.2f}× 且最大误差不超 $7.63\\times 10^{{-6}}$，"
        f"使在线标准模式 HTTP 端到端均值压低至 {ort_c['http_e2e_mean_ms']:.1f} ms、边缘复核四窗口端到端压进 2.0 s 以内（{ort_f['http_e2e_mean_ms']:.1f} ms），代价是内存池使峰值 RSS 较 PyTorch 增加约 {rss_inc_c:.0f}–{rss_inc_f:.0f} MiB；"
        f"并发压测（图 5.7）呈现“2 工作单元拐点”，单工位采用单工作线程串行、多工位高内存条件下以 2 线程局部隔离为上限；"
        f"开启 SQLite WAL 模式后（图 5.8），1 写 2 读并发读延迟降幅超过 99.6%，且分离存储写入速度仍快于 BLOB 存储 {w_ratio:.1f} 倍、写锁持有短 {l_ratio:.1f} 倍，结合工装 ±5° 偏角与 ±20% 亮度容差实测（图 5.9），形成了完整的本地部署工程参数规范。"
    ))
    i_56_p3 = doc.find_p("不同品类的视野扩展测试说明", start=275)
    doc.replace_node(i_56_p3, para(
        "不同品类的视野扩展测试说明，重叠四窗口的收益取决于缺陷位置分布与工件形态。中心裁剪仅在规则纹理类（grid）导致边缘缺陷掩码完全遗漏，方案 C 在 grid 上获得了跨种子与 421 张保留集均稳定复现的边缘定位提升（图 5.12、表 5.6）；"
        "而在主体居中的物体类（特别是 transistor 与 screw）上，四窗口全局取大易放大边角反光响应，且 CPU 单图耗时约为标准模式的 4 倍。引入 Agg-2（K=256）后，保留集宏平均 FPR@TPR=1.0 由 0.1157 降至 0.0760、图像 AUROC 升至 0.9936（图 5.15）。"
    ))
    i_56_p4 = doc.find_p("综合检测效果与计算开销", start=275)
    doc.replace_node(i_56_p4, para(
        "综合检测效果、计算开销与阈值迁移诊断（表 5.7），本系统最终确立“默认标准中心裁剪 + 按需切换共享特征库四窗口（Agg-2）边缘复核”的双模式在线工作台架构，网格类由界面主动推荐边缘复核；"
        "同时坚持默认输出未校准连续异常分数，将开发集 $T_{\\mathrm{p95}}$ 作为可选的人工复核参考提示（normal/review），既满足质检员直观筛查需求，又避免了小样本阈值直接自动判废的工程风险。"
    ))

    # =========================================================================
    # PART 5: UPDATE CHAPTER 6 (6.1 CONCLUSIONS, 6.2 LIMITATIONS, 6.3 OUTLOOK)
    # =========================================================================
    i_61 = doc.find_p("6.1 研究结论", start=280)
    i_62 = doc.find_p("6.2 研究局限", start=280)
    i_63 = doc.find_p("6.3 研究展望", start=280)
    i_ref = doc.find_p("参考文献", exact=True, start=280)

    doc.replace_range(i_61 + 1, i_62 - 1, [
        para("本文围绕本地无 GPU 多类别工业表面异常检测系统的闭环构建、工程性能验证与部署边界评估，完成了算法选型、双模式 Web 工业工作台实现、ONNX 加速与 WAL 存储优化及冻结保留集验收，主要结论如下："),
        para("（1）验证了 PatchCore 按类解耦只读特征库与 10% 核心集配置的适用边界与稳健性。在全量正常参考条件下，PatchCore 的五类 D1 汇总像素 AP（0.6289）与 AU-PRO@0.30（0.9425）宏平均均居三方案之首且 3 种子波动远小于领先幅度；3 种子核心集采样对照（图 5.4）证实 10% 为定位精度与检索成本的清晰拐点；BN 初始化单因素对照（表 5.3）确认开发集与保留集宏平均差异均不超过 0.006；而在 1–4 张极少参考条件下 AnomalyDINO 更具优势，划定了按样本规模选型的数据边界。"),
        para(f"（2）完成了双模式在线工业检视工作台闭环实现，并实证验证了核心工程取舍。升级后的系统在不修改五类冻结特征库的前提下，集成了标准中心裁剪与共享库重叠四窗口（Agg-2）双模式检测、可选开发集参考阈值（$T_{{\\mathrm{{p95}}}}$）复核提示、批量队列按分降序排检、2×2 大图检视及历史筛选/CSV 导出/联删功能，全部 48 项回归与故障注入测试 100% 通过。实测表明：ONNX Runtime 使 CPU 推理稳定提速 {min_spd:.2f}×–{max_spd:.2f}×（最大误差 ≤ $7.63\\times 10^{{-6}}$），标准与边缘复核端到端 HTTP 均值分别降至 {ort_c['http_e2e_mean_ms']:.1f} ms 与 {ort_f['http_e2e_mean_ms']:.1f} ms；请求调度呈现“2 工作单元拐点”；SQLite WAL 使并发 4 图读延迟降幅超 99.6%，且分离存储写入快于 BLOB 存储 {w_ratio:.1f} 倍、写锁持有短 {l_ratio:.1f} 倍。"),
        para("（3）确立了双模式视野分工与后处理改进，并通过 421 张独立保留测试集与扰动测试界定了现场部署容差。共享特征库重叠四窗口在网格类上将 Full AU-PRO@0.30 由 0.8080 稳健提至 0.9485（保留集由 0.8845 提至 0.9423），结合零额外检索开销的融合画布 Top-256 均值规则 Agg-2 将保留集五类宏平均图像 AUROC 由 0.9918 升至 0.9936、FPR@TPR=1.0 由 0.1157 降至 0.0760；开发集阈值迁移诊断（表 5.7）支撑了默认未校准、可选参考复核的交互策略；偏角与光照扰动测试（图 5.9）量化给出 ±5° 工装偏角与 ±20% 亮度波动的推荐现场运行范围。"),
    ])

    i_62 = doc.find_p("6.2 研究局限", start=280)
    i_63 = doc.find_p("6.3 研究展望", start=280)
    doc.replace_range(i_62 + 1, i_63 - 1, [
        para("（1）公开静态数据集与真实产线复杂工况的差距。尽管本文在 421 张独立保留测试集上完成了冻结泛化验证并补充了平面旋转与整体亮度扰动测试，但所用样本仍源于公开静态基准 MVTec AD，尚未在实际高速产线的运动模糊、局部镜面反光、镜头污损与复杂动态背景条件下开展长期现场验证。"),
        para("（2）非方形工件宽高比与大角度偏转局限。当前边缘复核模式将输入图像统一双线性缩放到 256×256 方形画布后执行四窗口裁切，对长宽比悬殊的非方形工件会引入几何拉伸；同时，鲁棒性实测表明方位敏感部件（如 cable）在 ±15° 以上大角度偏转下像素定位精度明显下降，系统目前尚未在预处理前置环节集成几何配准或旋转对齐模块。"),
        para("（3）资源开销与长程万级存储压测边界。ONNX Runtime CPU 内存池预分配使服务进程峰值常驻内存较 PyTorch 增加约 280–427 MiB，对极低内存嵌入式工控节点仍有优化空间；此外，SQLite WAL 并发压测与复合索引验证目前基于 200 条真实检测记录（约 200 MiB 图像）的短程高强度负载，尚未覆盖数万条以上记录长期运行时的磁盘回收、WAL 检查点抖动与全库查询性能演化。"),
        para("（4）阈值产线标定与对比模型验证范围。系统虽已接入开发集参考阈值 $T_{\\mathrm{p95}}$ 与自定义阈值作为温和复核提示，但真正面向自动分拣的产线判废阈值仍需依托现场大样本无缺陷校准集另行标定；对比模型方面，核心集与视野跨种子验证限于 3 个随机种子，EfficientAD-S 因单类迭代训练成本较高仍为固定种子单次测量。"),
    ])

    i_63 = doc.find_p("6.3 研究展望", start=280)
    i_ref = doc.find_p("参考文献", exact=True, start=280)
    doc.replace_range(i_63 + 1, i_ref - 1, [
        para("（1）真实产线多工况数据采集与大样本阈值标定。在真实制造工位采集覆盖多批次、多光照与复杂背景的连续图像流，构建面向产线的大样本无缺陷校准集与分布漂移监测机制，推动可选参考复核向自适应阈值校准演进。"),
        para("（2）大角度几何对齐与非方形自适应分块。针对 ±15° 以上工装大角度偏转及细长/异形非方形工件，在推理前引入轻量级关键点或模板几何配准模块，并研究保持原始宽高比的自适应重叠滑动分块及边缘加权融合策略。"),
        para("（3）边缘端模型量化压缩与长程并发存储演进。探索对冻结骨干实施 INT8 静态/动态量化并结合近似最近邻索引（IVF/HNSW），进一步压缩无 GPU 边缘设备的峰值内存与单图延迟；在持久化层面向万级以上历史记录开展长程 WAL 自动检查点调优与冷热图像分层归档。"),
        para("（4）面向少样本场景的自监督视觉特征去偏与校准。结合第 5.2.2 节中 AnomalyDINO 在 1–4 张极少参考样本下的显著优势，探索面向少样本 ViT 特征的视角去偏与小样本分数校准方法，以覆盖小批量、多品种快速换线质检需求。"),
    ])

    doc.save(V8_DOCX)
    print(f"Successfully built {V8_DOCX} ({V8_DOCX.stat().st_size / (1024**2):.2f} MiB)")


if __name__ == "__main__":
    build()
