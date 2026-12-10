#!/usr/bin/env python3
"""Phase 1 — clear the nine textual hard defects.

Runs against `work/polished.docx` (a copy of PatchCore_V2_clean.docx) and rewrites
only the paragraphs named in POLISH_V2_TO_FINAL_PROMPT.md. Everything else is left
byte-identical.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lxml import etree

from docxapi import (BODY_PPR, BODY_RUN_RPR, NOPRINT_IND_PPR, W, XML_SPACE,
                     el, make_run, w)
from patch_lib import Doc

ROOT = Path('/home/k/projects/exeriment/论文正式版初稿')
DOCX = ROOT / 'work/polished.docx'

# ---------------------------------------------------------------- replacements

# 1. §1.2 — the five frontier citations are [11]..[15] in the reference list.
CITATION_FIX = [
    ('SoftPatch', '15', '11'),
    ('WinCLIP', '16', '12'),
    ('MuSc', '17', '13'),
    ('Dinomaly', '18', '14'),
    ('INP-Former', '19', '15'),
]

# 2. Japanese corner brackets -> full-width Chinese quotes.
BRACKET_FIX = {'「': '“', '」': '”'}

# 3. §2.2 — the spliced paragraph after table 2.1.
SEC22 = (
    '五类共使用 1241 张正常训练参考图像。MVTec AD 官方测试集在所选五类上共计 603 张图像'
    '（含 202 张正常图像与 401 张异常图像）；本文从中分层抽取 182 张（占 30.2%，含正常验证图 '
    '60 张、异常验证图 122 张）构成统一开发验证集，各项研究共用该开发验证集完成模型对比与'
    '参数分析；其余 421 张保留测试样本（占 69.8%，含 142 张正常图像与 279 张异常图像）严格隔离，'
    '不参与任何模型选型与超参数决策，仅在方案冻结后于第 6.6 节开展一次性独立评估。需要指出的是，'
    '开发验证集中 grid 与 metal_nut 的正常图像分别仅为 6 张和 7 张，单张正常样本越界即会使诊断'
    '指标 FPR@TPR=1.0 产生 16.67% 与 14.29% 的阶梯跳变，因此后文在分析小样本诊断指标时同步结合'
    '整数配对关系进行解读。'
)

# 4. §3.2 — the lead-in sentence that introduces table 3.1.
SEC32_LEAD = '本文实验涉及本地 CPU 与云端 GPU 两类运行环境，主要软硬件配置如表 3.1 所示。'

# 6. §6.3.2 — the paragraph above table 6.3.
SEC632 = (
    '运行性能分别评价请求耗时、模型加载、检测计算与进程常驻内存开销。V1.0 基准原型与 V1.1 '
    '独立发布候选均在表 3.1 所列本地 i5-1155G7 主机 CPU 环境下完成测试，结果见表 6.3。'
)

# 7. §6.4.3 — the paragraph below table 6.4.
SEC643 = (
    '按原始结果计算五类等权宏平均，四窗口的 Image AUROC 由 0.9799 提高至 0.9921，Full Pixel AP '
    '由 0.6207 提高至 0.6243，Full AU-PRO@0.30 由 0.9221 提高至 0.9484。结合第 2.3.1 节的填值效应，'
    '公平比较共同中心区的定位保持度应参考附录表 C2：五类 Center AU-PRO@0.30 宏平均方案 A 为 '
    '0.9426、方案 C 为 0.9411，整体基本持平。逐类分化可归纳为三点：第一，纹理类边缘恢复收益——'
    'grid 开发集含 6 张正常图与 17 张异常图（共 102 对），方案 A 的图像 AUROC 为 96/102≈0.9412 且表 '
    'C2 的 FPR@TPR=1.0 为 6/6，表明仅完全落于窗外的 glue/008.png（得分 1.3311）落在全部正常图之后，'
    '其余 16 张异常图均严格高于正常图；方案 C 将该样本得分提至 1.8246，使 grid 图像 AUROC 升至 '
    '1.0000、Full AU-PRO@0.30 由 0.8080 升至 0.9485。第二，物体类正常极值抬升——在 metal_nut、'
    'cable、transistor 上，等容量下有效采样率压低至约 2.5% 且四窗口全局取大放大了正常边角反光离群点'
    '的影响，使 Normal Max 分别抬升 +0.5244、+0.1940、+0.3326，metal_nut 的 Margin 由 +0.2991 '
    '收窄至 −0.0943（图像 AUROC 微降至 0.9951），transistor 的 Full Pixel AP（0.7323→0.7150）与 '
    'Full AU-PRO@0.30（0.9477→0.9190）回落。第三，中心区域的重叠平滑效应——四窗口中央 192×192 '
    '区域被全部 4 个窗口同时覆盖（占画布 56.25%、中心域 73.47%），重叠区按覆盖数取算术平均削弱了'
    '中心细小缺陷的响应峰值，screw 的 Full Pixel AP 由 0.4658 微降至 0.4550，但其图像 AUROC'
    '（0.9583→0.9653）与 Full AU-PRO@0.30（0.9664→0.9832）仍有所提高。完整的中心域与分数间隔'
    '诊断见附录 C。'
)

# 8. §7.2 — remove the BN-initialisation conflict.
SEC72_OLD = '全量与少量参考实验的参考组合及 BN 初始化方式不同，多次建库实验也存在跨环境差异。'
SEC72_NEW = '全量与少量参考实验的参考组合不同，部分多次建库实验也存在跨环境差异。'

# 5. §6.1 — the cross reference must point at table 3.2, not table 3.1.
SEC61_OLD = '（表3.1）'
SEC61_NEW = '（表3.2）'


def text_runs_rpr(p):
    """rPr of the first text-bearing run (keeps the paragraph's look)."""
    for r in p.findall(w('r')):
        if r.find(w('t')) is not None:
            rpr = r.find(w('rPr'))
            return rpr
    return None


def replace_paragraph_text(doc, i, new_text):
    """Swap the visible text of paragraph i, preserving pPr and the run look."""
    p = doc.kids[i]
    runs = p.findall(w('r'))
    keep = None
    for r in runs:
        if r.find(w('t')) is not None:
            keep = r
            break
    if keep is None:
        raise ValueError(f'paragraph {i}: no text run')
    for r in runs:
        if r is not keep:
            p.remove(r)
    for t in keep.findall(w('t')):
        keep.remove(t)
    t = etree.SubElement(keep, w('t'))
    t.text = new_text
    t.set(XML_SPACE, 'preserve')
    return p


def replace_body_para(doc, i, new_text):
    """Replace a body paragraph, rebuilding it with the standard body run look."""
    p = doc.kids[i]
    ppr = p.find(w('pPr'))
    newp = el('<w:p xmlns:w="%s"/>' % W)
    if ppr is not None:
        newp.append(ppr)
    else:
        newp.append(el(BODY_PPR))
    newp.append(make_run(new_text, BODY_RUN_RPR))
    p.addprevious(newp)
    doc.body.remove(p)
    doc._refresh()
    return newp


def main():
    doc = Doc(DOCX)
    log = []

    # ---- 1. §1.2 citation numbers ------------------------------------------------
    hits = 0
    for i, p in enumerate(doc.kids):
        if not doc.is_p(i):
            continue
        txt = doc.text(i)
        if not any(name in txt for name, _, _ in CITATION_FIX):
            continue
        runs = p.findall(w('r'))
        # flatten to (run, text) and locate each method name in reading order
        for name, old, new in CITATION_FIX:
            # character offset of the name inside the paragraph
            offset = txt.find(name)
            if offset < 0:
                continue
            # walk runs, tracking consumed characters, to find the first
            # superscript run that starts after the name
            pos = 0
            seen_name = False
            for r in runs:
                rt = ''.join(t.text or '' for t in r.findall(w('t')))
                start, end = pos, pos + len(rt)
                pos = end
                if not seen_name:
                    if start <= offset < end:
                        seen_name = True
                    continue
                if start >= offset + len(name):
                    rpr = r.find(w('rPr'))
                    is_sup = (rpr is not None and rpr.find(w('vertAlign')) is not None)
                    if is_sup and rt.strip() == f'[{old}]':
                        for t in r.findall(w('t')):
                            t.text = f'[{new}]'
                        hits += 1
                    break
    log.append(f'1. §1.2 citation renumber: {hits} runs changed')

    # ---- 2. 「」 -> “” ---------------------------------------------------------
    nbr = 0
    for i, p in enumerate(doc.kids):
        if not doc.is_p(i):
            continue
        for t in p.iter(w('t')):
            if t.text and ('「' in t.text or '」' in t.text):
                for a, b in BRACKET_FIX.items():
                    if a in t.text:
                        nbr += t.text.count(a)
                        t.text = t.text.replace(a, b)
    log.append(f'2. corner brackets replaced: {nbr}')

    # ---- 3. §2.2 spliced paragraph ---------------------------------------------
    i = doc.find_p(contains='五类共使用 1241 张正常训练参考图像')
    replace_body_para(doc, i, SEC22)
    log.append('3. §2.2 spliced paragraph rewritten')

    # ---- 4. §3.2 lead-in sentence ---------------------------------------------
    i = doc.find_p(contains='全量实验中，PatchCore 采用 WideResNet50-2')
    lead = el('<w:p xmlns:w="%s"/>' % W)
    lead.append(el(BODY_PPR))
    lead.append(make_run(SEC32_LEAD, BODY_RUN_RPR))
    doc.kids[i].addprevious(lead)
    doc._refresh()
    log.append('4. §3.2 lead-in sentence inserted before table 3.1')

    # ---- 5. §6.1 cross reference ----------------------------------------------
    i = doc.find_p(contains='全量正常参考条件下，基准检测模块的五类 Image AUROC')
    p = doc.kids[i]
    for t in p.iter(w('t')):
        if t.text and SEC61_OLD in t.text:
            t.text = t.text.replace(SEC61_OLD, SEC61_NEW)
    log.append('5. §6.1 cross reference (表3.1) -> (表3.2)')

    # ---- 6. §6.3.2 ------------------------------------------------------------
    i = doc.find_p(contains='独立发布候选在 Linux 工作站 CPU 环境完成模型加载')
    replace_body_para(doc, i, SEC632)
    log.append('6. §6.3.2 paragraph replaced (same-host test wording)')

    # ---- 7. §6.4.3 ------------------------------------------------------------
    i = doc.find_p(contains='结合逐类结果与建库规模，四窗口方案的类别分化可归纳为三点')
    replace_body_para(doc, i, SEC643)
    log.append('7. §6.4.3 paragraph replaced (14-sample error + macro-average restored)')

    # ---- 8. §7.2 --------------------------------------------------------------
    i = doc.find_p(contains='全量与少量参考实验的参考组合及 BN 初始化方式不同')
    p = doc.kids[i]
    for t in p.iter(w('t')):
        if t.text and SEC72_OLD in t.text:
            t.text = t.text.replace(SEC72_OLD, SEC72_NEW)
    log.append('8. §7.2 sentence de-conflicted')

    doc.save(DOCX)
    print('\n'.join(log))


if __name__ == '__main__':
    main()
