#!/usr/bin/env python3
"""Chapter 1-2 incremental patch.

* repair citations: V1 had [11]-[14] for Fawcett/Scikit-learn/MVTec-IJCV/MVTec-AD2;
  with 19 references they become [16]-[19].
* add the frontier-literature paragraph in 1.2, item (5) in 1.3, one clause in 1.4.
* expand 2.2 (split + holdout) and 2.3.1 (Full-domain NaN-fill mechanism).
* rebuild eq (2-1), (2-2), (2-3) as native OMML.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docxapi import el, w, XML_SPACE, make_run, BODY_RUN_RPR
from patch_lib import Doc, para, math

W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
log = {}


def rebuild_equation(doc: Doc, marker: str, latex: str, tag: str):
    i = doc.find_p(prefix=marker)
    p = doc.kids[i]
    ppr = p.find(w('pPr'))
    for child in list(p):
        if child is not ppr:
            p.remove(child)
    tabrun = el('<w:r xmlns:w="%s"><w:tab/></w:r>' % W)
    p.append(tabrun)
    p.append(math(latex))
    tail = el('<w:r xmlns:w="%s"/>' % W)
    tail.append(el('<w:rPr xmlns:w="%s"><w:rFonts w:ascii="Times New Roman" '
                   'w:hAnsi="Times New Roman" w:eastAsia="宋体"/>'
                   '<w:color w:val="000000"/><w:sz w:val="24"/></w:rPr>' % W))
    etree.SubElement(tail, w('tab'))
    t = etree.SubElement(tail, w('t'))
    t.text = f'({tag})'
    p.append(tail)
    return i


def main():
    doc = Doc()

    # ============ 1.2 insert frontier-literature paragraph between Isidoro and Roth paragraphs
    roth = doc.find_p(contains='Roth 等在 PatchCore 的错误案例中报告了裁剪导致的异常遗漏')
    # the paragraph right before Roth closes 1.2's systems/literature discussion
    assert doc.is_p(roth - 1), roth
    new_par = para(
        '近年来，工业视觉异常检测进一步向参考数据去噪、零样本泛化、多类别统一建模与输入范围扩展等'
        '方向拓展。SoftPatch 在局部特征层引入离群评分以剔除混入正常训练集的噪声样本[15]，这反过来'
        '明确了标准 PatchCore 对洁净正常参考集的前提假设；WinCLIP 借助预训练多模态图文表征实现'
        '无需或极少正常样本的缺陷识别与分割[16]，MuSc 则通过无标注待检图像集合之间的局部块互评分'
        '完成零样本异常定位[17]，与少样本特征检索共同构成不同参考规模下的方法谱系。在多类别统一'
        '建模方面，Dinomaly[18] 与 INP-Former[19] 等方法尝试以单一统一模型同时覆盖多类工业对象，'
        '有效降低了类别切换开销；但统一模型通常要求全类别联合训练，当产线独立新增产品型号或对单一'
        '品类进行工艺迭代时，往往涉及整体重训与重新验证。相比之下，面向产品类别已知、正常参考洁净'
        '且需支持按类独立增删与资产校验的本地检测场景，采用共享冻结骨干与按类解耦只读特征库的工程'
        '架构，在模型维护隔离性与部署可控性上仍具有明确优势。')
    doc.insert_before(roth, [new_par])
    log['1.2_new_paragraph'] = f'inserted before Roth paragraph (index {roth})'

    # ============ 1.3 append item (5)
    last_item = doc.find_p(prefix='（4）检测视野扩展研究')
    item5 = para('（5）独立保留测试集验证与评分聚合改进。在方案冻结后于严格隔离的 421 张保留'
                 '测试集上开展一次性泛化验证，并对四窗口评分聚合规则进行消融确认。')
    doc.insert_after(last_item, [item5])
    log['1.3_item5'] = ' appended after (4)'

    # ============ 1.4 mention holdout + aggregation
    i14 = doc.find_p(prefix='全文共七章')
    old14 = doc.text(i14)
    new14 = old14.replace(
        '最后总结研究成果并讨论后续工作。',
        '最后总结研究成果并讨论后续工作；其中独立保留集验证与评分聚合消融单列于第 6.6 节。')
    assert new14 != old14, old14
    doc.replace_text(i14, new14)
    log['1.4'] = 'clause added'

    # ============ 2.2 expand the split paragraph
    i22 = doc.find_p(prefix='五类共使用 1241 张正常训练参考图像')
    new22 = ('五类共使用 1241 张正常训练参考图像及 182 张开发验证图像，其中正常验证图 60 张、'
             '异常验证图 122 张。各项研究共用该开发验证集，其余保留测试样本不参与本研究的模型'
             '选择与评价。MVTec AD 官方测试集在所选五类上共计 603 张图像（含 202 张正常图像与 '
             '401 张异常图像）；本文从中分层抽取 182 张（占 30.2%）构成统一开发验证集，其余 421 张'
             '（占 69.8%，含 142 张正常图像与 279 张异常图像）严格隔离，在方案冻结后于第 6.6 节'
             '开展一次性独立评估。需要指出的是，开发验证集中 grid 与 metal_nut 的正常图像分别仅为 '
             '6 张和 7 张，单张正常样本越界即会使诊断指标 FPR@TPR=1.0 产生 16.67% 与 14.29% 的'
             '阶梯跳变，因此后文在小样本诊断指标上同步结合整数配对关系解读。')
    doc.replace_text(i22, new22)
    log['2.2'] = 'expanded'

    # ============ 2.3.1 append the NaN-fill mechanism paragraph after item 3
    i_full = doc.find_p(prefix='3. Full（完整原图域）')
    mech = para(
        '需要特别说明上述填值约定对区域覆盖积分 AU-PRO@0.30 的数学影响：对于 256×256 尺度下的 '
        '224×224 中心窗口，其面积覆盖比例为 $f=(224/256)^2=49/64$（即 76.5625%），未观测边带占比 '
        '23.4375%。由于填充值取全部已观测像素响应的最小值减 $1\\times10^{-6}$，当判定阈值高于该'
        '最小值时，填充后的边带不会产生任何假阳性像素，即全图假阳性像素数恒等于中心域假阳性像素数，'
        '但全图非缺陷像素分母因纳入边带而扩大了约 1.306 倍。由此，在 Full 域将假阳性率积分至 0.30，'
        '实质等价于在 Center 域将假阳性率放宽积分至约 0.3918，会在不提升真实检测能力的情况下使'
        '方案 A 的 Full AU-PRO@0.30 系统性高于其自身 Center AU-PRO@0.30（实测在 cable、metal_nut、'
        'transistor 上分别高出 0.0155、0.0100、0.0152）。因此，本文在比较单中心方案与四窗口方案于'
        '共同中心区内的定位保持度时，统一以附录表 C2 的 Center 共同域为准，而 Full 域主要用于检验'
        '边缘缺陷恢复带来的全图覆盖收益。')
    doc.insert_after(i_full, [mech])
    log['2.3.1'] = 'NaN-fill paragraph inserted'

    # ============ equations 2-1..2-3
    rebuild_equation(doc, '(2-1)', EQ21, '2-1')
    rebuild_equation(doc, '(2-2)', EQ22, '2-2')
    rebuild_equation(doc, '(2-3)', EQ23, '2-3')
    log['equations'] = '2-1, 2-2, 2-3 rebuilt'

    # ============ citation renumber [11]->[16] .. [14]->[19] inside body run text
    touched = []
    for m in re.finditer(r'', ''):
        pass
    body_text = ''.join(t.text or '' for t in doc.body.iter(w('t')))
    mapping = {'[11]': '[16]', '[12]': '[17]', '[13]': '[18]', '[14]': '[19]'}
    for t in doc.body.iter(w('t')):
        if not t.text:
            continue
        old = t.text
        for a, b in mapping.items():
            if t.text == a:
                t.text = b
                touched.append((a, b))
    log['citations'] = touched

    doc.save()
    print(json.dumps(log, ensure_ascii=False, indent=1))


EQ21 = r'\mathrm{AUROC}_{\mathrm{img}} = P(s_a > s_n) + \frac{1}{2}P(s_a = s_n)'
EQ22 = r'\mathrm{AP} = \sum_{k} (R_k - R_{k-1}) P_k'
EQ23 = (r'\mathrm{PRO}(t) = \frac{1}{R}\sum_{r=1}^{R}\frac{|P_t \cap R_r|}{|R_r|},'
        r' \quad \mathrm{AU\text{-}PRO@0.30} = \frac{1}{0.30}\int_{0}^{0.30}'
        r'\mathrm{PRO}(\mathrm{FPR})\,\mathrm{d}\mathrm{FPR}')

if __name__ == '__main__':
    main()
