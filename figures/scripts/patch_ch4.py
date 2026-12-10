#!/usr/bin/env python3
"""Chapter 4: repair eq (4-1)..(4-4) as OMML, minute technical additions, table 4.1 extra column."""
from __future__ import annotations

import sys
from pathlib import Path
from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omml
from docxapi import el, w, XML_SPACE, make_run, BODY_RUN_RPR
from patch_lib import Doc, para
from tablebuild import build_table

W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'

EQ41 = (r'(x_o, y_o) = \left(\frac{(x + L + 0.5)W}{W_r} - 0.5,\;'
        r'\frac{(y + T + 0.5)H}{H_r} - 0.5\right)')
EQ42 = (r'B^* = \arg\min_{B \subset F,\, |B|=k_{\mathrm{core}}} \max_{f \in F}'
        r'\min_{b \in B} \|f - b\|_2')
EQ43 = (r'd_i = \min_{b \in B_c} \sum_{j=1}^{1024} (z_{i,j} - b_j)^2,'
        r' \quad s(x) = \max_{1 \le i \le 784} d_i')
EQ44 = r'\tilde{M}(x, y) = \frac{M(x, y) - \min M}{\max M - \min M}'


def rebuild_equation(doc, marker, latex, tag):
    i = doc.find_p(prefix=marker)
    p = doc.kids[i]
    ppr = p.find(w('pPr'))
    for child in list(p):
        if child is not ppr:
            p.remove(child)
    p.append(el('<w:r xmlns:w="%s"><w:tab/></w:r>' % W))
    p.append(omml.element(latex))
    tail = el('<w:r xmlns:w="%s"/>' % W)
    tail.append(el('<w:rPr xmlns:w="%s"><w:rFonts w:ascii="Times New Roman" '
                   'w:hAnsi="Times New Roman" w:eastAsia="宋体"/>'
                   '<w:color w:val="000000"/><w:sz w:val="24"/></w:rPr>' % W))
    etree.SubElement(tail, w('tab'))
    t = etree.SubElement(tail, w('t'))
    t.text = f'({tag})'
    p.append(tail)
    return i


def replace_inline_math(doc, para_idx, old_plain, latex):
    """Swap an inline oMath in paragraph whose visible math text equals `old_plain`."""
    p = doc.kids[para_idx]
    for om in p.findall('{%s}oMath' % 'http://schemas.openxmlformats.org/officeDocument/2006/math'):
        txt = ''.join(t.text or '' for t in om.iter('{%s}t' % 'http://schemas.openxmlformats.org/officeDocument/2006/math'))
        if txt == old_plain:
            new = omml.element(latex)
            om.getparent().replace(om, new)
            return True
    return False


def main():
    doc = Doc()
    log = {}

    # ---- equations
    for marker, latex, tag in (('(4-1)', EQ41, '4-1'), ('(4-2)', EQ42, '4-2'),
                               ('(4-3)', EQ43, '4-3'), ('(4-4)', EQ44, '4-4')):
        i = rebuild_equation(doc, marker, latex, tag)
        log[f'eq {tag}'] = f'rebuilt at {i}'

    # ---- 4.2: add the integer-pixel span sentence for metal_nut 700x700
    i42 = doc.find_p(prefix='对于 1024×1024 原图，该 224×224 窗口')
    t = doc.text(i42)
    assert '中央 612×612 范围' in t, t
    new = t.replace(
        '对于 700×700 的 metal_nut 原图则保留中央 612×612 范围。',
        '对于 700×700 的 metal_nut 原图，按比例映射的理论中心跨度为 '
        '$224\\times700/256=612.5$ 像素，按整像素截取后保留中央 612×612 范围。')
    assert new != t
    doc.replace_text(i42, new)
    log['4.2'] = '612.5 span sentence added'

    # ---- 4.3: make the two-stage pooling description precise
    i43 = doc.find_p(prefix='对两层特征图分别进行 3×3 邻域展开')
    doc.replace_text(
        i43,
        '对两层特征图分别进行 3×3 邻域展开（步长 1，填充 1），再将 layer3 的空间网格双线性'
        '插值对齐至 28×28，使两层均具备 784 个对应的局部空间位置。随后沿用两阶段一维自适应'
        '平均池化策略：先将各位置处 layer2 的 4608 维与 layer3 的 9216 维邻域向量分别映射为 '
        '1024 维；再将两路 1024 维向量沿通道拼接为 2048 维，并施加目标输出长度为 1024 的一维'
        '自适应平均池化（等价于对拼接向量的相邻两通道顺序求均值），从而聚合得到最终的 1024 维'
        '局部描述向量，其中前 512 维源自 layer2、后 512 维源自 layer3。每张图像生成 784 条 FP32 '
        '向量，不额外执行 L2 单位向量归一化，建库和检测采用完全相同的特征映射。')
    log['4.3'] = 'pooling description corrected'

    # ---- 4.4.1: table 4.1 gains the FP32 payload column
    cap41 = doc.find_p(prefix='表4.1 五类正常特征库规模')
    tbl41 = cap41 + 1
    assert doc.is_tbl(tbl41)
    old = doc.table_rows(tbl41)
    payload = {'metal_nut': '67.38', 'screw': '98.00', 'cable': '68.60',
               'transistor': '65.23', 'grid': '80.85'}
    rows = [old[0] + ['FP32 向量载荷（MiB）']]
    for r in old[1:]:
        rows.append(r + [payload[r[0]]])
    new_tbl = build_table(rows, [1836, 2160, 2160, 2916], omml.element, size='21',
                          center_cols={1, 2, 3})
    old_tbl = doc.kids[tbl41]
    old_tbl.addprevious(new_tbl)
    doc.body.remove(old_tbl)
    doc._refresh()
    log['4.4.1 table'] = '4 columns with FP32 payload'

    # ---- 4.4.2: explain the 10% same-environment control rebuild
    tail = doc.find_p(prefix='表4.2 显示，采样比例由 5% 提高至 10%')
    extra = para(
        '需要说明的是，表 4.2 中的「10%（同环境对照）」系为保证 5%、10%、20% 三档比例处于完全'
        '一致的 GPU 运行环境与随机种子下而在本次消融中重新构建的特征库，与表 3.2 所报告的早期'
        '归档特征库分属不同建库批次，因此二者的绝对数值不能逐位比对。就排序稳定性而言，screw 的 '
        'Image AUROC 在此次重建中为 0.9861，对应该类 432 对正常–异常图像中 6 对排序倒置；归档库'
        '配置下为 0.9583，对应 18 对倒置。该差异反映随机投影初始化对姿态多变类别的排序具有'
        '一定敏感性，但不改变 10% 比例在定位效果与检索成本之间取得折中的结论。')
    doc.insert_after(tail, [extra])
    log['4.4.2'] = 'same-environment note appended'

    # ---- 4.5: no-neighbour-support statement
    i45 = doc.find_p(prefix='本实现直接以原始 28×28 平方距离网格最大值作为整图分数')
    doc.replace_text(
        i45,
        '本实现直接以原始 28×28 平方距离网格最大值作为整图分数，未引入原论文式 (7) 中基于 '
        'b 个近邻支持密度的指数重加权步骤[2]。省去二次近邻支持检索可简化本地 CPU 上的 FAISS '
        '推理链路并保持单近邻检索的低开销；同时，第 3 章实验表明直接取平方距离最大值已在五类'
        '开发集上达到 0.9799 图像 AUROC（非网格四类 0.9896），在精度与工程复杂度之间取得了'
        '合理平衡。最大值评分保留了局部最显著偏离响应，同时因各类正常库特征分布尺度不同，'
        '跨产品类别（如 cable 与 screw）的绝对得分不可直接比较。')
    log['4.5'] = 'neighbour-support sentence added'

    # ---- 4.5 inline math: Bc -> B_c and M(x,y) -> tilde M
    if replace_inline_math(doc, doc.find_p(prefix='在线推理阶段，待检样本在 224×224 裁剪域', math_text=True), 'Bc', r'B_c'):
        log['inline Bc'] = 'fixed to B_c'
    i_tilde = doc.find_p(prefix='由于', math_text=True)
    if replace_inline_math(doc, i_tilde, 'M(x,y)', r'\tilde{M}(x, y)'):
        log['inline Mtilde'] = 'restored tilde'

    # ---- 4.6: explicit probe tensor + BN layer distribution + Pristine BN guidance
    i46 = doc.find_p(prefix='基准检测模块采用与原有特征库一致的网络初始化状态')
    doc.replace_text(
        i46,
        '基准检测模块采用与归档特征库严格一致的网络初始化状态（V1 Legacy BN）：在模型加载阶段'
        '先以训练态传入一次全一张量 torch.ones([1, 3, 224, 224]) 完成形状探测，再切换至评估态。'
        'WideResNet50-2 自输入 Stem 至 layer3 共包含 43 个 BN 层（Stem 1 层、layer1 10 层、'
        'layer2 13 层、layer3 19 层），该过程同步刷新了上述层的运行均值、运行方差与批次计数'
        '共 129 项缓冲。保持建库和在线检测的初始化方式一致，使所加载的正常特征库与推理特征表示'
        '保持一致；后续脱离历史归档约束的工程版本迭代中，应统一在严格评估态下采用原生预训练'
        '统计量（Pristine BN）重建特征库。')
    log['4.6'] = 'probe tensor + BN layer distribution added'

    doc.save()
    import json
    print(json.dumps(log, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
