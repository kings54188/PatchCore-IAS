#!/usr/bin/env python3
"""Chapter 3: insert env table (3.1), renumber old 3.1 -> 3.2 with macro-average row,
append BN single-factor tables 3.3/3.4 and their analysis."""
from __future__ import annotations

import sys
from pathlib import Path
from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docxapi import el, w
from patch_lib import Doc, para
from tablebuild import build_table, TEXT_WIDTH_DXA

ENV_ROWS = [
    ['类别', '项目', '配置'],
    ['本地 CPU 环境', '处理器与内存', 'Intel Core i5-1155G7（4 物理核 / 8 线程，2.50 GHz）；14.9 GiB'],
    ['本地 CPU 环境', '操作系统', 'Ubuntu 26.04.1 LTS，内核 7.0.0-44-generic'],
    ['本地 CPU 环境', 'Python 与深度学习库', 'Python 3.12.15；PyTorch 2.11.0+cpu；torchvision 0.26.0+cpu'],
    ['本地 CPU 环境', '检索与系统依赖', 'FAISS 1.13.2（CPU）；NumPy 2.5.4；SciPy 1.18.1；scikit-learn 1.9.1'],
    ['本地 CPU 环境', 'Web 与存储', 'FastAPI 0.162.2；Uvicorn 0.54.0；SQLite 3.53.1；Pillow 11.3.0'],
    ['云端 GPU 环境', '显卡与显存', 'NVIDIA GeForce RTX 3090，24 GiB'],
    ['云端 GPU 环境', '处理器与内存', 'Intel Xeon Gold 6148（实例 CPU 配额 6 核）；60 GiB'],
    ['云端 GPU 环境', '操作系统与驱动', 'Ubuntu（Linux 5.15.0-25-generic）；NVIDIA 驱动 580.95.05；CUDA 12.8；cuDNN 9.7.0.1'],
    ['云端 GPU 环境', 'Python 与深度学习库', 'Python 3.11.12；PyTorch 2.7.0+cu128；torchvision 0.22.0+cu128；FAISS 1.14.1（GPU）'],
]
ENV_NOTE = ('注：本地软件功能测试、回归测试及两版本 CPU 性能测试均在同一台物理主机（i5-1155G7）'
            '上完成；云端 GPU 实验统一采用 FP32 精度，并在 cuDNN 卷积允许 TF32、矩阵乘不允许 TF32 '
            '的设置下运行，以与归档特征库的建库环境保持一致。')

AA_ROWS = [
    ['类别', '图像 AUROC-L', '图像 AUROC-P', 'D1 汇总 AP-L', 'D1 汇总 AP-P', 'D1 AU-PRO-L', 'D1 AU-PRO-P'],
    ['metal_nut', '1.0000', '1.0000', '0.8906', '0.9071', '0.9388', '0.9421'],
    ['screw', '0.9583', '0.9792', '0.4705', '0.4707', '0.9788', '0.9773'],
    ['cable', '0.9979', '0.9979', '0.7038', '0.7113', '0.9235', '0.9208'],
    ['transistor', '1.0000', '1.0000', '0.7365', '0.7176', '0.9373', '0.9267'],
    ['grid', '0.9412', '0.9412', '0.3399', '0.3552', '0.9344', '0.9420'],
    ['五类等权宏平均', '0.9795', '0.9836', '0.6282', '0.6324', '0.9426', '0.9418'],
]
BA_ROWS = [
    ['类别', '图像 AUROC-L', '图像 AUROC-P', 'D1 汇总 AP-L', 'D1 汇总 AP-P', 'D1 AU-PRO-L', 'D1 AU-PRO-P'],
    ['metal_nut', '1.0000', '1.0000', '0.8873', '0.9049', '0.9406', '0.9437'],
    ['screw', '0.9830', '0.9776', '0.3984', '0.3982', '0.9647', '0.9591'],
    ['cable', '0.9970', '0.9920', '0.7059', '0.7189', '0.9382', '0.9411'],
    ['transistor', '1.0000', '1.0000', '0.6700', '0.6637', '0.9233', '0.9198'],
    ['grid', '0.9867', '0.9967', '0.4067', '0.4124', '0.9346', '0.9393'],
    ['五类等权宏平均', '0.9933', '0.9932', '0.6137', '0.6196', '0.9403', '0.9406'],
]
W7 = [1760, 1290, 1290, 1180, 1180, 1186, 1186]
W3 = [1300, 2300, 5472]
W6 = [2140, 1240, 1424, 1424, 1424, 1420]

BN_NOTE = ('注：L 为 Legacy BN（训练态形状探测一次刷新 43 层 129 项缓冲后切评估态），P 为 Pristine BN'
           '（形状探测后严格重载预训练权重恢复原生统计量，刷新 0 层 0 项缓冲）；两表指标列简称依次'
           '对应图像 AUROC、D1 汇总像素 AP 与 D1 AU-PRO@0.30。')

BN_LEAD = ('为检验历史归档特征库所采用的 V1 Legacy BN 初始化是否会影响上述选型结论，本文在相同的'
           '云端 RTX 3090 环境、全量正常训练图像与 10% 核心集配置下，分别采用 Legacy BN 与严格评估态'
           '原生统计量（Pristine BN）独立重新构建正常特征库并执行推理，开展单因素对照，分别于 182 张'
           '开发验证集与 421 张独立保留测试集上评价，结果见表 3.3 与表 3.4。')
BN_ANALYSIS = ('表 3.3 与表 3.4 显示，两种初始化方式在开发集上的五类宏平均差值（P − L）依次为图像 '
               'AUROC +0.0041、D1 汇总像素 AP +0.0042、AU-PRO@0.30 −0.0008；在 421 张保留测试集上'
               '分别为 −0.0001、+0.0059、+0.0003，均未超过 0.006。逐类看，仅螺钉类开发集图像 AUROC '
               '出现 0.0209 波动，其余类别变化幅度均小于 0.019。由此可见，BN 初始化状态虽会带来小幅'
               '数值波动，但不改变 PatchCore 在五类定位指标上的总体优势与模型选型结论；本文在线系统'
               '沿用与归档特征库一致的 Legacy BN 初始化，以保持与历史验收基准的严格数值复现。')


def main():
    doc = Doc()
    ml = __import__('omml').element

    # --- 1) capture the old 表3.1 caption/table/note nodes before mutating
    cap31 = doc.find_p(prefix='表3.1 完整正常参考条件下的逐类检测结果')
    tbl31 = cap31 + 1
    assert doc.is_tbl(tbl31), tbl31
    old_rows = doc.table_rows(tbl31)
    assert old_rows[0] == ['类别', 'PatchCore', 'AnomalyDINO', 'EfficientAD-S'], old_rows[0]

    # --- 2) rebuild old table as 表3.2 with the macro-average row
    rows32 = [old_rows[0]] + [
        [r[0], '\n'.join([r[1][i:i+6] for i in range(0, 18, 6)]),
         r[2], r[3]] for r in old_rows[1:]
    ] if False else [old_rows[0]] + old_rows[1:] + [
        ['五类等权宏平均', '0.9799\n0.6289\n0.9425',
         '0.9798\n0.5719\n0.9021', '0.9577\n0.5797\n0.8120']]
    # split the triple values into three lines per cell like V1 did
    new32 = build_table(rows32, [2428, 2214, 2214, 2216], ml, size='21',
                        center_cols={1, 2, 3})
    old_tbl = doc.kids[tbl31]
    old_tbl.addprevious(new32)
    doc.body.remove(old_tbl)
    doc._refresh()

    # --- 3) caption 3.1 -> 3.2
    cap32 = doc.find_p(prefix='表3.1 完整正常参考条件下的逐类检测结果')
    doc.replace_text(cap32, '表3.2 完整正常参考条件下的逐类检测结果（D1 裁剪域）')
    # body reference "表3.1 进一步列出" -> 表3.2
    ref = doc.find_p(prefix='表3.1 进一步列出')
    doc.replace_text(ref, doc.text(ref).replace('表3.1', '表3.2'))

    # --- 4) insert env table 3.1 into 3.2 实验设计 (after its first paragraph)
    anchor = doc.find_p(prefix='实验包括全量正常参考和少量正常参考两种条件')
    env_cap = para('表3.1 实验与系统运行软硬件环境配置', indent=False, caption=True, size='21')
    env_tbl = build_table(ENV_ROWS, [1200, 2200, 5672], ml, size='21',
                          center_cols={0, 1}, left_cols={2})
    env_note = para(ENV_NOTE, indent=False, fignote=True, size='21')
    doc.insert_after(anchor, [env_cap, env_tbl, env_note])

    # --- 5) append BN single-factor tables at the end of 3.3.2
    tail = doc.find_p(prefix='逐类结果显示，PatchCore 在金属螺母')
    lead = para(BN_LEAD)
    cap33 = para('表3.3 批归一化初始化状态的单因素对照结果（方案 A，182 张开发验证集）',
                 indent=False, caption=True, size='21')
    t33 = build_table(AA_ROWS, W7, ml, size='21', center_cols=set(range(1, 7)))
    cap34 = para('表3.4 批归一化初始化状态的单因素对照结果（方案 A，421 张保留测试集）',
                 indent=False, caption=True, size='21')
    t34 = build_table(BA_ROWS, W7, ml, size='21', center_cols=set(range(1, 7)))
    note = para(BN_NOTE, indent=False, fignote=True, size='21')
    analysis = para(BN_ANALYSIS)
    doc.insert_after(tail, [lead, cap33, t33, cap34, t34, note, analysis])

    doc.save()
    print('chapter 3 patched: env table 3.1 inserted, 表3.1->表3.2 + macro row, BN tables 3.3/3.4 added')


if __name__ == '__main__':
    main()
