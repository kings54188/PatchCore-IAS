#!/usr/bin/env python3
"""Chapter 6: rebuild table 6.3/6.4/6.5, add mechanism text, insert section 6.6 (holdout + aggregation)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omml
from patch_lib import Doc, para
from tablebuild import build_table

# ---------------------------------------------------------------- 表6.3 (3 cols)
T63 = [
    ['系统版本', '测试项目', '实测结果'],
    ['V1.0 基准原型', '首次加载及端到端检测请求', '3.625 s'],
    ['V1.0 基准原型', '切换类别端到端请求', '1.929–2.143 s'],
    ['V1.0 基准原型', '同类缓存命中端到端请求（中位数）', '0.712–1.005 s'],
    ['V1.0 基准原型', '进程峰值常驻内存（RSS）', '1508.3 MiB'],
    ['V1.1 发布候选', '五类模型冷加载耗时', '1.50–2.47 s（中位数 1.71 s）'],
    ['V1.1 发布候选', '直接预测器单图调用耗时', '0.76–0.95 s（中位数 0.81 s）'],
    ['V1.1 发布候选', '同类缓存命中 HTTP 端到端耗时', '1.04–1.58 s（中位数 1.20 s）'],
    ['V1.1 发布候选', '切换类别端到端请求耗时', '2.62–3.02 s（中位数 2.89 s）'],
    ['V1.1 发布候选', '进程峰值常驻内存（RSS）', '1704.7 MiB'],
]
T63_NOTE = ('注：两版本测试均在同一本地主机（i5-1155G7，14.9 GiB）完成；预测器调用耗时仅含图像'
            '裁剪与模型推理，不含排队、冷加载、渲染、落盘及 HTTP 传输；端到端耗时包含解码校验、'
            '推理、热图渲染、四张 PNG 落盘与 SQLite 提交。低后台负载下 V1.1 直接预测器调用耗时'
            '可达 0.599–0.771 s。')

# ---------------------------------------------------------------- 表6.4 (6 cols) 13 rows
T64 = [
    ['类别', '方案', 'Image AUROC', 'Image AP', 'Full Pixel AP', 'Full AU-PRO@0.30'],
    ['grid', 'A', '0.9412', '0.9847', '0.3135', '0.8080'],
    ['grid', 'C', '1.0000', '1.0000', '0.3573', '0.9485'],
    ['cable', 'A', '1.0000', '1.0000', '0.7043', '0.9395'],
    ['cable', 'C', '1.0000', '1.0000', '0.7012', '0.9372'],
    ['screw', 'A', '0.9583', '0.9825', '0.4658', '0.9664'],
    ['screw', 'C', '0.9653', '0.9868', '0.4550', '0.9832'],
    ['metal_nut', 'A', '1.0000', '1.0000', '0.8873', '0.9491'],
    ['metal_nut', 'C', '0.9951', '0.9989', '0.8928', '0.9540'],
    ['transistor', 'A', '1.0000', '1.0000', '0.7323', '0.9477'],
    ['transistor', 'C', '1.0000', '1.0000', '0.7150', '0.9190'],
    ['五类宏平均', 'A', '0.9799', '0.9934', '0.6207', '0.9221'],
    ['五类宏平均', 'C', '0.9921', '0.9971', '0.6243', '0.9484'],
]
T64_NOTE = ('注：表中为 182 张开发验证集上的等容量对照（seed=0）；末两行为按未舍入原始浮点结果'
            '计算的五类等权宏平均。')

MECH_TEXT = (
    '结合逐类结果与建库规模，四窗口方案的类别分化可归纳为三点。第一，纹理类边缘恢复收益：'
    'grid 开发集含 6 张正常图与 17 张异常图（共 102 对），方案 A 的图像 AUROC 为 96/102≈0.9412，'
    '14 张异常样本的全图缺陷响应未被中心窗覆盖，方案 C 将其全部纳入检测范围后图像 AUROC 升至 '
    '1.0000、Full AU-PRO@0.30 升至 0.9485。第二，物体类定位保持与分离余量退化：在 metal_nut、'
    'cable、transistor 上，四窗口将 Normal Max 分别抬升 +0.5244、+0.1940、+0.3326，'
    'metal_nut 的 Margin 由 +0.2991 收窄至 −0.0943，说明画布拼接后正常样本的边角离群响应被'
    '放大；cable 与 transistor 的 Full AU-PRO@0.30 分别微降 0.0023 与 0.0287。第三，中心区域的'
    '平滑效应：四窗口画布中心 192×192 区域被全部 4 个窗口同时覆盖（占画布 56.25%、中心域 '
    '73.47%），重叠区按覆盖数取算术平均会削弱中心细小缺陷的峰值响应，screw 的 Full Pixel AP '
    '因此由 0.4658 微降至 0.4550，但其 Full AU-PRO@0.30 仍由 0.9664 升至 0.9832。'
    '综上，grid 的排序与定位全面提升，screw 的图像 AUROC（0.9583→0.9653）与 Full AU-PRO@0.30'
    '（0.9664→0.9832）提高而 Full Pixel AP 微降（0.4658→0.4550），metal_nut 图像 AUROC 微降至'
    ' 0.9951，transistor 的 Full Pixel AP（0.7323→0.7150）与 Full AU-PRO@0.30（0.9477→0.9190）'
    '回落。完整的中心域与分数间隔诊断见附录 C。')

# ---------------------------------------------------------------- 表6.5 (6 cols)
T65 = [
    ['类别', '检测方案', '正常库向量条数', 'GPU 建库时间（s）', 'GPU 预测均值（ms/图）', '相对方案 A 预测耗时倍率'],
    ['metal_nut', 'A（中心裁剪）', '17248', '22.6', '39.5', '1.00'],
    ['metal_nut', 'C（四窗口）', '17248', '72.7', '142.6', '3.61'],
    ['screw', 'A（中心裁剪）', '25088', '39.0', '42.1', '1.00'],
    ['screw', 'C（四窗口）', '25088', '132.3', '144.9', '3.44'],
    ['cable', 'A（中心裁剪）', '17561', '28.3', '44.9', '1.00'],
    ['cable', 'C（四窗口）', '17561', '80.6', '141.1', '3.14'],
    ['transistor', 'A（中心裁剪）', '16699', '27.0', '41.3', '1.00'],
    ['transistor', 'C（四窗口）', '16699', '74.4', '142.5', '3.45'],
    ['grid', 'A（中心裁剪）', '20697', '29.2', '41.3', '1.00'],
    ['grid', 'C（四窗口）', '20697', '95.9', '142.7', '3.45'],
    ['五类宏平均', 'A', '—', '29.2', '41.8', '1.00'],
    ['五类宏平均', 'C', '—', '91.2', '142.7', '3.41'],
]
T65_NOTE = ('注：两方案在同一 RTX 3090 实例、同一批次及相同精度策略（FP32，cuDNN 允许 TF32）下'
            '实测，特征库向量条数与归档一致；建库时间为特征提取与核心集采样耗时之和，预测耗时'
            '包含张量处理与原图回映，不含 Web 传输与持久化。')

T65_TEXT = ('表 6.5 表明，四窗口的离线 GPU 建库时间约为中心裁剪的 2.76–3.39 倍（五类宏平均 3.12 倍），'
            '单图预测耗时约为 3.14–3.61 倍（宏平均 3.41 倍），建库阶段峰值显存由 1011–1379 MiB 升至 '
            '3213–4687 MiB。结合网格类边缘定位收益、物体类检测表现及计算成本，当前在线 Web 系统'
            '保留高效稳健的单中心检测模块，四窗口作为面向边缘缺陷检测需求的离线扩展方案。')


def main():
    doc = Doc()
    ml = omml.element

    # ---------- 表6.3
    cap = doc.find_p(prefix='表6.3 系统 CPU 运行性能测试结果')
    old = doc.kids[cap + 1]
    assert doc.is_tbl(cap + 1)
    old.addprevious(build_table(T63, [2000, 4300, 2772], ml, size='21',
                                center_cols={0}, left_cols={1, 2}))
    doc.body.remove(old)
    doc._refresh()
    note = doc.find_p(prefix='注：两组测试的硬件与计时口径不同')
    doc.replace_text(note, T63_NOTE.replace('注：', '注：', 1))
    doc.kids[note].find('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}pPr').find(
        '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}jc').set(
        '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val', 'both')
    print('表6.3 rebuilt (9 data rows, log-style wording removed)')

    # ---------- 6.1 tail sentence
    i61 = doc.find_p(prefix='全量正常参考条件下，基准检测模块的五类 Image AUROC')
    doc.replace_text(i61, doc.text(i61).rstrip('。') + '。方案冻结后在 421 张独立保留测试集上的'
                                                    '泛化验证见第 6.6.1 节。')

    # ---------- 表6.4 + mechanism paragraph
    cap = doc.find_p(prefix='表6.4 五类对象中心裁剪与四窗口检测性能对比')
    old = doc.kids[cap + 1]
    old.addprevious(build_table(T64, [1420, 760, 1800, 1600, 1746, 1746], ml, size='18',
                                center_cols={1, 2, 3, 4, 5}))
    doc.body.remove(old)
    doc._refresh()
    para64 = doc.find_p(prefix='按原始结果计算五类等权宏平均')
    doc.replace_text(para64, MECH_TEXT)
    print('表6.4 rebuilt (13 rows, A/C per row) + mechanism text')

    # ---------- 表6.5 + cost analysis
    cap = doc.find_p(prefix='表6.5 中心裁剪与四窗口离线 GPU 计算成本对比')
    old = doc.kids[cap + 1]
    old.addprevious(build_table(T65, [1300, 1560, 1400, 1560, 1660, 1592], ml, size='18',
                                center_cols={2, 3, 4, 5}, left_cols={0, 1}))
    doc.body.remove(old)
    doc._refresh()
    # caption update with the same-arm wording
    doc.replace_text(cap, '表6.5 中心裁剪与四窗口离线 GPU 计算成本对比（同卡 RTX 3090，等容量，seed=0）')
    i65 = doc.find_p(prefix='表6.5中，四窗口的离线 GPU 单图预测耗时')
    doc.replace_text(i65, T65_TEXT)
    # attach the note after the table
    tail = doc.find_p(prefix='表 6.5 表明')
    doc.insert_before(tail, [para(T65_NOTE, indent=False, fignote=True, size='21')])
    print('表6.5 rebuilt (13 rows) + cost text')

    doc.save()


if __name__ == '__main__':
    main()
