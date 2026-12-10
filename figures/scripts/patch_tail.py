#!/usr/bin/env python3
"""Chapter 7, appendices A/B/C repairs."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omml
from patch_lib import Doc, para
from tablebuild import build_table


def main():
    doc = Doc()
    ml = omml.element

    # ---------------- 7.1 items (3)(4) update + new (5)
    i3 = doc.find_p(prefix='（3）完成多类别工业表面异常检测 Web 系统')
    doc.replace_text(
        i3,
        '（3）完成多类别工业表面异常检测 Web 系统，实现类别选择、图像检测、结果可视化与检测记录'
        '管理。功能测试验证了检测与结果管理流程；五类代表样本的 CPU 与历史 GPU 最大评分差为 '
        '0.000844，平滑异常图最大 RMSE 为 0.000576；V1.1 独立发布候选通过 42 项 CPU 回归测试，'
        '同机复测直接预测器中位耗时 0.81 s、端到端 HTTP 中位数 1.20 s，验证了本地 CPU 环境下的'
        '工程可行性。')
    i4 = doc.find_p(prefix='（4）构建面向中心裁剪视野缺失的四窗口扩展实验方案')
    doc.replace_text(
        i4,
        '（4）构建面向中心裁剪视野缺失的四窗口扩展实验方案，在网格类上改善了边缘缺陷定位，'
        'Full AU-PRO@0.30 由 0.8080 提高至 0.9485；同卡 RTX 3090 实测表明四窗口建库与预测开销'
        '分别为中心裁剪的 3.12 倍与 3.41 倍，由此明确在线保留单中心基准、离线按需采用四窗口的'
        '工程边界。')
    item5 = para('（5）在方案冻结后于 421 张独立保留测试集完成一次性泛化验证：方案 A 五类图像 AUROC '
                 '达 0.9938、裁剪域汇总像素 AP 达 0.6148、AU-PRO@0.30 达 0.9410，方案 C 完整原图域'
                 '像素 AP 达 0.5974、AU-PRO@0.30 达 0.9394；BN 单因素对照表明 Legacy BN 与 Pristine BN '
                 '对五类宏平均指标的影响不超过 0.006，不改变选型结论；以融合画布 Top-K 平均（K=256）'
                 '替代四窗口最大值，可将保留集图像 AUROC 由 0.9918 提至 0.9936、FPR@TPR=1.0 由 '
                 '0.1157 降至 0.0760，在零额外检索成本下改善了分数分离。')
    doc.insert_after(i4, [item5])
    print('7.1 (3)(4) updated, (5) appended')

    # ---------------- 7.2 first sentence
    i72 = doc.find_p(prefix='本文的实验评价基于五类公开图像的同一开发验证集')
    old = doc.text(i72)
    new = old.replace(
        '本文的实验评价基于五类公开图像的同一开发验证集，尚需使用独立样本与真实生产图像进一步评价泛化能力。',
        '本文实验结论已在 421 张独立保留测试集完成一次性泛化验证，并通过单因素对照解耦了 BN 初始化影响，'
        '但仍需在真实产线多工况图像上进一步验证。')
    assert new != old, old[:60]
    doc.replace_text(i72, new)
    print('7.2 first sentence updated')

    # ---------------- 表A1: add 归属层级 column
    capa1 = doc.find_p(prefix='表A1 系统输出及数据库持久化主要字段清单')
    tbla1 = capa1 + 1
    old_rows = doc.table_rows(tbla1)
    assert old_rows[0] == ['字段标识', '类型与示例', '字段语义与约束说明'], old_rows[0]
    a1 = [
        ['字段标识', '归属层级', '类型与示例', '字段语义与约束说明'],
        ['id', '数据库列', '字符串（32 位十六进制 UUID）', '单次检测的唯一记录主键，同时作为四张结果 PNG 的文件名前缀'],
        ['category', '数据库列', '枚举字符串（如 metal_nut）', '操作者显式选取的五类产品之一，决定所用正常特征库'],
        ['score', '数据库列', '浮点数（如 6.555359）', '原始 28×28 平方距离网格最大值，未校准且不代表概率'],
        ['result / threshold / threshold_source', '数据库列', 'uncalibrated / 空值 / none',
         '新记录显式标注未设判定阈值，仅作人工复核参考；threshold 可空'],
        ['inference_seconds', '数据库列', '浮点数（秒）',
         '仅覆盖预测器调用（含中心裁剪与模型计算），不含排队、冷加载、渲染与落盘'],
        ['model / bank_sha256', '数据库列', '字符串', '模型标签与本次所用正常特征库文件的 SHA-256 摘要'],
        ['created_at', '数据库列', 'ISO-8601 时间戳', '记录入库时由 SQLite 默认值自动生成'],
        ['protocol', '接口派生字段', '常量字符串（D1 crop224-empty-gt-v4）',
         '输入协议标签，由接口按记录内容动态附加，不落库'],
        ['original_url / crop_url / heatmap_url / overlay_url', '接口派生字段', 'URL 字符串',
         '四张结果 PNG 的访问路径，由记录标识与图像类型动态拼接，不落库'],
    ]
    old_tbl = doc.kids[tbla1]
    old_tbl.addprevious(build_table(a1, [2200, 1200, 2400, 3272], ml, size='18',
                                    center_cols={1}, left_cols={0, 2, 3}))
    doc.body.remove(old_tbl)
    doc._refresh()
    print('表A1 rebuilt with 归属层级 column')

    # ---------------- 表B1: caption above table already; fix Pristine BN row + Margin row
    capb1 = doc.find_p(prefix='表B1 主要符号及评价指标说明')
    tblb1 = capb1 + 1
    b1 = [
        ['缩写或标识', '中文含义与本文边界说明'],
        ['M0', '正式在线原型固定配置：WideResNet50-2 骨干、V1 Legacy BN、10% 核心集库、FAISS k=1 平方距离最大值'],
        ['方案 A / B / C', '视野对照三路配置：A 沿用 M0 保持高宽比的短边 256 缩放与中心 224 裁剪；'
                            'B 将整图直接缩放为 224×224；C 将图像缩放为 256×256 画布后取四个重叠 224 '
                            '窗口（离线方案）'],
        ['D1 / Center / Full', '三个空间评价域：D1 为 224 裁剪域；Center 为原图共同中心域；Full 为完整原图分辨率域'],
        ['V1 Legacy BN', 'M0 及方案 A/C 初始化状态：加载阶段训练态探测一次刷新 43 个 BN 层 129 项缓冲后转评估态'],
        ['Pristine BN', '第 3.3.2 节 BN 单因素对照与第 3.4 节少量参考实验所用初始化状态：形状探测后严格'
                         '重加载预训练权重参数以恢复原生 BN 统计量'],
        ['Margin', '分离余量 $\\mathrm{Margin} = S_{\\min}^{\\mathrm{anom}} - S_{\\max}^{\\mathrm{norm}}$，'
                   '衡量同类正常图与异常图分数的分离程度'],
        ['FPR@TPR=1.0', '以最低异常分为门槛计算的正常图像越界比例（分母为正常图数），用于诊断分数分离与'
                        '阈值迁移风险'],
        ['Pooled Pixel AP', '按类别在指定评价域合并全部开发样本像素，按式(2-2)计算的平均精度（区别于单图局部 AP）'],
        ['AU-PRO@0.30', '连通缺陷区域相对重叠率（PRO）在非缺陷像素 $\\mathrm{FPR} \\in [0, 0.30]$ 区间内的'
                        '归一化积分面积'],
    ]
    old_tbl = doc.kids[tblb1]
    old_tbl.addprevious(build_table(b1, [2100, 6972], ml, size='18', center_cols={0}, left_cols={1}))
    doc.body.remove(old_tbl)
    doc._refresh()
    print('表B1 rebuilt (Pristine BN corrected, Margin formula restored)')

    # ---------------- 表C1: FPR column with exact fractions
    capc1 = doc.find_p(prefix='表C1 关键三类在')
    tblc1 = capc1 + 1
    c1 = [
        ['类别', '随机种子与来源批次', 'Image AUROC', 'Full Pixel AP', 'Full AU-PRO@0.30', 'Margin',
         'FPR@TPR=1.0（越界/正常）'],
        ['grid', 'seed=0（早期批次）', '1.0000', '0.3573', '0.9485', '0.1259', '0.0000（0/6）'],
        ['grid', 'seed=1（最终 GPU 批）', '0.9804', '0.3612', '0.9520', '−0.0592', '0.3333（2/6）'],
        ['grid', 'seed=2（最终 GPU 批）', '1.0000', '0.3527', '0.9518', '0.0469', '0.0000（0/6）'],
        ['screw', 'seed=0（早期批次）', '0.9653', '0.4550', '0.9832', '−0.7525', '0.2500（3/12）'],
        ['screw', 'seed=1（最终 GPU 批）', '0.9792', '0.4628', '0.9842', '−0.6508', '0.0833（1/12）'],
        ['screw', 'seed=2（最终 GPU 批）', '0.9676', '0.4554', '0.9822', '−0.6273', '0.2500（3/12）'],
        ['cable', 'seed=0（早期批次）', '1.0000', '0.7012', '0.9372', '0.0044', '0.0000（0/17）'],
        ['cable', 'seed=1（最终 GPU 批）', '1.0000', '0.7034', '0.9408', '0.0635', '0.0000（0/17）'],
        ['cable', 'seed=2（最终 GPU 批）', '0.9979', '0.7024', '0.9394', '−0.0342', '0.0588（1/17）'],
    ]
    old_tbl = doc.kids[tblc1]
    old_tbl.addprevious(build_table(c1, [900, 2100, 1150, 1150, 1350, 980, 1442], ml, size='18',
                                    center_cols=set(range(2, 7)), left_cols={1}))
    doc.body.remove(old_tbl)
    doc._refresh()
    doc.replace_text(capc1, '表C1 关键三类在方案 C 等容量配置下的多种子建库稳定性对比（$M_C = M_A$）')
    print('表C1 rebuilt with exact FPR fractions')

    # ---------------- 表C2: 臂 -> 方案, ζ -> FPR@TPR=1.0, add macro rows
    capc2 = doc.find_p(prefix='表C2 五类对象上')
    tblc2 = capc2 + 1
    c2 = [
        ['类别', '方案', 'Center Pixel AP', 'Center AU-PRO@0.30', 'Normal Max', 'Margin',
         'FPR@TPR=1.0（越界/正常）'],
        ['grid', 'A', '0.3498', '0.9383', '1.9116', '−0.5804', '1.0000（6/6）'],
        ['grid', 'C', '0.3728', '0.9665', '1.6987', '0.1259', '0.0000（0/6）'],
        ['cable', 'A', '0.7047', '0.9240', '3.9284', '0.1027', '0.0000（0/17）'],
        ['cable', 'C', '0.7014', '0.9177', '4.1224', '0.0044', '0.0000（0/17）'],
        ['screw', 'A', '0.4732', '0.9789', '2.4413', '−0.8397', '0.1667（2/12）'],
        ['screw', 'C', '0.4598', '0.9794', '2.3917', '−0.7525', '0.2500（3/12）'],
        ['metal_nut', 'A', '0.8905', '0.9391', '2.8314', '0.2991', '0.0000（0/7）'],
        ['metal_nut', 'C', '0.8947', '0.9401', '3.3558', '−0.0943', '0.1429（1/7）'],
        ['transistor', 'A', '0.7326', '0.9325', '2.7509', '1.0806', '0.0000（0/18）'],
        ['transistor', 'C', '0.7235', '0.9017', '3.0835', '0.8307', '0.0000（0/18）'],
        ['五类宏平均', 'A', '0.6302', '0.9426', '2.7727', '0.0125', '0.2333'],
        ['五类宏平均', 'C', '0.6304', '0.9411', '2.9304', '0.0228', '0.0786'],
    ]
    old_tbl = doc.kids[tblc2]
    old_tbl.addprevious(build_table(c2, [1150, 700, 1300, 1450, 1150, 1050, 2272], ml, size='18',
                                    center_cols=set(range(1, 7))))
    doc.body.remove(old_tbl)
    doc._refresh()
    doc.replace_text(capc2, '表C2 五类对象上方案 A 与方案 C 的 Center 中心域定位、分数间隔 Margin '
                             '与误报风险（$seed=0$，等容量）')
    print('表C2 rebuilt (方案 / FPR 表头, macro rows added)')

    doc.save()


if __name__ == '__main__':
    main()
