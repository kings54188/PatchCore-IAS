#!/usr/bin/env python3
"""Chapter 5: keep V1's 5.1-5.5 intact; add the REST API table (5.1) and SQLite table (5.2),
plus the V1.0/V1.1 version framing at the start of 5.5."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from patch_lib import Doc, para
from tablebuild import build_table
import omml

API_ROWS = [
    ['方法与路径', '请求参数', '响应内容', '主要错误状态'],
    ['GET /api/health', '无', 'status、device', '—'],
    ['GET /api/models', '无',
     '模型标识、协议、骨干与层配置、核心集比例、类别与资产在位状态', '—'],
    ['POST /api/detect', 'category、image（必填），threshold（可选）',
     '记录标识、类别、异常分数、结果、推理耗时、模型与特征库摘要、创建时间及四张图像 URL',
     '422（参数或输入校验）、415（格式不支持或不符）、413（超 10 MiB）、503（资产缺失或落盘）、500（推理异常）'],
    ['GET /api/history', 'category、result、limit（1–200，默认 50）',
     '记录列表，随记录附加协议与四张图像 URL', '422（参数非法）'],
    ['GET /api/history/{ident}', '路径参数 ident', '单条记录详情', '404（记录不存在）'],
    ['GET /api/history/{ident}/image/{kind}',
     'ident、kind（original/crop/heatmap/overlay）', '对应 PNG 图像', '404（记录或文件不存在）'],
    ['GET /', '无', '静态页面与前端资源', '—'],
]
API_NOTE = ('注：接口请求参数校验失败统一由框架映射为 HTTP 422；多帧动画拦截为 V1.1 独立发布候选'
            '新增的校验分支，其余路由与响应字段在两版本间保持一致。')

DDL_ROWS = [
    ['字段', 'SQLite 类型', '约束与说明'],
    ['id', 'TEXT', '主键，32 位小写十六进制 UUID，记录与四张结果图像文件名的共同前缀'],
    ['category', 'TEXT', '非空，五类产品之一'],
    ['score', 'REAL', '非空，原始平方距离最大值，未校准'],
    ['result', 'TEXT', '非空，当前记录为 uncalibrated'],
    ['threshold', 'REAL', '可空，未校准时为 NULL'],
    ['threshold_source', 'TEXT', '非空，未校准时为 none'],
    ['inference_seconds', 'REAL', '非空，仅统计预测器调用耗时'],
    ['model', 'TEXT', '非空，模型标签'],
    ['bank_sha256', 'TEXT', '非空，本次所用特征库文件的 SHA-256 摘要'],
    ['created_at', 'TEXT', '非空，默认由 SQLite 的 strftime 函数生成 ISO-8601 时间戳'],
]
DDL_NOTE = ('注：当前建表语句未创建显式二级索引，历史查询仅依赖 id 主键索引并按 '
            'created_at DESC, id DESC 排序。若后续检测记录规模增长，可按 (category, created_at) '
            '建立复合索引优化分页查询。')

SQL_LEAD = ('SQLite 检测记录表 detections 的物理结构与字段约束如表 5.2 所示。表中仅列出实际落库的'
            '物理列，协议标签与四张图像 URL 均由接口按记录内容动态派生，不占用数据库列。')

VER_LEAD = ('本文系统依次形成两个演进版本：V1.0 基准原型完成类别选择、图像检测、四视图展示、'
            '历史查询与存储失败回滚等主体功能，并通过 26 项历史回归测试；V1.1 独立发布候选在保持'
            '算法权重、特征库与推理链路完全不变的前提下，补充多帧 APNG 输入拦截、数据库触发器'
            '故障注入与 42 项 CPU 回归测试，用于发布前验收。下文的异常处理机制对两版本共同有效，'
            '差异之处单独说明。')


def main():
    doc = Doc()

    # ---- 5.2 tail: REST API table -------------------------------------------------
    api_anchor = doc.find_p(prefix='操作者选定产品类别并提交图像')
    api_lead = para('系统对外提供健康检查、模型信息查询、图像检测与历史记录查询四组接口，核心 REST API 的'
                    '路径、参数与主要错误状态如表 5.1 所示。接口统一返回 JSON 对象，图像检测采用 '
                    'multipart 表单上传，四张结果图像通过独立的图像查询端点按记录标识与图像类型访问。')
    api_cap = para('表5.1 系统核心 REST API 接口规范', indent=False, caption=True, size='21')
    api_tbl = build_table(API_ROWS, [3200, 2400, 2472, 1000], omml.element, size='18',
                          center_cols={0}, left_cols={1, 2, 3})
    api_note = para(API_NOTE, indent=False, fignote=True, size='18')
    doc.insert_after(api_anchor, [api_lead, api_cap, api_tbl, api_note])
    print('5.2 table 5.1 inserted')

    # ---- 5.4 tail: SQLite DDL table -----------------------------------------------
    ddl_anchor = doc.find_p(prefix='每次成功检测生成独立的 UUID')
    doc.insert_after(ddl_anchor, [
        para(SQL_LEAD),
        para('表5.2 SQLite detections 物理表结构设计', indent=False, caption=True, size='21'),
        build_table(DDL_ROWS, [2400, 1600, 5072], omml.element, size='18',
                    center_cols={1}, left_cols={0, 2}),
        para(DDL_NOTE, indent=False, fignote=True, size='18'),
    ])
    print('5.4 table 5.2 inserted')

    # ---- 5.5 opening: V1.0 / V1.1 framing ----------------------------------------
    v_anchor = doc.find_p(prefix='输入端检查类别、文件类型、图像格式和尺寸')
    doc.insert_before(v_anchor, [para(VER_LEAD)])
    print('5.5 version framing inserted')

    doc.save()


if __name__ == '__main__':
    main()
