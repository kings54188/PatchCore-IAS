#!/usr/bin/env python3
"""Phase 2 — repair the duplicated equation line and re-lay the problem tables.

* deletes the stray first line of equation (2-3) (the paragraph that repeats
  `PRO(t) = 1/R sum ...` above the numbered equation),
* rebuilds table 3.2 so every metric cell stacks three values vertically
  (V1 style: one run holding `value<w:br/>value<w:br/>value`),
* re-proportions the column widths of the tables the brief calls out, keeping
  every value byte-identical.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lxml import etree

from docxapi import W, XML_SPACE, el, w
from patch_lib import Doc

ROOT = Path('/home/k/projects/exeriment/论文正式版初稿')
DOCX = ROOT / 'work/polished.docx'
TEXT_WIDTH = 9072          # 版心宽（twips）


# ------------------------------------------------------------------ helpers

def set_grid(tbl, widths):
    """Rewrite tblGrid + every tcW so the fixed layout uses `widths`."""
    grid = tbl.find(w('tblGrid'))
    assert grid is not None
    cols = grid.findall(w('gridCol'))
    assert len(cols) == len(widths), (len(cols), len(widths))
    for c, wd in zip(cols, widths):
        c.set(w('w'), str(wd))
    for tr in tbl.findall(w('tr')):
        tcs = tr.findall(w('tc'))
        assert len(tcs) == len(widths), (len(tcs), len(widths))
        for tc, wd in zip(tcs, widths):
            tcpr = tc.find(w('tcPr'))
            tcw = tcpr.find(w('tcW'))
            tcw.set(w('w'), str(wd))
            tcw.set(w('type'), 'dxa')


def set_table_width(tbl, total=TEXT_WIDTH):
    pr = tbl.find(w('tblPr'))
    tw = pr.find(w('tblW'))
    if tw is None:
        tw = el('<w:tblW xmlns:w="%s" w:type="dxa" w:w="0"/>' % W)
        pr.insert(0, tw)
    tw.set(w('type'), 'dxa')
    tw.set(w('w'), str(total))


def set_cell_margins(tbl, top=70, bottom=70, left=55, right=55):
    for tr in tbl.findall(w('tr')):
        for tc in tr.findall(w('tc')):
            tcpr = tc.find(w('tcPr'))
            mar = tcpr.find(w('tcMar'))
            if mar is None:
                mar = el('<w:tcMar xmlns:w="%s"/>' % W)
                tcpr.append(mar)
            for tag, val in (('top', top), ('bottom', bottom),
                             ('left', left), ('right', right)):
                e = mar.find(w(tag))
                if e is None:
                    e = etree.SubElement(mar, w(tag))
                e.set(w('w'), str(val))
                e.set(w('type'), 'dxa')


def cell_paragraphs(tc):
    return tc.findall(w('p'))


def stack_values(tc, values, size='21'):
    """Rewrite a cell so `values` stack vertically inside ONE run (V1 style)."""
    ps = cell_paragraphs(tc)
    assert ps, 'cell has no paragraph'
    p = ps[0]
    # keep the first paragraph's pPr; drop the rest
    for extra in ps[1:]:
        tc.remove(extra)
    for r in p.findall(w('r')):
        p.remove(r)
    rpr = ('<w:rPr xmlns:w="%s"><w:rFonts w:ascii="Times New Roman" '
           'w:hAnsi="Times New Roman" w:eastAsia="宋体"/><w:b w:val="0"/>'
           '<w:color w:val="000000"/><w:sz w:val="%s"/></w:rPr>' % (W, size))
    r = el('<w:r xmlns:w="%s"/>' % W)
    r.append(el(rpr))
    for i, v in enumerate(values):
        if i:
            r.append(el('<w:br xmlns:w="%s"/>' % W))
        t = etree.SubElement(r, w('t'))
        t.text = v
        t.set(XML_SPACE, 'preserve')
    p.append(r)


def set_cell_text(tc, text, size='21', bold=False):
    """Replace a cell's content with a single centred line."""
    ps = cell_paragraphs(tc)
    assert ps
    p = ps[0]
    for extra in ps[1:]:
        tc.remove(extra)
    for r in p.findall(w('r')):
        p.remove(r)
    b = '<w:b/>' if bold else '<w:b w:val="0"/>'
    rpr = ('<w:rPr xmlns:w="%s"><w:rFonts w:ascii="Times New Roman" '
           'w:hAnsi="Times New Roman" w:eastAsia="宋体"/>%s'
           '<w:color w:val="000000"/><w:sz w:val="%s"/></w:rPr>' % (W, b, size))
    r = el('<w:r xmlns:w="%s"/>' % W)
    r.append(el(rpr))
    t = etree.SubElement(r, w('t'))
    t.text = text
    t.set(XML_SPACE, 'preserve')
    p.append(r)


def header_cell(tc, text, size='21'):
    set_cell_text(tc, text, size=size, bold=True)


def pct_widths(pcts, total=TEXT_WIDTH):
    """Turn percentages into integer twips that sum to `total` exactly."""
    raw = [total * p / 100.0 for p in pcts]
    out = [int(round(v)) for v in raw]
    out[-1] += total - sum(out)
    return out


# ------------------------------------------------------------------ phase 2

def main():
    doc = Doc(DOCX)
    log = []

    # ---- (a) delete the stray first line of equation (2-3) --------------------
    # It is the equation paragraph immediately BEFORE the one carrying "(2-3)".
    eq_idx = None
    for i, p in enumerate(doc.kids):
        if doc.is_p(i) and doc.text(i).strip() == '(2-3)':
            eq_idx = i
            break
    assert eq_idx is not None, 'equation (2-3) not found'
    prev = eq_idx - 1
    assert doc.is_p(prev), 'previous node is not a paragraph'
    prev_p = doc.kids[prev]
    prev_math = prev_p.findall(
        './/{http://schemas.openxmlformats.org/officeDocument/2006/math}oMath')
    assert prev_math, 'previous paragraph holds no OMML'
    txt = ''.join(t.text or '' for t in prev_math[0].iter(
        '{http://schemas.openxmlformats.org/officeDocument/2006/math}t'))
    assert 'PRO' in txt and 'AU-PRO@0.30' not in txt, f'unexpected stray: {txt!r}'
    doc.delete(prev)
    log.append('a. deleted duplicated first line of equation (2-3)')

    # ---- (b) table 3.2: stack the three metrics vertically --------------------
    # locate by caption
    cap = doc.find_p(contains='表3.2 完整正常参考条件下的逐类检测结果')
    tbl_i = doc.find_table_after(cap)
    tbl = doc.kids[tbl_i]
    rows = tbl.findall(w('tr'))
    nfixed = 0
    for ri, tr in enumerate(rows):
        if ri == 0:
            continue
        tcs = tr.findall(w('tc'))
        for ci, tc in enumerate(tcs):
            if ci == 0:
                continue
            ps = cell_paragraphs(tc)
            vals = []
            for p in ps:
                # a cell may hold one paragraph with <w:br/> separated values
                cur = []
                for node in p:
                    tag = etree.QName(node).localname
                    if tag == 'r':
                        for ch in node:
                            ctag = etree.QName(ch).localname
                            if ctag == 't':
                                cur.append(ch.text or '')
                            elif ctag == 'br':
                                if cur:
                                    vals.append(''.join(cur))
                                    cur = []
                    elif tag == 'oMath':
                        cur.append(''.join(t.text or '' for t in node.iter(
                            '{http://schemas.openxmlformats.org/officeDocument/2006/math}t')))
                if cur:
                    vals.append(''.join(cur))
            vals = [v for v in vals if v.strip()]
            if len(vals) == 1 and re.fullmatch(r'[\d.]+', vals[0]):
                # the three metrics were concatenated into one run, e.g.
                # "1.00000.89010.9391" -> 1.0000 / 0.8901 / 0.9391
                parts = re.findall(r'\d\.\d{4}', vals[0])
                if len(parts) == 3:
                    vals = parts
            if len(vals) == 3:
                stack_values(tc, vals)
                nfixed += 1
    log.append(f'b. table 3.2: {nfixed} cells re-stacked as three vertical lines')
    # table 3.2 column widths (类别 + 3 methods), keep V1 proportions
    set_grid(tbl, pct_widths([22, 26, 26, 26]))
    set_table_width(tbl)
    set_cell_margins(tbl)

    # ---- (c) re-proportion the tables the brief flags --------------------------
    # table 3.3 / 3.4 : 7 columns, short headers
    for cap_txt in ('表3.3 批归一化初始化状态的单因素对照结果（方案 A，182 张开发验证集）',
                    '表3.4 批归一化初始化状态的单因素对照结果（方案 A，421 张保留测试集）'):
        ci = doc.find_p(contains=cap_txt)
        t = doc.kids[doc.find_table_after(ci)]
        head = t.findall(w('tr'))[0]
        labels = ['类别', 'AUROC-L', 'AUROC-P', 'D1 AP-L', 'D1 AP-P', 'D1 PRO-L', 'D1 PRO-P']
        for tc, lab in zip(head.findall(w('tc')), labels):
            header_cell(tc, lab, size='18')
        set_grid(t, pct_widths([16, 14, 14, 14, 14, 14, 14]))
        set_table_width(t)
        set_cell_margins(t)

    # table 5.1 : 4 columns, POST /api/detect must fit in a few lines
    ci = doc.find_p(contains='表5.1 系统核心 REST API 接口规范')
    t5_1 = doc.kids[doc.find_table_after(ci)]
    set_grid(t5_1, pct_widths([24, 20, 26, 30]))
    set_table_width(t5_1)
    set_cell_margins(t5_1)

    # table 5.2 : tighten vertical padding, single line spacing
    ci = doc.find_p(contains='表5.2 SQLite detections 物理表结构设计')
    t5_2 = doc.kids[doc.find_table_after(ci)]
    set_grid(t5_2, pct_widths([22, 16, 62]))
    set_table_width(t5_2)
    set_cell_margins(t5_2, top=25, bottom=25)
    for tr in t5_2.findall(w('tr')):
        for tc in tr.findall(w('tc')):
            for p in cell_paragraphs(tc):
                sp = p.find(w('pPr') + '/' + w('spacing'))
                if sp is None:
                    ppr = p.find(w('pPr'))
                    sp = el('<w:spacing xmlns:w="%s"/>' % W)
                    ppr.append(sp)
                sp.set(w('line'), '240')
                sp.set(w('lineRule'), 'auto')
                sp.set(w('after'), '0')
                sp.set(w('before'), '0')

    # table 6.4 : 13x6 pure three-line table, explicit A/C per row, no vMerge
    ci = doc.find_p(contains='表6.4 五类对象中心裁剪与四窗口检测性能对比')
    t6_4 = doc.kids[doc.find_table_after(ci)]
    for tr in t6_4.findall(w('tr')):
        for tc in tr.findall(w('tc')):
            tcpr = tc.find(w('tcPr'))
            for vm in tcpr.findall(w('vMerge')):
                tcpr.remove(vm)
            for gs in tcpr.findall(w('gridSpan')):
                tcpr.remove(gs)
    set_grid(t6_4, pct_widths([16, 10, 18, 16, 18, 22]))
    set_table_width(t6_4)
    set_cell_margins(t6_4)

    # table 6.5 : 6 columns, clear headers
    ci = doc.find_p(contains='表6.5 中心裁剪与四窗口离线 GPU 计算成本对比')
    t6_5 = doc.kids[doc.find_table_after(ci)]
    labels = ['类别', '检测方案', '正常库向量条数', 'GPU建库时间(s)', 'GPU预测均值(ms/图)', '预测耗时倍率']
    for tc, lab in zip(t6_5.findall(w('tr'))[0].findall(w('tc')), labels):
        header_cell(tc, lab, size='18')
    set_grid(t6_5, pct_widths([14, 18, 14, 18, 18, 18]))
    set_table_width(t6_5)
    set_cell_margins(t6_5)

    # table 6.7 : 8 columns; the FPR cell must keep "0.3448 (10/29)" on one line
    ci = doc.find_p(contains='表6.7 421 张保留测试集逐类结果')
    t6_7 = doc.kids[doc.find_table_after(ci)]
    labels = ['类别', '方案', 'Image AUROC', 'D1 AP', 'Full AP', 'Full AU-PRO', 'Margin', 'FPR@TPR=1.0']
    for tc, lab in zip(t6_7.findall(w('tr'))[0].findall(w('tc')), labels):
        header_cell(tc, lab, size='18')
    set_grid(t6_7, pct_widths([12, 7, 13, 10, 11, 13, 12, 22]))
    set_table_width(t6_7)
    set_cell_margins(t6_7)

    # table 6.9 : 7 columns, no broken words in the header
    ci = doc.find_p(contains='表6.9 四窗口评分聚合规则的开发集选型结果')
    t6_9 = doc.kids[doc.find_table_after(ci)]
    labels = ['评分规则', '图像AUROC', '图像 AP', 'Normal Max', 'Margin', 'FPR@TPR=1.0', 'grid 图像AUROC']
    for tc, lab in zip(t6_9.findall(w('tr'))[0].findall(w('tc')), labels):
        header_cell(tc, lab, size='18')
    set_grid(t6_9, pct_widths([30, 12, 10, 12, 10, 14, 12]))
    set_table_width(t6_9)
    set_cell_margins(t6_9)

    # tables C1 / C2 / A1 / B1 : give the FPR column room
    for cap_txt, pcts in (
        ('表C1 关键三类在方案 C 等容量配置下的多种子建库稳定性对比',
         [12, 22, 12, 12, 14, 10, 18]),
        ('表C2 五类对象上方案 A 与方案 C 的 Center 中心域定位',
         [14, 8, 14, 16, 12, 12, 24]),
        ('表A1 系统输出及数据库持久化主要字段清单', [22, 14, 24, 40]),
        ('表B1 主要符号及评价指标说明', [24, 76]),
    ):
        ci = doc.find_p(contains=cap_txt)
        t = doc.kids[doc.find_table_after(ci)]
        set_grid(t, pct_widths(pcts))
        set_table_width(t)
        set_cell_margins(t)

    log.append('c. column widths re-proportioned for tables 3.3/3.4/5.1/5.2/6.4/6.5/'
               '6.7/6.9/A1/B1/C1/C2')

    doc.save(DOCX)
    print('\n'.join(log))


if __name__ == '__main__':
    main()
