#!/usr/bin/env python3
"""Phase 2d — widen the few columns whose short labels still wrap.

The audit in `wrap_audit.py` shows three kinds of avoidable wrap:

  * 表 3.3 / 3.4  first column: "五类等权宏平均" needs ~17.4% of the text width,
  * 表 6.9        first column: "Agg-2（融合画布 Top-K 平均，K=64）" needs ~36%,
  * 表 C1 / C2    headers: "Image AUROC" / "FPR@TPR=1.0（越界/正常）" need a
    little more room.

Only the column widths change; no cell content is touched.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent))

from textfit import width_twips

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
TEXT_WIDTH = 9072


def q(t):
    return W + t


def set_grid(tbl, widths):
    grid = tbl.find(q('tblGrid'))
    cols = grid.findall(q('gridCol'))
    for c, wd in zip(cols, widths):
        c.set(q('w'), str(wd))
    for tr in tbl.findall(q('tr')):
        for tc, wd in zip(tr.findall(q('tc')), widths):
            tcpr = tc.find(q('tcPr'))
            tcw = tcpr.find(q('tcW'))
            tcw.set(q('w'), str(wd))
            tcw.set(q('type'), 'dxa')


def pct(pcts):
    raw = [TEXT_WIDTH * p / 100.0 for p in pcts]
    out = [int(round(v)) for v in raw]
    out[-1] += TEXT_WIDTH - sum(out)
    return out


def main(path):
    path = str(path)
    with zipfile.ZipFile(path) as z:
        items = {n: z.read(n) for n in z.namelist()}
    root = etree.fromstring(items['word/document.xml'])
    body = root.find(q('body'))
    tbls = [c for c in body if etree.QName(c).localname == 'tbl']

    plan = {
        4: [16, 14, 14, 14, 14, 14, 14],     # 表 3.3
        5: [16, 14, 14, 14, 14, 14, 14],     # 表 3.4
        18: [30, 12, 10, 12, 10, 14, 12],    # 表 6.9
        22: [10, 20, 12, 12, 14, 10, 22],    # 表 C1
        23: [14, 8, 14, 16, 12, 12, 24],    # 表 C2
    }
    notes = []
    for ti, pcts in plan.items():
        tbl = tbls[ti - 1]
        set_grid(tbl, pct(pcts))
        notes.append('T%d -> %s' % (ti, pcts))

    for ti in (4, 5):
        for tr in tbls[ti - 1].findall(q('tr'))[1:]:
            cells = tr.findall(q('tc'))
            if ''.join(t.text or '' for t in cells[0].iter(q('t'))) != '五类等权宏平均':
                continue
            for run in cells[0].iter(q('r')):
                rpr = run.find(q('rPr'))
                if rpr is None:
                    continue
                for tag in ('sz', 'szCs'):
                    size = rpr.find(q(tag))
                    if size is not None:
                        size.set(q('val'), '18')
        notes.append('T%d macro-average label set to 9 pt' % ti)

    items['word/document.xml'] = etree.tostring(
        root, xml_declaration=True, encoding='UTF-8', standalone=True)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as out:
        for name, data in items.items():
            out.writestr(name, data)
    print('\n'.join(notes))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
