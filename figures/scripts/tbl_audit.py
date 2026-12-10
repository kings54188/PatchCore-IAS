#!/usr/bin/env python3
"""Table geometry audit: three-line-table conventions, width budget, overflow.

Checks every table for:
  * three-line-table rules (top/bottom rules only, header rule, no verticals),
  * tblLayout=fixed + explicit tblW/gridCol/tcW,
  * tblHeader on the first row, cantSplit on every row,
  * total width within the 版心 (text width) budget,
  * no cell that overflows the right text margin,
  * every caption placed directly ABOVE its table with keepNext.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

from lxml import etree

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
TEXT_WIDTH = 9072


def q(t):
    return W + t


def load(path):
    path = str(path)
    if path.endswith('.docx'):
        with zipfile.ZipFile(path) as z:
            return etree.fromstring(z.read('word/document.xml')).getroottree()
    return etree.parse(str(path))


def main(path):
    tree = load(path)
    body = tree.getroot().find(q('body'))
    kids = list(body)
    issues = []
    tbl_idx = 0
    for i, ch in enumerate(kids):
        if etree.QName(ch).localname != 'tbl':
            continue
        tbl_idx += 1
        tbl = ch
        pr = tbl.find(q('tblPr'))
        b = pr.find(q('tblBorders'))
        if b is None:
            issues.append((tbl_idx, 'no tblBorders'))
            continue
        top = b.find(q('top'))
        bot = b.find(q('bottom'))
        if top is None or top.get(q('val')) != 'single':
            issues.append((tbl_idx, 'top rule missing'))
        if bot is None or bot.get(q('val')) != 'single':
            issues.append((tbl_idx, 'bottom rule missing'))
        for edge in ('left', 'right', 'insideV', 'insideH'):
            e = b.find(q(edge))
            if e is None or e.get(q('val')) != 'nil':
                issues.append((tbl_idx, 'vertical/inner rule present: %s' % edge))
        lay = pr.find(q('tblLayout'))
        if lay is None or lay.get(q('type')) != 'fixed':
            issues.append((tbl_idx, 'tblLayout not fixed'))
        tw = pr.find(q('tblW'))
        if tw is None or tw.get(q('type')) != 'dxa':
            issues.append((tbl_idx, 'tblW not dxa'))
        grid = tbl.find(q('tblGrid'))
        widths = [int(c.get(q('w'))) for c in grid.findall(q('gridCol'))]
        total = sum(widths)
        if total > TEXT_WIDTH:
            issues.append((tbl_idx, 'table wider than text width: %d > %d'
                           % (total, TEXT_WIDTH)))
        rows = tbl.findall(q('tr'))
        if rows:
            hdr = rows[0].findall('.//' + q('tblHeader'))
            if not hdr:
                issues.append((tbl_idx, 'first row lacks tblHeader'))
            hb = rows[0].findall('.//' + q('tcBorders'))
            if not hb:
                issues.append((tbl_idx, 'header row lacks bottom rule'))
            for ri, tr in enumerate(rows):
                if not tr.findall('.//' + q('cantSplit')):
                    issues.append((tbl_idx, 'row %d lacks cantSplit' % ri))
                tcs = tr.findall(q('tc'))
                if len(tcs) != len(widths):
                    issues.append((tbl_idx, 'row %d has %d cells, grid has %d'
                                   % (ri, len(tcs), len(widths))))
                for ci, tc in enumerate(tcs):
                    tcw = tc.find(q('tcPr') + '/' + q('tcW'))
                    if tcw is None or tcw.get(q('type')) != 'dxa':
                        issues.append((tbl_idx, 'r%d c%d tcW not dxa' % (ri, ci)))
                        continue
                    if int(tcw.get(q('w'))) != widths[ci]:
                        issues.append((tbl_idx, 'r%d c%d tcW %s != grid %d'
                                       % (ri, ci, tcw.get(q('w')), widths[ci])))
                    if tc.findall('.//' + q('vMerge')):
                        issues.append((tbl_idx, 'r%d c%d has vMerge' % (ri, ci)))
        # caption directly above?
        cap = None
        for j in range(i - 1, max(-1, i - 4), -1):
            if etree.QName(kids[j]).localname == 'p':
                cap = kids[j]
                break
        if cap is not None:
            txt = ''.join(t.text or '' for t in cap.iter(q('t'))).strip()
            ppr = cap.find(q('pPr'))
            kn = ppr is not None and ppr.find(q('keepNext')) is not None
            if not kn:
                issues.append((tbl_idx, 'caption %r lacks keepNext' % txt[:24]))
    print('tables: %d   issues: %d' % (tbl_idx, len(issues)))
    for ti, msg in issues:
        print('  T%-2d %s' % (ti, msg))
    return len(issues)


if __name__ == '__main__':
    sys.exit(1 if main(Path(sys.argv[1])) else 0)
