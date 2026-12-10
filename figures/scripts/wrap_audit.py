#!/usr/bin/env python3
"""Report cells whose full text would not fit on one line, with the width needed.

Used to widen columns so short labels such as "五类等权宏平均" stay on one line.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent))

from textfit import width_twips

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'


def q(t):
    return W + t


def cell_margins(tc):
    tcpr = tc.find(q('tcPr'))
    mar = tcpr.find(q('tcMar')) if tcpr is not None else None
    if mar is None:
        return 110
    l = mar.find(q('left'))
    r = mar.find(q('right'))
    return ((int(l.get(q('w'))) if l is not None else 108)
            + (int(r.get(q('w'))) if r is not None else 108))


def run_size(tc):
    for r in tc.iter(q('r')):
        rpr = r.find(q('rPr'))
        if rpr is None:
            continue
        sz = rpr.find(q('sz'))
        if sz is not None:
            return int(sz.get(q('val')))
    return 24


def cell_text(tc):
    out = []
    for p in tc.findall(q('p')):
        line = []
        for node in p:
            if etree.QName(node).localname == 'r':
                for ch in node:
                    tag = etree.QName(ch).localname
                    if tag == 't':
                        line.append(ch.text or '')
                    elif tag == 'br':
                        line.append('\n')
        out.append(''.join(line))
    return '\n'.join(out)


def main(path, only_long=True):
    path = str(path)
    if path.endswith('.docx'):
        with zipfile.ZipFile(path) as z:
            root = etree.fromstring(z.read('word/document.xml'))
    else:
        root = etree.parse(path).getroot()
    body = root.find(q('body'))
    tbls = [c for c in body if etree.QName(c).localname == 'tbl']
    for ti, tbl in enumerate(tbls, 1):
        grid = tbl.find(q('tblGrid'))
        widths = [int(c.get(q('w'))) for c in grid.findall(q('gridCol'))]
        for ri, tr in enumerate(tbl.findall(q('tr'))):
            for ci, tc in enumerate(tr.findall(q('tc'))):
                if ci >= len(widths):
                    continue
                text = cell_text(tc).replace('\n', ' ')
                if not text.strip():
                    continue
                pt = run_size(tc) / 2.0
                need = width_twips(text, pt, False)
                avail = widths[ci] - cell_margins(tc)
                if need > avail:
                    pct_needed = (need + 110) / 9072 * 100
                    print('T%-2d r%-2d c%-2d w=%-5d avail=%-5d need=%-6.0f '
                          '(%.1f%% of 9072) %r'
                          % (ti, ri, ci, widths[ci], avail, need, pct_needed,
                             text[:40]))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
