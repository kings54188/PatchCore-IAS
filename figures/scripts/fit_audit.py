#!/usr/bin/env python3
"""Audit every table cell for words that break across lines.

A cell "breaks a word" when one of its unbreakable tokens (a latin word, or a
single CJK char) is wider than the usable column width at the cell's font size.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lxml import etree

from textfit import fits, longest_token, shrink_to_fit, width_twips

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
    lv = int(l.get(q('w'))) if l is not None else 108
    rv = int(r.get(q('w'))) if r is not None else 108
    return lv + rv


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
            tag = etree.QName(node).localname
            if tag == 'r':
                for ch in node:
                    ctag = etree.QName(ch).localname
                    if ctag == 't':
                        line.append(ch.text or '')
                    elif ctag == 'br':
                        line.append('\n')
        out.append(''.join(line))
    return '\n'.join(out)


def main(path):
    path = str(path)
    if path.endswith('.docx'):
        import zipfile
        with zipfile.ZipFile(path) as z:
            tree = etree.fromstring(z.read('word/document.xml')).getroottree()
    else:
        tree = etree.parse(path)
    body = tree.getroot().find(q('body'))
    tbls = [c for c in body if etree.QName(c).localname == 'tbl']
    total_bad = 0
    for ti, tbl in enumerate(tbls, 1):
        grid = tbl.find(q('tblGrid'))
        widths = [int(c.get(q('w'))) for c in grid.findall(q('gridCol'))]
        for ri, tr in enumerate(tbl.findall(q('tr'))):
            for ci, tc in enumerate(tr.findall(q('tc'))):
                if ci >= len(widths):
                    continue
                text = cell_text(tc)
                if not text.strip():
                    continue
                margin = cell_margins(tc)
                pt = run_size(tc) / 2.0
                # check every line separately (a <w:br/> starts a new line)
                for ln in text.split('\n'):
                    if not ln.strip():
                        continue
                    tok = longest_token(ln)
                    if not tok:
                        continue
                    w = width_twips(tok, pt, False)
                    avail = widths[ci] - margin
                    if w > avail:
                        total_bad += 1
                        need = shrink_to_fit(tok, widths[ci], pt, False, margin)
                        print('T%-2d r%-2d c%-2d width=%-5d avail=%-5d token=%-14r '
                              'needs<=%.2fpt (now %.1fpt)'
                              % (ti, ri, ci, widths[ci], avail, tok, need, pt))
    print('broken-word cells: %d' % total_bad)
    return total_bad


if __name__ == '__main__':
    sys.exit(1 if main(sys.argv[1]) else 0)
