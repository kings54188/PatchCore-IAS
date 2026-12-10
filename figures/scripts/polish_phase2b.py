#!/usr/bin/env python3
"""Phase 2b — shrink the two table cells whose longest token does not fit.

The audit in `fit_audit.py` flags a cell when an unbreakable token is wider
than the usable column width. Two cells qualify:

  * table 4.2 header `D1 AU-PRO@0.30`
  * table 5.1 row  `GET /api/history/{ident}/image/{kind}`

Both are fixed by reducing the run size of that single cell so the token fits
on a single line — no data changes.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lxml import etree

from textfit import shrink_to_fit

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'


def q(t):
    return W + t


def main(path):
    with zipfile.ZipFile(path) as z:
        items = {n: z.read(n) for n in z.namelist()}
    root = etree.fromstring(items['word/document.xml'])
    body = root.find(q('body'))

    fixed = []
    for ti, tbl in enumerate([c for c in body if etree.QName(c).localname == 'tbl'], 1):
        grid = tbl.find(q('tblGrid'))
        widths = [int(c.get(q('w'))) for c in grid.findall(q('gridCol'))]
        for ri, tr in enumerate(tbl.findall(q('tr'))):
            for ci, tc in enumerate(tr.findall(q('tc'))):
                if ci >= len(widths):
                    continue
                tcpr = tc.find(q('tcPr'))
                mar = tcpr.find(q('tcMar')) if tcpr is not None else None
                margin = 110
                if mar is not None:
                    l = mar.find(q('left'))
                    r = mar.find(q('right'))
                    margin = ((int(l.get(q('w'))) if l is not None else 108)
                              + (int(r.get(q('w'))) if r is not None else 108))
                texts = []
                for p in tc.findall(q('p')):
                    for node in p:
                        if etree.QName(node).localname != 'r':
                            continue
                        for ch in node:
                            if etree.QName(ch).localname == 't':
                                texts.append(ch.text or '')
                if not texts:
                    continue
                text = ''.join(texts)
                # the longest unbreakable token
                from textfit import longest_token, width_twips
                tok = longest_token(text)
                if not tok:
                    continue
                # current size
                cur = None
                for r in tc.iter(q('r')):
                    rpr = r.find(q('rPr'))
                    if rpr is None:
                        continue
                    sz = rpr.find(q('sz'))
                    if sz is not None:
                        cur = int(sz.get(q('val')))
                        break
                if cur is None:
                    continue
                pt = cur / 2.0
                # headers get a little slack: a header that fits by 1 twip still
                # wraps in practice once LibreOffice adds its own tracking
                slack = 40 if ri == 0 else 0
                if width_twips(tok, pt, False) <= widths[ci] - margin - slack:
                    continue
                new_pt = shrink_to_fit(tok, widths[ci], pt, False,
                                       margin + slack)
                new_sz = int(round(new_pt * 2))
                for r in tc.iter(q('r')):
                    rpr = r.find(q('rPr'))
                    if rpr is None:
                        continue
                    sz = rpr.find(q('sz'))
                    if sz is not None:
                        sz.set(q('val'), str(new_sz))
                fixed.append((ti, ri, ci, tok, cur, new_sz))

    items['word/document.xml'] = etree.tostring(
        root, xml_declaration=True, encoding='UTF-8', standalone=True)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as out:
        for name, data in items.items():
            out.writestr(name, data)
    for ti, ri, ci, tok, old, new in fixed:
        print('T%d r%d c%d %r: sz %d -> %d' % (ti, ri, ci, tok, old, new))
    print('cells resized: %d' % len(fixed))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
