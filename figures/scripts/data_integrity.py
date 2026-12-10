#!/usr/bin/env python3
"""Data-row integrity + media integrity check.

1. Every table DATA row (row index >= 1) must be character-identical between the
   source and the polished file, except for table 3.2, whose metric cells were
   re-stacked vertically (the digits themselves must still be identical).
2. Every media file in word/media must be byte-identical.
3. The table notes must still spell out the full metric names that the
   shortened headers abbreviate.
"""
from __future__ import annotations

import hashlib
import re
import sys
import zipfile
from pathlib import Path

from lxml import etree

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
M = '{http://schemas.openxmlformats.org/officeDocument/2006/math}'


def q(t):
    return W + t


def load(path):
    z = zipfile.ZipFile(path)
    root = etree.fromstring(z.read('word/document.xml'))
    media = {n: hashlib.sha256(z.read(n)).hexdigest()
             for n in z.namelist() if n.startswith('word/media/')}
    z.close()
    return root, media


def cell_text(tc):
    out = []
    for node in tc.iter():
        if node.tag == q('t') or node.tag == M + 't':
            out.append(node.text or '')
    return ''.join(out)


def tables(root):
    body = root.find(q('body'))
    res = []
    for tbl in body:
        if etree.QName(tbl).localname != 'tbl':
            continue
        rows = []
        for tr in tbl.findall(q('tr')):
            rows.append([norm(cell_text(tc)) for tc in tr.findall(q('tc'))])
        res.append(rows)
    return res


def norm(s):
    return re.sub(r'\s+', '', s)


def all_text(root):
    return '\n'.join(norm(t.text or '') for t in root.iter(q('t')))


def main(src, dst):
    ra, ma = load(src)
    rb, mb = load(dst)
    ta, tb = tables(ra), tables(rb)

    print('--- 1. table data rows ---')
    bad = 0
    for i, (x, y) in enumerate(zip(ta, tb), 1):
        for ri in range(1, min(len(x), len(y))):
            if x[ri] != y[ri]:
                if i == 3:      # 表 3.2: re-stacked, digits must be identical
                    xs = ''.join(x[ri])
                    ys = ''.join(y[ri])
                    if xs != ys:
                        print('  T3 r%d DIGITS CHANGED: %r -> %r'
                              % (ri, xs, ys))
                        bad += 1
                    continue
                print('  T%-2d r%-2d DATA CHANGED: %r -> %r'
                      % (i, ri, x[ri], y[ri]))
                bad += 1
    print('data-row differences (excluding the 表3.2 re-stack): %d' % bad)

    print('\n--- 2. media files ---')
    ma = {n: hashlib.sha256(za.read(n)).hexdigest()
          for n in za.namelist() if n.startswith('word/media/')}
    mb = {n: hashlib.sha256(zb.read(n)).hexdigest()
          for n in zb.namelist() if n.startswith('word/media/')}
    changed = [n for n in ma if n in mb and ma[n] != mb[n]]
    missing = [n for n in ma if n not in mb]
    added = [n for n in mb if n not in ma]
    print('media: source=%d polished=%d changed=%d missing=%d added=%d'
          % (len(ma), len(mb), len(changed), len(missing), len(added)))
    for n in changed:
        print('  CHANGED %s' % n)
    for n in missing:
        print('  MISSING %s' % n)
    for n in added:
        print('  ADDED   %s' % n)

    print('\n--- 3. table notes still spell out the full metric names ---')
    txt = all_text(rb)
    required = {
        '表3.3/3.4 注': ['图像AUROC', 'D1汇总像素AP', 'D1AU-PRO@0.30'],
        '表6.7 注': ['D1裁剪域'],
    }
    note_bad = 0
    for label, needles in required.items():
        for needle in needles:
            ok = needle in txt
            print('  %-14s %-16s %s' % (label, needle, 'OK' if ok else 'MISSING'))
            if not ok:
                note_bad += 1

    ok = (bad == 0 and not changed and not missing and not added and note_bad == 0)
    print('\nRESULT: %s' % ('PASS' if ok else 'FAIL'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
