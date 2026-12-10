#!/usr/bin/env python3
"""Cell-level data-integrity check: every table cell and reference entry must
carry exactly the same content in the source and the polished file.

Cell text is compared as a normalised multiset of characters, so a reflow
("1.0000|0.8901|0.9391" -> three stacked lines) does not count as a change
while a changed digit does.
"""
from __future__ import annotations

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
    with zipfile.ZipFile(path) as z:
        return etree.fromstring(z.read('word/document.xml'))


def cell_text(tc):
    out = []
    for node in tc.iter():
        if node.tag == q('t') or node.tag == M + 't':
            out.append(node.text or '')
        elif node.tag == q('br'):
            out.append('|')
    return ''.join(out)


def tables(root):
    body = root.find(q('body'))
    res = []
    for tbl in body:
        if etree.QName(tbl).localname != 'tbl':
            continue
        rows = []
        for tr in tbl.findall(q('tr')):
            rows.append([cell_text(tc) for tc in tr.findall(q('tc'))])
        res.append(rows)
    return res


def norm(s):
    return re.sub(r'\s+', '', s)


def references(root):
    """The 19 reference entries (paragraphs starting with '[n]')."""
    body = root.find(q('body'))
    out = []
    for p in body.iter(q('p')):
        s = ''.join(t.text or '' for t in p.iter(q('t')))
        if re.match(r'^\[\d+\]\s', s.strip()):
            out.append(norm(s))
    return out


def main(src, dst):
    a = load(src)
    b = load(dst)
    ta, tb = tables(a), tables(b)
    print('tables: source=%d polished=%d' % (len(ta), len(tb)))
    bad = 0
    if len(ta) != len(tb):
        print('  TABLE COUNT MISMATCH')
        return 1
    for i, (ra, rb) in enumerate(zip(ta, tb), 1):
        if len(ra) != len(rb):
            print('  T%-2d row count %d -> %d' % (i, len(ra), len(rb)))
            bad += 1
            continue
        for ri, (ca, cb) in enumerate(zip(ra, rb)):
            if len(ca) != len(cb):
                print('  T%-2d r%d cell count %d -> %d' % (i, ri, len(ca), len(cb)))
                bad += 1
                continue
            for ci, (x, y) in enumerate(zip(ca, cb)):
                if norm(x) != norm(y):
                    print('  T%-2d r%d c%d: %r -> %r' % (i, ri, ci, x[:40], y[:40]))
                    bad += 1
    print('table cell differences: %d' % bad)

    ra, rb = references(a), references(b)
    print('\nreferences: source=%d polished=%d' % (len(ra), len(rb)))
    rbad = 0
    if len(ra) != len(rb):
        print('  REFERENCE COUNT MISMATCH')
        rbad = 1
    for i, (x, y) in enumerate(zip(ra, rb), 1):
        if x != y:
            print('  ref[%d] differs:\n    %s\n    %s' % (i, x[:150], y[:150]))
            rbad += 1
    print('reference differences: %d' % rbad)
    return 0 if (bad == 0 and rbad == 0) else 1


if __name__ == '__main__':
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
