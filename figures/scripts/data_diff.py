#!/usr/bin/env python3
"""Data-integrity diff: compare every numeric token in the original vs the polished docx.

Any number that exists in the source but not in the polished file is reported,
so an accidental loss of an experimental value cannot slip through.
"""
from __future__ import annotations

import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

from lxml import etree

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
M = '{http://schemas.openxmlformats.org/officeDocument/2006/math}'


def q(t):
    return W + t


def text_of(path):
    with zipfile.ZipFile(path) as z:
        root = etree.fromstring(z.read('word/document.xml'))
    body = root.find(q('body'))
    out = []
    for p in body.iter(q('p')):
        parts = []
        for node in p.iter():
            if node.tag == q('t'):
                parts.append(node.text or '')
            elif node.tag == M + 't':
                parts.append(node.text or '')
        s = ''.join(parts)
        if s.strip():
            out.append(s)
    return out


NUM = re.compile(r'-?\d+(?:\.\d+)?')


def numbers(paras):
    c = Counter()
    for s in paras:
        for m in NUM.finditer(s):
            c[m.group(0)] += 1
    return c


def main(src, dst):
    a = numbers(text_of(src))
    b = numbers(text_of(dst))
    lost = {k: v - b.get(k, 0) for k, v in a.items() if v > b.get(k, 0)}
    gained = {k: b[k] - a.get(k, 0) for k in b if b[k] > a.get(k, 0)}
    print('numeric tokens: source=%d distinct=%d | polished=%d distinct=%d'
          % (sum(a.values()), len(a), sum(b.values()), len(b)))
    print('\n--- tokens with a LOWER count in the polished file (%d) ---' % len(lost))
    for k, v in sorted(lost.items(), key=lambda kv: -kv[1])[:80]:
        print('  %-14s source=%d polished=%d' % (k, a[k], b.get(k, 0)))
    print('\n--- tokens with a HIGHER count in the polished file (%d) ---' % len(gained))
    for k, v in sorted(gained.items(), key=lambda kv: -kv[1])[:80]:
        print('  %-14s source=%d polished=%d' % (k, a.get(k, 0), b[k]))
    return lost


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
