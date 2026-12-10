#!/usr/bin/env python3
"""Render the QA pages (formulas + every key table + front/back matter) to PNG."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

PDF = Path(sys.argv[1])
OUT = Path(sys.argv[2])
DPI = int(sys.argv[3]) if len(sys.argv) > 3 else 200

OUT.mkdir(parents=True, exist_ok=True)

text = subprocess.run(['pdftotext', '-layout', str(PDF), '-'],
                       capture_output=True, text=True, check=True).stdout
pages = text.split('\f')
while pages and not pages[-1].strip():
    pages.pop()

# ---- formulas
FORMULAS = ['(2-1)', '(2-2)', '(2-3)', '(4-1)', '(4-2)', '(4-3)', '(4-4)']
# ---- tables
TABLES = ['3.1', '3.2', '3.3', '3.4', '5.1', '5.2', '6.3', '6.4', '6.5', '6.6',
          '6.7', '6.8', '6.9', '6.10', 'A1', 'B1', 'C1', 'C2']

pages_of = {}
for tag in FORMULAS:
    hits = []
    for i, p in enumerate(pages):
        # the equation number is right-aligned on the equation's own line
        if any(l.rstrip().endswith(tag) for l in p.split('\n')):
            hits.append(i + 1)
    pages_of['eq' + tag.replace('-', '_').replace('(', '').replace(')', '')] = hits

for t in TABLES:
    rx = re.compile(r'表\s*' + re.escape(t) + r'\s')
    hits = []
    for i, p in enumerate(pages):
        for l in p.split('\n'):
            if rx.match(l.strip()) and re.search(r'表\s*' + re.escape(t), l):
                hits.append(i + 1)
                break
    pages_of['tbl' + t.replace('.', '_')] = hits

# ---- front matter + tail
pages_of['front'] = list(range(1, 7))
pages_of['tail'] = list(range(len(pages) - 3, len(pages) + 1))

todo = set()
for tag, hits in pages_of.items():
    for h in hits:
        todo.add((tag, h))

for tag, h in sorted(todo, key=lambda x: (x[1], x[0])):
    name = '%s-p%02d' % (tag, h)
    subprocess.run(['pdftoppm', '-f', str(h), '-l', str(h), '-r', str(DPI),
                    '-png', '-singlefile', str(PDF), str(OUT / name)],
                   check=True)
    print('%-22s page %d -> %s.png' % (tag, h, name))

# manifest
(OUT / 'MANIFEST.txt').write_text(
    '\n'.join('%-22s page %d' % (tag, h) for tag, h in sorted(todo, key=lambda x: (x[1], x[0]))),
    encoding='utf-8')
print('\npages=%d  rendered=%d' % (len(pages), len(todo)))
