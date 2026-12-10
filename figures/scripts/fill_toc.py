#!/usr/bin/env python3
"""Backfill cached PAGEREF page numbers from a rendered PDF."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pypdf import PdfReader
from patch_lib import Doc
from docxapi import w

PDF = Path(sys.argv[1])
doc = Doc()


def page_text(i):
    return subprocess.run(['pdftotext', '-f', str(i + 1), '-l', str(i + 1), '-layout',
                           str(PDF), '-'], capture_output=True, text=True).stdout


n = len(PdfReader(str(PDF)).pages)
pages = [page_text(i) for i in range(n)]
norm = lambda s: re.sub(r'\s+', '', s)
body_start = next(i for i, p in enumerate(pages)
                  if norm('第1章绪论') in norm(p) and norm('河南工学院本科毕业设计') in norm(p)
                  and i > 3)

book = {}
for p in doc.body.iter(w('p')):
    for b in p.findall(w('bookmarkStart')):
        nm = b.get(w('name'))
        if nm and nm.startswith('head_'):
            book[nm] = ''.join(t.text or '' for t in p.iter(w('t'))).strip()

changed, entries, missing = 0, [], []
for p in doc.body.iter(w('p')):
    instr = ''.join(t.text or '' for t in p.iter(w('instrText')))
    m = re.search(r'PAGEREF\s+(\S+)', instr)
    if not m:
        continue
    name = m.group(1)
    title = book.get(name)
    if not title:
        missing.append(name)
        continue
    target = norm(title)
    found = [i for i in range(body_start, len(pages)) if target in norm(pages[i])]
    if not found:
        missing.append(title)
        continue
    actual = found[0] - body_start + 1
    cache = p.findall('.//' + w('t'))[-1]
    if cache.text != str(actual):
        cache.text = str(actual)
        changed += 1
    entries.append((title, actual, found[0] + 1))

doc.save()
print(f'pages={n} body_start={body_start + 1} entries={len(entries)} changed={changed} missing={missing}')
