#!/usr/bin/env python3
"""Backfill the TOC's cached page numbers from the rendered PDF.

LibreOffice's .docx round-trip rewrites the whole package (it drops the
`w:eastAsia` font hints on ~1950 runs and restructures every table's border
XML), so the delivered .docx must keep our own XML.  This script therefore
writes the correct page numbers straight into the PAGEREF fields' cached
results, using the PDF as the single source of truth.

Usage: polish_toc_cache.py <docx> <pdf>
"""
from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent))

import toc_truth

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'


def q(t):
    return W + t


def main(docx_path, pdf_path):
    rows, bad = toc_truth.main(str(pdf_path))
    if bad:
        print('refusing to backfill: PDF TOC truth has mismatches')
        return 1
    truth = {r['title']: r['actual'] for r in rows}

    with zipfile.ZipFile(docx_path) as z:
        items = {n: z.read(n) for n in z.namelist()}
    root = etree.fromstring(items['word/document.xml'])
    body = root.find(q('body'))

    changed = 0
    entries = 0
    for p in body:
        if etree.QName(p).localname != 'p':
            continue
        instr = ''.join(x.text or '' for x in p.iter(q('instrText')))
        if not re.search(r'PAGEREF\s+\S+', instr):
            continue
        # title = the text before the tab that precedes the field
        title = ''
        for node in p:
            if etree.QName(node).localname == 'r':
                if node.find(q('tab')) is not None:
                    break
                title += ''.join(t.text or '' for t in node.findall(q('t')))
        title = title.strip()
        page = truth.get(title)
        if page is None:
            print('  no truth for %r' % title)
            continue
        entries += 1
        # the cached value sits between fldChar separate and fldChar end
        state = 0
        for node in p.iter():
            tag = etree.QName(node).localname
            if tag == 'fldChar':
                ct = node.get(q('fldCharType'))
                if ct == 'separate':
                    state = 1
                    continue
                if ct == 'end':
                    state = 0
                    continue
            if tag == 't' and state == 1:
                if node.text != str(page):
                    node.text = str(page)
                    changed += 1
                break

    items['word/document.xml'] = etree.tostring(
        root, xml_declaration=True, encoding='UTF-8', standalone=True)
    with zipfile.ZipFile(docx_path, 'w', zipfile.ZIP_DEFLATED) as out:
        for name, data in items.items():
            out.writestr(name, data)
    print('TOC cache backfilled: %d entries, %d value(s) changed' % (entries, changed))
    return 0


if __name__ == '__main__':
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
