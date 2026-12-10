#!/usr/bin/env python3
"""Replace the reference block with the corrected 19-entry list (V1 formatting kept)."""
from __future__ import annotations

import sys
from pathlib import Path
from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docxapi import el, w, XML_SPACE
from patch_lib import Doc
from refs import REFS

REF_PPR = ('<w:pPr xmlns:w="%s"><w:widowControl/><w:spacing w:line="440" '
           'w:lineRule="exact" w:after="0"/><w:ind w:hanging="480" w:left="480" '
           'w:hangingChars="200"/><w:jc w:val="both"/></w:pPr>'
           % 'http://schemas.openxmlformats.org/wordprocessingml/2006/main')
REF_RPR = ('<w:rPr xmlns:w="%s"><w:rFonts w:ascii="Times New Roman" '
           'w:hAnsi="Times New Roman" w:eastAsia="宋体"/><w:b w:val="0"/>'
           '<w:color w:val="000000"/><w:sz w:val="24"/></w:rPr>'
           % 'http://schemas.openxmlformats.org/wordprocessingml/2006/main')


def build_ref_para(text: str):
    """One hanging-indent paragraph, number and body in separate runs like V1."""
    import re
    p = el('<w:p xmlns:w="%s"/>' % 'http://schemas.openxmlformats.org/wordprocessingml/2006/main')
    p.append(el(REF_PPR))
    m = re.match(r'(\[\d+\])\s*(.*)', text)
    num, body = m.group(1), m.group(2)
    r1 = el('<w:r xmlns:w="%s"/>' % 'http://schemas.openxmlformats.org/wordprocessingml/2006/main')
    r1.append(el(REF_RPR))
    t1 = etree.SubElement(r1, w('t'))
    t1.text = num
    p.append(r1)
    r2 = el('<w:r xmlns:w="%s"/>' % 'http://schemas.openxmlformats.org/wordprocessingml/2006/main')
    r2.append(el(REF_RPR))
    t2 = etree.SubElement(r2, w('t'))
    t2.text = ' ' + body
    t2.set(XML_SPACE, 'preserve')
    p.append(r2)
    return p


def main():
    doc = Doc()
    # locate every existing reference paragraph
    idx = [i for i in range(len(doc.kids))
           if doc.is_p(i) and __import__('re').match(r'^\[\d+\]\s', doc.text(i))]
    assert len(idx) == 14, len(idx)
    first, last = idx[0], idx[-1]
    assert all(b - a == 1 for a, b in zip(idx, idx[1:])), idx
    anchor = doc.kids[last]
    for text in REFS:
        node = build_ref_para(text)
        anchor.addnext(node)
        anchor = node
    for i in sorted(idx, reverse=True):
        doc.delete(i)
    doc.save()
    print(f'references replaced: 14 -> {len(REFS)}')


if __name__ == '__main__':
    main()
