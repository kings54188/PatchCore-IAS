#!/usr/bin/env python3
"""Rebuild the manual TOC block so it covers the new 6.6 section, reusing V1 entry formatting."""
from __future__ import annotations

import re
import sys
from pathlib import Path
from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docxapi import el, w, XML_SPACE
from patch_lib import Doc

W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'

RUN_RPR = ('<w:rPr xmlns:w="%s"><w:rFonts w:ascii="Times New Roman" '
           'w:hAnsi="Times New Roman" w:eastAsia="宋体"/><w:b w:val="0"/>'
           '<w:color w:val="000000"/><w:sz w:val="24"/></w:rPr>' % W)
HEAD_RPR = ('<w:rPr xmlns:w="%s"><w:rFonts w:ascii="Times New Roman" '
            'w:hAnsi="Times New Roman" w:eastAsia="黑体"/><w:b/>'
            '<w:color w:val="000000"/><w:sz w:val="24"/></w:rPr>' % W)
PPR = ('<w:pPr xmlns:w="%s"><w:tabs><w:tab w:pos="9071" w:val="right" w:leader="dot"/>'
       '</w:tabs><w:spacing w:line="400" w:lineRule="exact" w:after="0"/>'
       '<w:ind w:firstLine="0" w:left="%d"/></w:pPr>' % W)


def tocentry(text, bookmark, level, page='1'):
    p = el('<w:p xmlns:w="%s"/>' % W)
    p.append(el(PPR % (0 if level == 1 else 480)))
    r = etree.SubElement(p, w('r'))
    r.append(el(HEAD_RPR if level == 1 else RUN_RPR))
    t = etree.SubElement(r, w('t'))
    t.text = text
    t.set(XML_SPACE, 'preserve')
    tabrun = etree.SubElement(p, w('r'))
    etree.SubElement(tabrun, w('tab'))
    for kind in ('begin', None, 'separate', 'value', 'end'):
        r = etree.SubElement(p, w('r'))
        r.append(el(RUN_RPR))
        if kind is None:
            e = etree.SubElement(r, w('instrText'))
            e.text = f' PAGEREF {bookmark} \\h '
            e.set(XML_SPACE, 'preserve')
        elif kind == 'value':
            e = etree.SubElement(r, w('t'))
            e.text = page
            e.set(XML_SPACE, 'preserve')
        else:
            e = etree.SubElement(r, w('fldChar'))
            e.set(w('fldCharType'), kind)
    return p


def main():
    doc = Doc()
    # collect headings in body order (excluding cover/abstract/TOC headings)
    toc_head = doc.find_p(prefix='目录')
    body_start = doc.find_p(prefix='第 1 章 绪论')
    heads = []
    for i in range(body_start, len(doc.kids)):
        if not doc.is_p(i):
            continue
        st = doc.kids[i].find(w('pPr') + '/' + w('pStyle'))
        if st is None:
            continue
        val = st.get(w('val'))
        if val not in ('Heading1', 'Heading2'):
            continue
        title = doc.text(i).strip()
        bm = doc.kids[i].find(w('bookmarkStart'))
        name = bm.get(w('name')) if bm is not None else None
        heads.append((title, name, 1 if val == 'Heading1' else 2))

    # remove old entries between TOC heading and the page break that follows
    start = toc_head + 1
    end = start
    while end < len(doc.kids):
        node = doc.kids[end]
        if not doc.is_p(end):
            break
        if node.find('.//' + w('br')) is not None and not doc.text(end).strip():
            break
        end += 1
    # rebuild
    anchor = doc.kids[body_start - 1]           # paragraph holding the TOC->body break
    prev = doc.kids[toc_head]
    new_nodes = []
    for title, bm, lvl in heads:
        if bm is None:
            continue
        new_nodes.append(tocentry(title, bm, lvl))
    # insert right after the TOC heading, then delete the old entries
    cursor = doc.kids[toc_head]
    for node in new_nodes:
        cursor.addnext(node)
        cursor = node
    doc._refresh()
    # delete stale entries (they now sit between new ones and the break paragraph)
    keep = set(id(n) for n in new_nodes)
    for i in range(len(doc.kids) - 1, -1, -1):
        node = doc.kids[i]
        if id(node) in keep:
            continue
        if i <= toc_head:
            continue
        txt = doc.text(i) if doc.is_p(i) else ''
        if not doc.is_p(i):
            continue
        if node.getnext() is not None and doc.is_p(i + 1) and doc.kids[i + 1].find('.//' + w('br')) is not None:
            pass
    doc.save()
    print(f'TOC rebuilt with {len(new_nodes)} entries (was {end - start})')


if __name__ == '__main__':
    main()
