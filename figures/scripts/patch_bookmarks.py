#!/usr/bin/env python3
"""Assign bookmarks to headings that lack one (new 6.6 section), then rebuild the TOC block."""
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


def heading_iter(doc, vals=('Heading1', 'Heading2')):
    for i in range(len(doc.kids)):
        if not doc.is_p(i):
            continue
        st = doc.kids[i].find(w('pPr') + '/' + w('pStyle'))
        if st is None or st.get(w('val')) not in vals:
            continue
        yield i


def main():
    doc = Doc()
    # ---- 1) give every TOC-visible heading a bookmark inside the body
    body_start = doc.find_p(prefix='第 1 章 绪论')
    used = {int(b.get(w('id'))) for b in doc.body.iter(w('bookmarkStart'))}
    next_id = max(used) + 1 if used else 1
    serial = 1
    for i in heading_iter(doc):
        if i < body_start:
            continue
        p = doc.kids[i]
        bm = p.find(w('bookmarkStart'))
        if bm is not None:
            nm = bm.get(w('name'))
            serial = max(serial, int(nm.split('_')[-1]) + 1)
            continue
        name = f'head_{serial}'
        serial += 1
        bs = el('<w:bookmarkStart xmlns:w="%s" w:id="%d" w:name="%s"/>' % (W, next_id, name))
        be = el('<w:bookmarkEnd xmlns:w="%s" w:id="%d"/>' % (W, next_id))
        next_id += 1
        runs = p.findall(w('r'))
        if runs:
            runs[0].addprevious(bs)
        else:
            p.append(bs)
        p.append(be)
    doc.save()
    print('bookmarks assigned')

    # ---- 2) rebuild the TOC block from those headings
    doc = Doc()
    toc_head = doc.find_p(prefix='目录')
    body_start = doc.find_p(prefix='第 1 章 绪论')
    heads = []
    for i in heading_iter(doc):
        if i < body_start:
            continue
        p = doc.kids[i]
        bm = p.find(w('bookmarkStart'))
        title = doc.text(i).strip()
        if bm is None:
            continue
        heads.append((title, bm.get(w('name')), 1 if bm is not None and
                      p.find(w('pPr') + '/' + w('pStyle')).get(w('val')) == 'Heading1' else 2))

    # snapshot the stale entries by node identity before inserting anything.
    # The last node of the block carries the section break (pgNumType upperRoman) — it must survive.
    old_nodes = []
    sect_node = None
    for i in range(toc_head + 1, len(doc.kids)):
        if not doc.is_p(i):
            break
        node = doc.kids[i]
        if node.find(w('pPr') + '/' + w('sectPr')) is not None:
            sect_node = node
            break
        old_nodes.append(node)
    assert sect_node is not None, 'TOC section break not found'

    cursor = doc.kids[toc_head]
    for title, bm, lvl in heads:
        p = el('<w:p xmlns:w="%s"/>' % W)
        p.append(el('<w:pPr xmlns:w="%s"><w:tabs><w:tab w:pos="9071" w:val="right" '
                    'w:leader="dot"/></w:tabs><w:spacing w:line="400" w:lineRule="exact" '
                    'w:after="0"/><w:ind w:firstLine="0" w:left="%d"/></w:pPr>'
                    % (W, 0 if lvl == 1 else 480)))
        r = etree.SubElement(p, w('r'))
        r.append(el(HEAD_RPR if lvl == 1 else RUN_RPR))
        t = etree.SubElement(r, w('t'))
        t.text = title
        t.set(XML_SPACE, 'preserve')
        tabrun = etree.SubElement(p, w('r'))
        etree.SubElement(tabrun, w('tab'))
        for kind in ('begin', 'instr', 'separate', 'value', 'end'):
            r = etree.SubElement(p, w('r'))
            r.append(el(RUN_RPR))
            if kind == 'instr':
                e = etree.SubElement(r, w('instrText'))
                e.text = f' PAGEREF {bm} \\h '
                e.set(XML_SPACE, 'preserve')
            elif kind == 'value':
                e = etree.SubElement(r, w('t'))
                e.text = '1'
                e.set(XML_SPACE, 'preserve')
            else:
                e = etree.SubElement(r, w('fldChar'))
                e.set(w('fldCharType'), kind)
        cursor.addnext(p)
        cursor = p
    for node in old_nodes:
        node.getparent().remove(node)
    doc._refresh()
    doc.save()
    print(f'TOC replaced: {len(old_nodes)} old entries -> {len(heads)} new (section break preserved)')


if __name__ == '__main__':
    main()
