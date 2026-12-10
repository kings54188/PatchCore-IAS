#!/usr/bin/env python3
"""Captions should carry `seed=0` as plain text (math spacing) while keeping M_C=M_A as OMML."""
from __future__ import annotations

import sys
from pathlib import Path
from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from patch_lib import Doc
from docxapi import w, XML_SPACE

W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
M = 'http://schemas.openxmlformats.org/officeDocument/2006/math'
RPR = ('<w:rPr xmlns:w="%s"><w:rFonts w:ascii="Times New Roman" '
       'w:hAnsi="Times New Roman" w:eastAsia="宋体"/><w:b w:val="0"/>'
       '<w:color w:val="000000"/><w:sz w:val="21"/></w:rPr>' % W)


def main():
    doc = Doc()
    for prefix, new_text in [
        ('表C2 五类对象上方案 A 与方案 C', '表C2 五类对象上方案 A 与方案 C 的 Center 中心域定位、'
                                            '分数间隔 Margin 与误报风险（seed=0，等容量）'),
    ]:
        i = doc.find_p(prefix=prefix)
        p = doc.kids[i]
        ppr = p.find(w('pPr'))
        for child in list(p):
            if child is not ppr:
                p.remove(child)
        r = etree.SubElement(p, w('r'))
        r.append(etree.fromstring(RPR))
        t = etree.SubElement(r, w('t'))
        t.text = new_text
        t.set(XML_SPACE, 'preserve')
        print('fixed caption:', new_text[:40])
    doc.save()


if __name__ == '__main__':
    main()
