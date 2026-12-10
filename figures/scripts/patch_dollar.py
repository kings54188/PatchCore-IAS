#!/usr/bin/env python3
"""Convert any residual $...$ in plain-run paragraphs into inline OMML."""
from __future__ import annotations

import re
import sys
from pathlib import Path
from lxml import etree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omml
from patch_lib import Doc
from docxapi import w, XML_SPACE

W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
RPR = ('<w:rPr xmlns:w="%s"><w:rFonts w:ascii="Times New Roman" '
       'w:hAnsi="Times New Roman" w:eastAsia="宋体"/><w:b w:val="0"/>'
       '<w:color w:val="000000"/><w:sz w:val="24"/></w:rPr>' % W)


def rewrite(doc, i):
    p = doc.kids[i]
    ppr = p.find(w('pPr'))
    text = ''.join(t.text or '' for t in p.iter(w('t')))
    if '$' not in text:
        return False
    for child in list(p):
        if child is not ppr:
            p.remove(child)
    for part in re.split(r'(\$[^$]+\$)', text):
        if not part:
            continue
        if part.startswith('$') and part.endswith('$') and len(part) > 2:
            p.append(omml.element(part[1:-1]))
        else:
            r = etree.SubElement(p, w('r'))
            r.append(etree.fromstring(RPR))
            t = etree.SubElement(r, w('t'))
            t.text = part
            t.set(XML_SPACE, 'preserve')
    return True


def main():
    doc = Doc()
    fixed = []
    for i in range(len(doc.kids)):
        if not doc.is_p(i):
            continue
        if rewrite(doc, i):
            fixed.append(doc.text(i)[:40])
    doc.save()
    print('paragraphs rewritten:', len(fixed))
    for f in fixed:
        print('  ', f)


if __name__ == '__main__':
    main()
