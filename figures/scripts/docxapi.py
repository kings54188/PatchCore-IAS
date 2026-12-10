"""XML-level helpers that clone V1 formatting instead of inventing new styles."""
from __future__ import annotations

import copy
import re
from lxml import etree

W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
M = 'http://schemas.openxmlformats.org/officeDocument/2006/math'
NSW = '{' + W + '}'
NSM = '{' + M + '}'
XML_SPACE = '{http://www.w3.org/XML/1998/namespace}space'

BODY_RUN_RPR = ('<w:rPr xmlns:w="%s"><w:rFonts w:ascii="Times New Roman" '
                'w:hAnsi="Times New Roman" w:eastAsia="宋体"/><w:b w:val="0"/>'
                '<w:color w:val="000000"/><w:sz w:val="24"/></w:rPr>' % W)
SMALL_RUN_RPR = ('<w:rPr xmlns:w="%s"><w:rFonts w:ascii="Times New Roman" '
                 'w:hAnsi="Times New Roman" w:eastAsia="宋体"/><w:b w:val="0"/>'
                 '<w:color w:val="000000"/><w:sz w:val="21"/></w:rPr>' % W)
SUP_RUN_RPR = ('<w:rPr xmlns:w="%s"><w:rFonts w:ascii="Times New Roman" '
               'w:hAnsi="Times New Roman" w:eastAsia="宋体"/><w:b w:val="0"/>'
               '<w:color w:val="000000"/><w:sz w:val="24"/>'
               '<w:vertAlign w:val="superscript"/></w:rPr>' % W)

BODY_PPR = ('<w:pPr xmlns:w="%s"><w:widowControl/><w:spacing w:line="440" '
            'w:lineRule="exact" w:after="0"/><w:ind w:firstLine="480" '
            'w:firstLineChars="200"/><w:jc w:val="both"/></w:pPr>' % W)
NOPRINT_IND_PPR = ('<w:pPr xmlns:w="%s"><w:widowControl/><w:spacing w:line="440" '
                   'w:lineRule="exact" w:after="0"/><w:ind w:firstLine="0"/>'
                   '<w:jc w:val="both"/></w:pPr>' % W)
CAPTION_PPR = ('<w:pPr xmlns:w="%s"><w:keepNext/><w:widowControl/><w:spacing '
               'w:line="440" w:lineRule="exact" w:after="120"/><w:ind '
               'w:firstLine="0"/><w:jc w:val="center"/></w:pPr>' % W)
FIGNOTE_PPR = ('<w:pPr xmlns:w="%s"><w:keepNext/><w:widowControl/><w:spacing '
               'w:line="440" w:lineRule="exact" w:after="60"/><w:ind '
               'w:firstLine="0"/><w:jc w:val="center"/></w:pPr>' % W)
EQ_PPR = ('<w:pPr xmlns:w="%s"><w:keepLines/><w:tabs><w:tab w:pos="4535" '
          'w:val="center"/><w:tab w:pos="9071" w:val="right"/></w:tabs>'
          '<w:spacing w:line="276" w:lineRule="auto" w:before="120" '
          'w:after="120"/><w:ind w:firstLine="0"/></w:pPr>' % W)


def el(xml: str):
    return etree.fromstring(xml)


def w(tag: str) -> str:
    return NSW + tag


def make_run(text: str, rpr: str = BODY_RUN_RPR):
    r = el('<w:r xmlns:w="%s"/>' % W)
    r.append(el(rpr))
    t = etree.SubElement(r, w('t'))
    t.text = text
    t.set(XML_SPACE, 'preserve')
    return r


def make_heading(text: str, level: int, bookmark_name: str | None = None,
                 bookmark_id: int | None = None, page_break: bool = False):
    """Clone the V1 heading look (黑体, exact sizes) exactly as it appears in the source."""
    sizes = {1: '32', 2: '30', 3: '28'}
    p = el('<w:p xmlns:w="%s"/>' % W)
    ppr = el('<w:pPr xmlns:w="%s"><w:pStyle w:val="Heading%d"/><w:ind '
             'w:firstLine="0"/><w:jc w:val="%s"/></w:pPr>'
             % (W, level, 'center' if level == 1 else 'left'))
    if page_break:
        ppr.insert(0, el('<w:pageBreakBefore xmlns:w="%s"/>' % W))
    p.append(ppr)
    if bookmark_name:
        bs = el('<w:bookmarkStart xmlns:w="%s" w:id="%d" w:name="%s"/>'
                % (W, bookmark_id, bookmark_name))
        p.append(bs)
    r = el('<w:r xmlns:w="%s"/>' % W)
    r.append(el('<w:rPr xmlns:w="%s"><w:rFonts w:ascii="Times New Roman" '
                'w:hAnsi="Times New Roman" w:eastAsia="黑体"/><w:b/>'
                '<w:color w:val="000000"/><w:sz w:val="%s"/></w:rPr>'
                % (W, sizes[level])))
    t = etree.SubElement(r, w('t'))
    t.text = text
    t.set(XML_SPACE, 'preserve')
    p.append(r)
    if bookmark_name:
        p.append(el('<w:bookmarkEnd xmlns:w="%s" w:id="%d"/>' % (W, bookmark_id)))
    return p


def tokenize_inline(text: str):
    """Split markdown-ish inline markup into ('text'|'sup'|'math'|'code', payload) tuples."""
    pat = re.compile(r'(\$[^$]+\$|`[^`]+`|\[\d+(?:[，,–-]\d+)*\])')
    out = []
    for tok in pat.split(text):
        if not tok:
            continue
        if tok.startswith('$') and tok.endswith('$') and len(tok) > 2:
            out.append(('math', tok[1:-1]))
        elif tok.startswith('`') and tok.endswith('`') and len(tok) > 2:
            out.append(('code', tok[1:-1]))
        elif re.fullmatch(r'\[\d+(?:[，,–-]\d+)*\]', tok):
            out.append(('sup', tok))
        else:
            out.append(('text', tok))
    return out


def make_para(text: str, math_lookup, *, indent: bool = True, caption: bool = False,
              fignote: bool = False, size: str = '24'):
    """Body paragraph that reuses V1 run formatting; `$...$` becomes inline OMML."""
    p = el('<w:p xmlns:w="%s"/>' % W)
    if caption:
        p.append(el(CAPTION_PPR))
    elif fignote:
        p.append(el(FIGNOTE_PPR))
    else:
        p.append(el(BODY_PPR if indent else NOPRINT_IND_PPR))
    base_rpr = BODY_RUN_RPR if size == '24' else SMALL_RUN_RPR
    for kind, payload in tokenize_inline(text):
        if kind == 'math':
            p.append(math_lookup(payload))
            continue
        rpr = SUP_RUN_RPR if kind == 'sup' else base_rpr
        p.append(make_run(payload, rpr))
    return p


def make_equation(omml_el, tag: str):
    p = el('<w:p xmlns:w="%s" xmlns:m="%s"/>' % (W, M))
    p.append(el(EQ_PPR))
    tabrun = etree.SubElement(p, w('r'))
    etree.SubElement(tabrun, w('tab'))
    p.append(copy.deepcopy(omml_el))
    tail = el('<w:r xmlns:w="%s"/>' % W)
    tail.append(el('<w:rPr xmlns:w="%s"><w:rFonts w:ascii="Times New Roman" '
                   'w:hAnsi="Times New Roman" w:eastAsia="宋体"/>'
                   '<w:color w:val="000000"/><w:sz w:val="24"/></w:rPr>' % W))
    etree.SubElement(tail, w('tab'))
    t = etree.SubElement(tail, w('t'))
    t.text = f'({tag})'
    p.append(tail)
    return p
