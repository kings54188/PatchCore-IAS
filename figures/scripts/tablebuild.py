"""Build three-line tables that copy V1's exact table styling (borders, margins, run sizes)."""
from __future__ import annotations

import copy
from lxml import etree
from docxapi import NSW, NSM, XML_SPACE, W, M, el, w, tokenize_inline, make_run, \
    SUP_RUN_RPR, BODY_RUN_RPR, SMALL_RUN_RPR

TEXT_WIDTH_DXA = 9072          # 16.00 cm at 567 twips/cm


def _cell_rpr(head: bool, size: str) -> str:
    b = '<w:b/>' if head else '<w:b w:val="0"/>'
    return ('<w:rPr xmlns:w="%s"><w:rFonts w:ascii="Times New Roman" '
            'w:hAnsi="Times New Roman" w:eastAsia="宋体"/>%s'
            '<w:color w:val="000000"/><w:sz w:val="%s"/></w:rPr>' % (W, b, size))


def _para(head: bool, size: str):
    p = el('<w:p xmlns:w="%s"/>' % W)
    p.append(el(
        '<w:pPr xmlns:w="%s"><w:keepNext/><w:keepLines/><w:spacing w:line="320" '
        'w:lineRule="exact" w:after="0" w:before="0"/><w:ind w:firstLine="0"/>'
        '<w:jc w:val="center"/></w:pPr>' % W))
    return p


def _measure(text, pt, bold=False):
    from PIL import ImageFont
    path = ('/usr/share/fonts/windows-fonts/timesbd.ttf' if bold
            else '/usr/share/fonts/windows-fonts/times.ttf')
    f = _FONTS.setdefault(path, ImageFont.truetype(path, 1000))
    return sum(f.getlength(c) / 1000 * pt if ord(c) < 128 else pt for c in text)


_FONTS = {}


def wrap_header(text, width_dxa, pt):
    """Wrap a header label at spaces only; shrink the font if a single word is too wide."""
    avail = width_dxa / 20 - 2 * (55 / 1440 * 72)
    size = pt
    words = text.split(' ')
    widest = max(words, key=lambda x: _measure(x, pt, True)) if words else text
    while _measure(widest, size, True) > avail - 1 and size > 7.0:
        size -= 0.25
    lines, cur = [], words[0]
    for word in words[1:]:
        if _measure(cur + ' ' + word, size, True) <= avail:
            cur += ' ' + word
        else:
            lines.append(cur)
            cur = word
    lines.append(cur)
    return lines, size


def build_table(rows, widths_dxa, math_lookup, *, size='21', center_cols=None,
                left_cols=None, head=True):
    """rows: list of list[str]; widths_dxa: list[int] summing to TEXT_WIDTH_DXA."""
    assert abs(sum(widths_dxa) - TEXT_WIDTH_DXA) <= 2, sum(widths_dxa)
    ncol = len(widths_dxa)
    assert all(len(r) == ncol for r in rows), [len(r) for r in rows]

    tbl = el('<w:tbl xmlns:w="%s"/>' % W)
    tblPr = etree.SubElement(tbl, w('tblPr'))
    tblPr.append(el('<w:tblW xmlns:w="%s" w:type="auto" w:w="0"/>' % W))
    tblPr.append(el('<w:jc xmlns:w="%s" w:val="center"/>' % W))
    tblPr.append(el('<w:tblLayout xmlns:w="%s" w:type="fixed"/>' % W))
    tblPr.append(el(
        '<w:tblLook xmlns:w="%s" w:firstColumn="1" w:firstRow="1" w:lastColumn="0" '
        'w:lastRow="0" w:noHBand="0" w:noVBand="1" w:val="04A0"/>' % W))
    tblPr.append(el(
        '<w:tblBorders xmlns:w="%s"><w:top w:val="single" w:sz="10" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="10" w:color="000000"/>'
        '<w:left w:val="nil"/><w:right w:val="nil"/>'
        '<w:insideH w:val="nil"/><w:insideV w:val="nil"/></w:tblBorders>' % W))
    grid = etree.SubElement(tbl, w('tblGrid'))
    for wd in widths_dxa:
        grid.append(el('<w:gridCol xmlns:w="%s" w:w="%d"/>' % (W, wd)))

    center_cols = set(center_cols or [])
    left_cols = set(left_cols or [])
    for ri, row in enumerate(rows):
        is_head = head and ri == 0
        tr = etree.SubElement(tbl, w('tr'))
        trPr = etree.SubElement(tr, w('trPr'))
        trPr.append(el('<w:cantSplit xmlns:w="%s"/>' % W))
        if is_head:
            trPr.append(el('<w:tblHeader xmlns:w="%s"/>' % W))
        for ci, (txt, wd) in enumerate(zip(row, widths_dxa)):
            tc = etree.SubElement(tr, w('tc'))
            tcPr = etree.SubElement(tc, w('tcPr'))
            tcPr.append(el('<w:tcW xmlns:w="%s" w:type="dxa" w:w="%d"/>' % (W, wd)))
            tcPr.append(el('<w:vAlign xmlns:w="%s" w:val="center"/>' % W))
            tcPr.append(el('<w:tcMar xmlns:w="%s"><w:top w:w="70" w:type="dxa"/>'
                           '<w:bottom w:w="70" w:type="dxa"/>'
                           '<w:left w:w="55" w:type="dxa"/>'
                           '<w:right w:w="55" w:type="dxa"/></w:tcMar>' % W))
            if is_head:
                tcPr.append(el('<w:tcBorders xmlns:w="%s"><w:bottom w:val="single" '
                               'w:sz="6"/></w:tcBorders>' % W))
            p = _para(is_head, size)
            cell_size = size
            # alignment: header centred; numeric columns centred; prose columns left
            jc = 'center'
            if not is_head:
                if ci in left_cols:
                    jc = 'left'
                elif ci not in center_cols and ci != 0:
                    jc = 'left'
            p.find(w('pPr')).find(w('jc')).set(w('val'), jc)
            pieces = [txt]
            if is_head and ' ' in txt:
                lines, cell_pt = wrap_header(txt, wd, float(size) / 2)
                pieces = lines
                cell_size = str(int(round(cell_pt * 2)))
            elif is_head:
                # no legal breakpoint: shrink until the token fits on one line
                pt = float(size) / 2
                avail = wd / 20 - 2 * (55 / 1440 * 72)
                while _measure(txt, pt, True) > avail - 0.5 and pt > 6.5:
                    pt -= 0.25
                cell_size = str(int(round(pt * 2)))
            rpr = _cell_rpr(is_head, cell_size)
            if len(pieces) > 1:
                segs = []
                for li, line in enumerate(pieces):
                    if li:
                        segs.append(('text', '\n'))
                    segs.extend(tokenize_inline(line))
                seq = segs
            else:
                seq = tokenize_inline(txt)
            for kind, payload in seq:
                if kind == 'math':
                    p.append(math_lookup(payload))
                    continue
                sup = kind == 'sup'
                # a cell may carry stacked values separated by "\n" (V1 style: <w:br/>)
                for li, piece in enumerate(payload.split('\n')):
                    run = make_run(piece, SUP_RUN_RPR if sup else rpr)
                    if li:
                        t_el = run.find(w('t'))
                        run.insert(list(run).index(t_el), el('<w:br xmlns:w="%s"/>' % W))
                    p.append(run)
            tc.append(p)
    return tbl
