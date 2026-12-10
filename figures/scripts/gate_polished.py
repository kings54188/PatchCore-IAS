#!/usr/bin/env python3
"""Phase 4 — the six acceptance gates.

Runs against the polished .docx + .pdf and prints a machine-readable report:

  1  禁词 / 硬伤零残留扫描（含 §1.2 标号核对）
  2  公式完整性（原生 OMML、无裸 $ / \\frac / \\sum / 乱码，编号公式存在）
  3  三线表规范（几何 + 无破词 + 无溢出）
  4  目录页码真值对账（PDF 与 docx 缓存双向）
  5  前置页与隐私留白（封面 / 声明 / 摘要 / 目录 / 致谢）
  6  孤行与空页检查
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

from lxml import etree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'tool_scripts'))

import fit_audit          # noqa: E402
import tbl_audit          # noqa: E402
import toc_truth          # noqa: E402
import toc_docx_check     # noqa: E402

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
M = '{http://schemas.openxmlformats.org/officeDocument/2006/math}'
HEADER = '河南工学院本科毕业设计'


def q(t):
    return W + t


def load_docx(path):
    with zipfile.ZipFile(path) as z:
        return etree.fromstring(z.read('word/document.xml')).getroottree(), z.namelist()


def all_text(tree):
    return '\n'.join(t.text or '' for t in tree.getroot().iter(q('t')))


def pdf_text(pdf):
    out = subprocess.run(['pdftotext', '-layout', str(pdf), '-'],
                         capture_output=True, text=True, check=True).stdout
    pages = out.split('\f')
    # pdftotext appends a trailing form feed -> one empty trailing element
    while pages and not pages[-1].strip():
        pages.pop()
    return pages


def gate1_banned(docx_tree, pdf_pages):
    """Banned strings must be gone; §1.2 citations must read [11]..[15]."""
    body = all_text(docx_tree)
    pdftext = '\n'.join(pdf_pages)
    banned = [
        '「', '」', '14 张异常样本', 'Linux 工作站 CPU 环境', 'ACACAC',
        '阀值', '测试机 A', 'agg2_k256', '错误!未定义书签',
        '（表3.1）', '（表3.1 )', '(表3.1)',
    ]
    hits = {b: body.count(b) + pdftext.count(b) for b in banned}
    hits = {k: v for k, v in hits.items() if v}
    # §1.2 citations
    cite_ok = {}
    for p in docx_tree.getroot().iter(q('p')):
        txt = ''.join(t.text or '' for t in p.iter(q('t')))
        if 'SoftPatch 在局部特征层' not in txt:
            continue
        sup = []
        for r in p.findall(q('r')):
            rpr = r.find(q('rPr'))
            if rpr is not None and rpr.find(q('vertAlign')) is not None:
                sup.append(''.join(t.text or '' for t in r.findall(q('t'))))
        cite_ok['superscripts'] = sup
        cite_ok['expected'] = ['[11]', '[12]', '[13]', '[14]', '[15]']
        cite_ok['ok'] = sup == ['[11]', '[12]', '[13]', '[14]', '[15]']
        break
    # every superscript citation must be a well-formed [n]
    bad_sup = []
    for r in docx_tree.getroot().iter(q('r')):
        rpr = r.find(q('rPr'))
        if rpr is None or rpr.find(q('vertAlign')) is None:
            continue
        s = ''.join(t.text or '' for t in r.findall(q('t')))
        if s.strip() and not re.fullmatch(r'\[\d+(?:[，,–-]\d+)*\]', s):
            bad_sup.append(s)
    return hits, cite_ok, bad_sup


def gate2_formulas(docx_tree):
    body = all_text(docx_tree)
    omml = list(docx_tree.getroot().iter(M + 'oMath'))
    naked = {k: body.count(k) for k in ('$', '\\frac', '\\sum', '\\int',
                                        '\\mathrm', '~') if body.count(k)}
    # the seven numbered equations
    labels = {}
    for p in docx_tree.getroot().iter(q('p')):
        txt = ''.join(t.text or '' for t in p.iter(q('t'))).strip()
        m = re.fullmatch(r'\((\d)-(\d)\)', txt)
        if m:
            tag = f'({m.group(1)}-{m.group(2)})'
            oms = p.findall('.//' + M + 'oMath')
            labels[tag] = len(oms)
    need = ['(2-1)', '(2-2)', '(2-3)', '(4-1)', '(4-2)', '(4-3)', '(4-4)']
    missing = [t for t in need if labels.get(t, 0) < 1]
    # a *display* equation paragraph carries the whole line; it must hold exactly
    # one oMath (a duplicated first line would make it two)
    dup = []
    for p in docx_tree.getroot().iter(q('p')):
        oms = p.findall('.//' + M + 'oMath')
        if len(oms) <= 1:
            continue
        txt = ''.join(t.text or '' for t in p.iter(q('t'))).strip()
        # display equations are labelled "(x-y)"; prose paragraphs are not
        if re.fullmatch(r'\(\d-\d\)', txt):
            dup.append((txt, len(oms)))
    return {'naked': naked, 'omml': len(omml), 'labels': labels,
            'missing': missing, 'duplicated_display_equations': dup}


def gate4_toc(docx_path, pdf):
    rows, bad = toc_truth.main(str(pdf))
    with zipfile.ZipFile(docx_path) as z:
        tree = etree.fromstring(z.read('word/document.xml')).getroottree()
        tmp = Path('/tmp/_gate_toc_docx.xml')
        tmp.write_bytes(etree.tostring(tree, xml_declaration=True,
                                       encoding='UTF-8', standalone=True))
    n, dbad = toc_docx_check.main(tmp, rows)
    return {'pdf_entries': len(rows), 'pdf_mismatches': len(bad),
            'docx_entries': n, 'docx_mismatches': len(dbad),
            'bad': [(t, l, a) for t, l, a in bad],
            'dbad': [(t, p, e) for t, p, e in dbad]}


def gate5_front(pdf_pages, docx_tree):
    """Cover / declaration / abstracts / TOC / acknowledgement must be clean."""
    res = {}
    labels = []
    for p in pdf_pages[:8]:
        ls = [l.strip() for l in p.split('\n') if l.strip()]
        lab = None
        for l in reversed(ls):
            if re.fullmatch(r'(?:[IVX]+|\d+)', l):
                lab = l
                break
        labels.append(lab)
    res['page_labels_1_8'] = labels

    cover = pdf_pages[0]
    res['cover_blanks'] = len(re.findall(r'_{8,}', cover))
    # the title may wrap across lines in the PDF, so compare on whitespace-free text
    cover_flat = re.sub(r'\s+', '', cover)
    res['cover_has_title'] = '基于PatchCore的工业产品表面异常检测系统设计与实现' in cover_flat
    decl = pdf_pages[1]
    res['decl_signature_blanks'] = len(re.findall(r'_{6,}', decl))

    # abstracts / TOC
    zh = next((i for i, p in enumerate(pdf_pages) if '摘要：' in p), None)
    en = next((i for i, p in enumerate(pdf_pages) if 'Abstract:' in p), None)
    toc = next((i for i, p in enumerate(pdf_pages)
                if any(l.strip() == '目录' for l in p.split('\n')[:8])), None)
    res['zh_abstract_page'] = zh + 1 if zh is not None else None
    res['en_abstract_page'] = en + 1 if en is not None else None
    res['toc_page'] = toc + 1 if toc is not None else None

    # the abstracts must each occupy exactly one page
    res['zh_abstract_1page'] = bool(
        zh is not None and en is not None and en == zh + 1)
    res['toc_2pages'] = bool(
        toc is not None and '致谢' not in pdf_pages[toc]
        and re.search(r'\S', pdf_pages[toc + 1]) is not None)

    # acknowledgement: heading only, no body text
    ack = None
    for i in range(len(pdf_pages) - 1, -1, -1):
        if '致谢' in pdf_pages[i]:
            ack = i
            break
    res['ack_page'] = ack + 1 if ack is not None else None
    if ack is not None:
        body_lines = [l.strip() for l in pdf_pages[ack].split('\n')
                      if l.strip() and HEADER not in l
                      and not re.fullmatch(r'(?:[IVX]+|\d+)', l.strip())]
        res['ack_residual_lines'] = [l for l in body_lines if l != '致谢']
    return res


def image_pages(pdf):
    """Set of 1-based page numbers that carry at least one raster image."""
    out = subprocess.run(['pdfimages', '-list', str(pdf)],
                         capture_output=True, text=True).stdout
    pages = set()
    for line in out.split('\n')[2:]:
        parts = line.split()
        if parts and parts[0].isdigit():
            pages.add(int(parts[0]))
    return pages


def gate6_pages(pdf_pages, pdf):
    """No page may hold only a handful of stray characters.

    A page that carries a full-width figure is not "blank" even when its text
    is sparse, so pages with images are excluded from the orphan check.
    """
    imgpages = image_pages(pdf)
    thin = []
    for i, p in enumerate(pdf_pages):
        lines = [l.strip() for l in p.split('\n') if l.strip()]
        body = [l for l in lines if HEADER not in l
                and not re.fullmatch(r'(?:[IVX]+|\d+)', l)]
        chars = sum(len(l) for l in body)
        if chars < 200:
            thin.append({'page': i + 1, 'chars': chars,
                         'has_image': (i + 1) in imgpages,
                         'lines': [l[:40] for l in body]})
    return thin


def main():
    docx = Path(sys.argv[1])
    pdf = Path(sys.argv[2])
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else None

    tree, _ = load_docx(docx)
    pages = pdf_text(pdf)

    report = {}
    passed = 0
    total = 0

    # ---- gate 1
    hits, cite_ok, bad_sup = gate1_banned(tree, pages)
    g1 = {'banned_hits': hits, 'citation_1_2': cite_ok,
          'malformed_superscripts': bad_sup}
    g1['pass'] = (not hits and cite_ok.get('ok') and not bad_sup)
    report['1 禁词与硬伤零残留'] = g1
    total += 1
    passed += bool(g1['pass'])

    # ---- gate 2
    g2 = gate2_formulas(tree)
    g2['pass'] = (not g2['naked'] and not g2['missing']
                  and not g2['duplicated_display_equations'])
    report['2 公式完整性'] = g2
    total += 1
    passed += bool(g2['pass'])

    # ---- gate 3
    issues = tbl_audit.main(docx)
    broken = fit_audit.main(docx)
    g3 = {'table_geometry_issues': issues, 'broken_word_cells': broken,
          'tables': 23}
    g3['pass'] = issues == 0 and broken == 0
    report['3 三线表规范'] = g3
    total += 1
    passed += bool(g3['pass'])

    # ---- gate 4
    g4 = gate4_toc(docx, pdf)
    g4['pass'] = g4['pdf_mismatches'] == 0 and g4['docx_mismatches'] == 0
    report['4 目录页码真值'] = g4
    total += 1
    passed += bool(g4['pass'])

    # ---- gate 5
    g5 = gate5_front(pages, tree)
    g5['pass'] = (
        g5['cover_blanks'] == 7
        and g5['cover_has_title']
        and g5['decl_signature_blanks'] == 6
        and g5['zh_abstract_page'] == 3
        and g5['en_abstract_page'] == 4
        and g5['zh_abstract_1page']
        and g5['toc_page'] == 5
        and g5['toc_2pages']
        and not g5.get('ack_residual_lines')
    )
    report['5 前置页与隐私留白'] = g5
    total += 1
    passed += bool(g5['pass'])

    # ---- gate 6
    thin = gate6_pages(pages, pdf)
    # the acknowledgement page is intentionally blank (privacy requirement);
    # a page carrying a full-width figure is not a blank page either
    allowed = {g5.get('ack_page')}
    unexpected = [t for t in thin
                  if t['page'] not in allowed and not t['has_image']]
    g6 = {'thin_pages': thin, 'unexpected_thin': unexpected,
          'pages': len(pages)}
    g6['pass'] = not unexpected
    report['6 孤行与空页'] = g6
    total += 1
    passed += bool(g6['pass'])

    report['_summary'] = {'passed': passed, 'total': total,
                           'pages': len(pages)}
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if out:
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                       encoding='utf-8')
    return 0 if passed == total else 1


if __name__ == '__main__':
    sys.exit(main())
