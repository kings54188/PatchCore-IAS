#!/usr/bin/env python3
"""Check that the .docx TOC cached page numbers match the rendered PDF truth."""
import re
import sys

from lxml import etree

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'


def q(t):
    return W + t


def docx_toc(path):
    tree = etree.parse(path)
    body = tree.getroot().find(q('body'))
    out = []
    for p in body:
        if etree.QName(p).localname != 'p':
            continue
        instr = ''.join(x.text or '' for x in p.iter(q('instrText')))
        m = re.search(r'PAGEREF\s+(\S+)', instr)
        if not m:
            continue
        parts = []
        for node in p:
            if etree.QName(node).localname == 'r':
                for ch in node:
                    tag = etree.QName(ch).localname
                    if tag == 't':
                        parts.append(ch.text or '')
                    elif tag == 'tab':
                        parts.append('\t')
        s = ''.join(parts)
        title, _, page = s.rpartition('\t')
        out.append((title.strip(), page.strip(), m.group(1)))
    return out


def main(docx_path, truth_rows):
    truth = {r['title']: r['actual'] for r in truth_rows}
    rows = docx_toc(docx_path)
    bad = []
    for title, page, bm in rows:
        exp = truth.get(title)
        if exp is None:
            bad.append((title, page, 'NO-TRUTH'))
        elif page != exp:
            bad.append((title, page, exp))
    print('docx TOC entries=%d  mismatches=%d' % (len(rows), len(bad)))
    for t, p, e in bad:
        print('  MISMATCH %-44s docx=%-5s pdf=%s' % (t[:44], p, e))
    return len(rows), bad


if __name__ == '__main__':
    sys.path.insert(0, '/home/k/projects/exeriment/论文正式版初稿/work')
    from toc_truth import main as truth_main
    rows, _ = truth_main(sys.argv[2])
    n, bad = main(sys.argv[1], rows)
    sys.exit(1 if bad else 0)
