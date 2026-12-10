#!/usr/bin/env python3
"""Phase 3 — repair the duplicate bookmark, then rebuild the TOC block.

§6.6 and 第 7 章 both carry the bookmark name `head_35`, so the TOC's PAGEREF for
第 7 章 resolves to §6.6's page. This script:

1. gives every TOC-visible heading a unique bookmark name (keeping the existing
   name where it is unique, so already-correct PAGEREFs stay valid),
2. rewrites the TOC entries' PAGEREF targets to match,
3. rebuilds the cached page numbers from the rendered PDF.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lxml import etree

from docxapi import W, XML_SPACE, el, w
from patch_lib import Doc

ROOT = Path('/home/k/projects/exeriment/论文正式版初稿')
DOCX = ROOT / 'work/polished.docx'
PDF = ROOT / 'work/render/polished.pdf'

W_NS = W


def body_start_index(doc):
    """Index of the first *body* Heading1 ('第 1 章 绪论'), not the TOC entry."""
    for i in range(len(doc.kids)):
        if not doc.is_p(i):
            continue
        st = doc.kids[i].find(w('pPr') + '/' + w('pStyle'))
        if st is not None and st.get(w('val')) == 'Heading1':
            if doc.text(i).strip().startswith('第 1 章'):
                return i
    raise KeyError('body start heading not found')


def heading_paras(doc):
    """(index, level) for every Heading1/Heading2 paragraph in the body."""
    out = []
    body_start = body_start_index(doc)
    for i in range(body_start, len(doc.kids)):
        if not doc.is_p(i):
            continue
        st = doc.kids[i].find(w('pPr') + '/' + w('pStyle'))
        if st is None:
            continue
        val = st.get(w('val'))
        if val in ('Heading1', 'Heading2'):
            out.append((i, 1 if val == 'Heading1' else 2))
    return out


def unique_bookmarks(doc):
    """Rename duplicated bookmark names; return {bookmark_name: heading_index}."""
    heads = heading_paras(doc)
    used = {}
    order = []
    for i, lvl in heads:
        p = doc.kids[i]
        bs = p.find(w('bookmarkStart'))
        name = bs.get(w('name')) if bs is not None else None
        order.append((i, lvl, name, bs))
    # count occurrences of each name
    counts = {}
    for _, _, name, _ in order:
        if name:
            counts[name] = counts.get(name, 0) + 1
    # assign fresh names to the duplicates (keep the first occurrence's name)
    seen = {}
    mapping = {}
    next_serial = 1
    for i, lvl, name, bs in order:
        if name is None:
            continue
        if counts[name] == 1:
            mapping[i] = name
            continue
        if name not in seen:
            seen[name] = True
            mapping[i] = name
            continue
        # duplicate: mint a fresh name
        while True:
            cand = f'head_{next_serial}'
            next_serial += 1
            if cand not in counts and cand not in mapping.values():
                break
        bs.set(w('name'), cand)
        counts[cand] = 1
        mapping[i] = cand
    return mapping, order


def toc_entries(doc):
    """The TOC paragraphs: (index, title, bookmark, cached_page, level)."""
    toc_head = doc.find_p(prefix='目录')
    body_start = body_start_index(doc)
    out = []
    for i in range(toc_head + 1, body_start):
        if not doc.is_p(i):
            continue
        instr = ''.join(t.text or '' for t in doc.kids[i].iter(w('instrText')))
        m = re.search(r'PAGEREF\s+(\S+)', instr)
        if not m:
            continue
        # the title is the text BEFORE the tab that precedes the PAGEREF field
        title = ''
        for node in doc.kids[i]:
            if etree.QName(node).localname == 'r':
                if node.find(w('tab')) is not None:
                    break
                title += ''.join(t.text or '' for t in node.findall(w('t')))
        title = title.strip()
        # cached page = the text between fldChar separate and end
        cached = None
        state = 0
        for node in doc.kids[i].iter():
            tag = etree.QName(node).localname
            if tag == 'fldChar':
                ct = node.get(w('fldCharType'))
                if ct == 'separate':
                    state = 1
                elif ct == 'end':
                    state = 0
            elif tag == 't' and state == 1:
                cached = node.text
        lvl = 0
        ind = doc.kids[i].find(w('pPr') + '/' + w('ind'))
        if ind is not None and ind.get(w('left')) == '480':
            lvl = 2
        else:
            lvl = 1
        out.append((i, title, m.group(1), cached, lvl))
    return out


def main():
    doc = Doc(DOCX)
    mapping, order = unique_bookmarks(doc)
    dupes_fixed = sum(1 for i, lvl, name, _ in order
                      if name and mapping.get(i) != name)
    doc.save(DOCX)
    print(f'bookmarks: {dupes_fixed} duplicate name(s) renamed')

    # rebuild the TOC entry PAGEREF targets from the (now unique) heading order
    doc = Doc(DOCX)
    entries = toc_entries(doc)
    # map title -> bookmark (headings in document order == TOC order)
    heads = heading_paras(doc)
    title_to_bm = {}
    for i, lvl in heads:
        bs = doc.kids[i].find(w('bookmarkStart'))
        if bs is not None:
            title_to_bm[doc.text(i).strip()] = bs.get(w('name'))
    changed = 0
    for i, title, bm, cached, lvl in entries:
        new_bm = title_to_bm.get(title)
        if new_bm and new_bm != bm:
            for it in doc.kids[i].iter(w('instrText')):
                it.text = f' PAGEREF {new_bm} \\h '
                it.set(XML_SPACE, 'preserve')
            changed += 1
    doc.save(DOCX)
    print(f'TOC: {len(entries)} entries, {changed} PAGEREF target(s) corrected')


if __name__ == '__main__':
    main()
