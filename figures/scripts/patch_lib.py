"""Shared document-editing helpers for the staged V2_clean patches."""
from __future__ import annotations

import copy
import json
import re
import zipfile
from pathlib import Path
from lxml import etree

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import omml
from docxapi import (NSW, NSM, W, M, XML_SPACE, el, w, make_para, make_heading,
                     make_equation, make_run, BODY_RUN_RPR, SMALL_RUN_RPR,
                     CAPTION_PPR, FIGNOTE_PPR, BODY_PPR, NOPRINT_IND_PPR)

ROOT = Path('/home/k/projects/exeriment')
DOCX = ROOT / '论文正式版初稿/polish/PatchCore_V2_polished.docx'
BASELINE = ROOT / '论文正式版初稿/baseline/PatchCore_V2_clean.pristine.docx'


def math(payload: str):
    return omml.element(payload)


class Doc:
    def __init__(self, path: Path = DOCX):
        self.path = Path(path)
        self.z = zipfile.ZipFile(self.path)
        self.items = {n: self.z.read(n) for n in self.z.namelist()}
        self.root = etree.fromstring(self.items['word/document.xml'])
        self.body = self.root.find(w('body'))
        self._refresh()

    def _refresh(self):
        self.kids = list(self.body)

    # ---------------- text helpers
    def text(self, i) -> str:
        return ''.join(t.text or '' for t in self.kids[i].iter(w('t')))

    def is_p(self, i) -> bool:
        return etree.QName(self.kids[i]).localname == 'p'

    def is_tbl(self, i) -> bool:
        return etree.QName(self.kids[i]).localname == 'tbl'

    def find_p(self, prefix=None, contains=None, start=0, math_text=('',)):
        """Locate a paragraph by its visible text.

        `math_text` optionally names inline OMML snippets whose text counts as visible,
        so a paragraph split by an oMath can still be matched by a plain prefix.
        """
        for i in range(start, len(self.kids)):
            if not self.is_p(i):
                continue
            raw = self.text(i)
            rich = raw
            if math_text:
                rich = ''.join(
                    ('<' + ''.join(t.text or '' for t in c.iter(w('t'))) + '>')
                    if etree.QName(c).localname == 'oMath'
                    else ''.join(t.text or '' for t in c.iter(w('t')))
                    for c in self.kids[i])
            for hay in (raw, rich):
                if prefix is not None and hay.startswith(prefix):
                    return i
                if contains is not None and contains in hay:
                    return i
        raise KeyError(prefix or contains)

    def find_all(self, contains, start=0):
        out = []
        for i in range(start, len(self.kids)):
            if self.is_p(i) and contains in self.text(i):
                out.append(i)
        return out

    def find_table_after(self, i):
        for j in range(i, len(self.kids)):
            if self.is_tbl(j):
                return j
        raise KeyError(i)

    # ---------------- mutation
    def replace_paragraph(self, i, new_p):
        old = self.kids[i]
        old.addprevious(new_p)
        self.body.remove(old)
        self._refresh()

    def replace_text(self, i, new_text):
        """Keep pPr and the first run's rPr, replace all visible text."""
        p = self.kids[i]
        runs = p.findall(w('r'))
        keep = None
        first_text_run = None
        for r in runs:
            if r.find(w('t')) is not None:
                first_text_run = r
                break
        if first_text_run is None:
            raise ValueError(f'paragraph {i}: no text run')
        keep = first_text_run
        for r in runs:
            if r is not keep:
                p.remove(r)
        for t in keep.findall(w('t')):
            keep.remove(t)
        t = etree.SubElement(keep, w('t'))
        t.text = new_text
        t.set(XML_SPACE, 'preserve')
        return p

    def set_rich_text(self, i, spec):
        """Replace paragraph runs with a list of ('text'|'sup'|'math'|'code', payload)."""
        p = self.kids[i]
        for r in p.findall(w('r')):
            p.remove(r)
        base_rpr = BODY_RUN_RPR
        for kind, payload in spec:
            if kind == 'math':
                p.append(math(payload))
            elif kind == 'sup':
                p.append(make_run(payload, base_rpr.replace(
                    '<w:sz w:val="24"/>', '<w:sz w:val="24"/><w:vertAlign w:val="superscript"/>')))
            else:
                p.append(make_run(payload, base_rpr))
        return p

    def insert_after(self, i, nodes):
        anchor = self.kids[i]
        for node in nodes:
            anchor.addnext(node)
            anchor = node
        self._refresh()

    def insert_before(self, i, nodes):
        anchor = self.kids[i]
        for node in nodes:
            anchor.addprevious(node)
        self._refresh()

    def append_at(self, i, nodes):
        """Insert nodes right after child i (used for table+caption blocks)."""
        self.insert_after(i, nodes)

    def delete(self, i):
        self.body.remove(self.kids[i])
        self._refresh()

    def save(self, path: Path | None = None):
        path = Path(path or self.path)
        xml = etree.tostring(self.root, xml_declaration=True, encoding='UTF-8', standalone=True)
        self.items['word/document.xml'] = xml
        with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as out:
            for name, data in self.items.items():
                out.writestr(name, data)

    # ---------------- tables
    def table_rows(self, i):
        tbl = self.kids[i]
        rows = []
        for tr in tbl.findall(w('tr')):
            rows.append([''.join(t.text or '' for t in tc.iter(w('t'))).strip()
                         for tc in tr.findall(w('tc'))])
        return rows


def para(text, *, indent=True, caption=False, fignote=False, size='24'):
    return make_para(text, math, indent=indent, caption=caption, fignote=fignote, size=size)
