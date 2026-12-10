#!/usr/bin/env python3
"""LaTeX -> OMML via pandoc, with the normalisation learned from the V3 pass.

* `\\|...\\|` is emitted by pandoc as U+2225, which Word/LO draw as slanted bars;
  Word's own norm character is U+2016, so substitute it.
* `\\arg\\min_{...}` puts the constraint under "min" only; `\\operatorname*{argmin}`
  keeps it under the whole operator (intended for eq. 4-2).
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

from lxml import etree

PANDOC = '/home/k/projects/exeriment/论文正式版初稿/build/pandoc'
M = '{http://schemas.openxmlformats.org/officeDocument/2006/math}'
NS = 'http://schemas.openxmlformats.org/officeDocument/2006/math'
CACHE_PATH = Path('/home/k/projects/exeriment/论文正式版初稿/build/omml_cache.json')


def _normalise_latex(latex: str) -> str:
    latex = re.sub(r'\\arg\s*\\min\s*_', r'\\operatorname*{argmin}_', latex)
    return latex


def _convert(latex: str) -> str:
    latex = _normalise_latex(latex)
    with tempfile.TemporaryDirectory() as td:
        md = Path(td) / 'f.md'
        docx = Path(td) / 'f.docx'
        md.write_text(f'$${latex}$$\n', encoding='utf-8')
        subprocess.run([PANDOC, str(md), '-o', str(docx)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        with zipfile.ZipFile(docx) as z:
            root = etree.fromstring(z.read('word/document.xml'))
        oms = list(root.iter(M + 'oMath'))
        assert len(oms) == 1, f'{latex!r}: got {len(oms)} oMath'
        xml = etree.tostring(oms[0], encoding='unicode')
    xml = xml.replace('∥', '‖')          # U+2225 -> U+2016
    return xml


def get(latex: str) -> str:
    """Return cached OMML XML for a LaTeX snippet (generating it if needed)."""
    cache = json.loads(CACHE_PATH.read_text(encoding='utf-8')) if CACHE_PATH.exists() else {}
    key = latex.strip()
    if key not in cache:
        cache[key] = _convert(key)
        CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding='utf-8')
    return cache[key]


def element(latex: str):
    return etree.fromstring(get(latex))


def plain_text(xml_or_el) -> str:
    el = etree.fromstring(xml_or_el) if isinstance(xml_or_el, str) else xml_or_el
    return ''.join(t.text or '' for t in el.iter(M + 't'))


if __name__ == '__main__':
    import sys
    for s in sys.argv[1:]:
        print(s, '=>', plain_text(get(s)))
