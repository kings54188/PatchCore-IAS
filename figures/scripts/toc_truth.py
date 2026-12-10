#!/usr/bin/env python3
"""TOC truth reconciliation: compare TOC page numbers against actual heading pages.

For each TOC entry (title -> printed page number as shown in the TOC) find the real
printed page of the matching heading in the body, then assert equality.
"""
import re
import subprocess
import sys

HEADER = '河南工学院本科毕业设计'


def page_texts(pdf):
    out = subprocess.run(['pdftotext', '-layout', pdf, '-'],
                         capture_output=True, text=True, check=True).stdout
    return out.split('\f')


def norm(s):
    return re.sub(r'\s+', '', s)


def printed_labels(pages):
    """The printed page label is the last standalone number/roman line on the page."""
    out = []
    for p in pages:
        lines = [l.strip() for l in p.split('\n') if l.strip()]
        lab = None
        for l in reversed(lines):
            if re.fullmatch(r'(?:[IVX]+|\d+)', l):
                lab = l
                break
        out.append(lab)
    return out


def find_toc_head(pages):
    for i, p in enumerate(pages):
        for line in p.split('\n')[:8]:
            if norm(line) == '目录':
                return i
    return None


def find_body_start(pages, after):
    for i in range(after, len(pages)):
        if HEADER in pages[i] and norm('第1章') in norm(pages[i]):
            return i
    return None


ENTRY_RE = re.compile(r'^(.+?)\.{2,}\s*([IVX]+|\d+)\s*$')


def collect_entries(pages, toc_pages):
    entries = []
    for pi in toc_pages:
        for line in pages[pi].split('\n'):
            m = ENTRY_RE.match(line.strip())
            if m:
                entries.append((m.group(1).strip(), m.group(2), pi + 1))
    return entries


def main(pdf, verbose=False):
    pages = page_texts(pdf)
    n = len(pages)
    labels = printed_labels(pages)

    toc_head = find_toc_head(pages)
    if toc_head is None:
        print('FAIL: no 目录 heading found')
        return [], [('目录', None, None)]
    body_start = find_body_start(pages, toc_head)
    if body_start is None:
        print('FAIL: no body start found')
        return [], [('body', None, None)]

    toc_pages = list(range(toc_head, body_start))
    entries = collect_entries(pages, toc_pages)

    def actual_label(title):
        """Physical page index whose printed label corresponds to this heading."""
        t = norm(title)
        cands = []
        for i in range(body_start, n):
            nt = norm(pages[i])
            if t in nt:
                cands.append(i)
        if not cands:
            return None, None
        # pick the first page where the heading appears as its own line (a heading,
        # not a cross-reference in running text)
        for i in cands:
            for line in pages[i].split('\n'):
                if norm(line) == t:
                    return i, labels[i]
        return cands[0], labels[cands[0]]

    rows, bad = [], []
    for title, label, tocpg in entries:
        phys, act = actual_label(title)
        ok = (act == label) if act is not None else None
        rows.append({'title': title, 'toc': label, 'actual': act,
                     'phys': phys, 'ok': ok})
        if not ok:
            bad.append((title, label, act))

    print('TOC head page=%d  TOC pages=%s  body starts at physical page %d'
          % (toc_head + 1, [p + 1 for p in toc_pages], body_start + 1))
    print('entries=%d  mismatches=%d' % (len(rows), len(bad)))
    for title, label, act in bad:
        print('  MISMATCH %-46s toc=%-4s actual=%s' % (title[:46], label, act))
    if verbose:
        for r in rows:
            print('   %-46s toc=%-4s actual=%-4s phys=%-4s %s'
                  % (r['title'][:46], r['toc'], r['actual'], r['phys'],
                     'OK' if r['ok'] else 'FAIL'))
    return rows, bad


if __name__ == '__main__':
    _, bad = main(sys.argv[1], '-v' in sys.argv)
    sys.exit(1 if bad else 0)
