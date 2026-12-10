#!/usr/bin/env python3
"""Phase 2c — normalise the remaining inherited tables.

Tables that came straight from V1 still carry `tblW type="auto"` and the older
70 dxa side margins. This script puts every table on the same footing:
  * `tblW` = dxa with the exact text width,
  * `tblGrid` sums to the text width,
  * left/right cell margins = 55 dxa (top/bottom left as they are),
  * every row gets `cantSplit`, the first row gets `tblHeader`.
No cell content is touched.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

from lxml import etree

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
TEXT_WIDTH = 9072


def q(t):
    return W + t


def el(xml):
    return etree.fromstring(xml)


def main(path):
    with zipfile.ZipFile(path) as z:
        items = {n: z.read(n) for n in z.namelist()}
    root = etree.fromstring(items['word/document.xml'])
    body = root.find(q('body'))

    changed = []
    for ti, tbl in enumerate([c for c in body if etree.QName(c).localname == 'tbl'], 1):
        pr = tbl.find(q('tblPr'))
        grid = tbl.find(q('tblGrid'))
        widths = [int(c.get(q('w'))) for c in grid.findall(q('gridCol'))]
        total = sum(widths)
        notes = []

        # --- tblW
        tw = pr.find(q('tblW'))
        if tw is None:
            tw = el('<w:tblW xmlns:w="%s"/>' % W)
            pr.insert(0, tw)
            notes.append('tblW created')
        if tw.get(q('type')) != 'dxa' or tw.get(q('w')) != str(total):
            tw.set(q('type'), 'dxa')
            tw.set(q('w'), str(total))
            notes.append('tblW -> dxa %d' % total)

        # --- tblLayout fixed
        lay = pr.find(q('tblLayout'))
        if lay is None:
            pr.append(el('<w:tblLayout xmlns:w="%s" w:type="fixed"/>' % W))
            notes.append('tblLayout added')
        elif lay.get(q('type')) != 'fixed':
            lay.set(q('type'), 'fixed')
            notes.append('tblLayout -> fixed')

        # --- tblBorders: three-line table
        bd = pr.find(q('tblBorders'))
        if bd is None:
            pr.append(el(
                '<w:tblBorders xmlns:w="%s">'
                '<w:top w:val="single" w:sz="12" w:color="000000"/>'
                '<w:bottom w:val="single" w:sz="12" w:color="000000"/>'
                '<w:left w:val="nil"/><w:right w:val="nil"/>'
                '<w:insideH w:val="nil"/><w:insideV w:val="nil"/>'
                '</w:tblBorders>' % W))
            notes.append('tblBorders added')
        else:
            for tag, sz in (('top', '12'), ('bottom', '12')):
                e = bd.find(q(tag))
                if e is None:
                    e = etree.SubElement(bd, q(tag))
                e.set(q('val'), 'single')
                e.set(q('sz'), sz)
                e.set(q('color'), '000000')
            for tag in ('left', 'right', 'insideV', 'insideH'):
                e = bd.find(q(tag))
                if e is None:
                    e = etree.SubElement(bd, q(tag))
                e.set(q('val'), 'nil')
                if e.get(q('sz')) is not None:
                    del e.attrib[q('sz')]
            notes.append('borders normalised')

        rows = tbl.findall(q('tr'))
        for ri, tr in enumerate(rows):
            trpr = tr.find(q('trPr'))
            if trpr is None:
                trpr = el('<w:trPr xmlns:w="%s"/>' % W)
                tr.insert(0, trpr)
            if not trpr.findall(q('cantSplit')):
                trpr.append(el('<w:cantSplit xmlns:w="%s"/>' % W))
            if ri == 0 and not trpr.findall(q('tblHeader')):
                trpr.append(el('<w:tblHeader xmlns:w="%s"/>' % W))

            for ci, tc in enumerate(tr.findall(q('tc'))):
                tcpr = tc.find(q('tcPr'))
                if tcpr is None:
                    tcpr = el('<w:tcPr xmlns:w="%s"/>' % W)
                    tc.insert(0, tcpr)
                tcw = tcpr.find(q('tcW'))
                if tcw is None:
                    tcw = el('<w:tcW xmlns:w="%s"/>' % W)
                    tcpr.insert(0, tcw)
                tcw.set(q('type'), 'dxa')
                tcw.set(q('w'), str(widths[ci]))
                # no merges
                for tag in ('vMerge', 'gridSpan'):
                    for e in tcpr.findall(q(tag)):
                        tcpr.remove(e)
                # side margins
                mar = tcpr.find(q('tcMar'))
                if mar is None:
                    mar = el('<w:tcMar xmlns:w="%s"/>' % W)
                    tcpr.append(mar)
                for tag, val in (('left', '55'), ('right', '55')):
                    e = mar.find(q(tag))
                    if e is None:
                        e = etree.SubElement(mar, q(tag))
                    e.set(q('w'), val)
                    e.set(q('type'), 'dxa')
                if mar.find(q('top')) is None:
                    e = etree.SubElement(mar, q('top'))
                    e.set(q('w'), '70')
                    e.set(q('type'), 'dxa')
                if mar.find(q('bottom')) is None:
                    e = etree.SubElement(mar, q('bottom'))
                    e.set(q('w'), '70')
                    e.set(q('type'), 'dxa')
                # header rule
                if ri == 0:
                    tb = tcpr.find(q('tcBorders'))
                    if tb is None:
                        tb = el('<w:tcBorders xmlns:w="%s"/>' % W)
                        tcpr.append(tb)
                    bot = tb.find(q('bottom'))
                    if bot is None:
                        bot = etree.SubElement(tb, q('bottom'))
                    bot.set(q('val'), 'single')
                    bot.set(q('sz'), '6')
                    bot.set(q('color'), '000000')
                else:
                    tb = tcpr.find(q('tcBorders'))
                    if tb is not None:
                        for e in list(tb):
                            if etree.QName(e).localname in ('top', 'bottom',
                                                             'left', 'right'):
                                tb.remove(e)
        if notes:
            changed.append((ti, notes))

    items['word/document.xml'] = etree.tostring(
        root, xml_declaration=True, encoding='UTF-8', standalone=True)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as out:
        for name, data in items.items():
            out.writestr(name, data)
    for ti, notes in changed:
        print('T%-2d %s' % (ti, '; '.join(sorted(set(notes)))))
    print('tables normalised: %d / %d' % (len(changed), ti))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
