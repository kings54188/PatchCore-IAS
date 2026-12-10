#!/usr/bin/env python3
"""Text metrics for table cells: measure a string in Times New Roman / 宋体 at a
given point size and report whether it fits a column width (twips).

Twips -> points: 1 pt = 20 twips.  A cell's usable width is the column width
minus the left/right cell margins.
"""
from __future__ import annotations

from PIL import ImageFont

TIMES = '/usr/share/fonts/windows-fonts/times.ttf'
TIMES_BD = '/usr/share/fonts/windows-fonts/timesbd.ttf'

# 宋体 / SimSun metrics: CJK glyphs are full-width (1 em); latin runs use Times.
CJK = ('⺀-鿿＀-￯　-〿'
       '！-＠［-｀｛-･'
       '‐-‧‰-⁞'
       '、-〃〈-】〔-〟'
       '！-＃％-＊，-／：-＠［-｀｛-･'
       '‐-‧‰-⁞')


def _is_cjk(ch):
    o = ord(ch)
    return (0x2E80 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF
            or 0xFF00 <= o <= 0xFF60 or 0xFFE0 <= o <= 0xFFE6
            or 0x3000 <= o <= 0x303F or 0x2010 <= o <= 0x201F
            or 0x2026 == o or 0x00B7 == o or 0x2014 <= o <= 0x2015)


_FONTS = {}


def _font(path):
    if path not in _FONTS:
        _FONTS[path] = ImageFont.truetype(path, 1000)
    return _FONTS[path]


def width_pt(text, pt, bold=False):
    """Width of `text` in points at font size `pt`."""
    f = _font(TIMES_BD if bold else TIMES)
    total = 0.0
    for ch in text:
        if _is_cjk(ch):
            total += pt
        else:
            total += f.getlength(ch) / 1000.0 * pt
    return total


def width_twips(text, pt, bold=False):
    return width_pt(text, pt, bold) * 20


def fits(text, col_twips, pt, bold=False, margin_twips=110):
    """True when `text` fits on one line inside a column of `col_twips`."""
    return width_twips(text, pt, bold) <= col_twips - margin_twips


def shrink_to_fit(text, col_twips, pt, bold=False, margin_twips=110,
                  min_pt=6.5):
    """Largest size <= pt at which `text` fits on one line."""
    size = pt
    while size > min_pt and not fits(text, col_twips, size, bold, margin_twips):
        size -= 0.25
    return size


def wrap_at_spaces(text, col_twips, pt, bold=False, margin_twips=110):
    """Wrap `text` at spaces; returns a list of lines (never breaks a word)."""
    limit = col_twips - margin_twips
    words = text.split(' ')
    lines, cur = [], ''
    for word in words:
        cand = word if not cur else cur + ' ' + word
        if width_twips(cand, pt, bold) <= limit or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def longest_token(text):
    """The longest unbreakable token in `text` (CJK counted per char)."""
    toks = []
    for part in text.split(' '):
        if any(_is_cjk(c) for c in part):
            toks.extend(list(part))
        else:
            toks.append(part)
    return max(toks, key=lambda s: width_twips(s, 12, True)) if toks else ''
