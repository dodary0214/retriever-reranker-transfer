"""Checks shared by the figure scripts: text/legend overlap (window extents), marker overlap of value labels,
font sizes, and (when $PAPER_NUMBERS names a LaTeX file of \\newcommand macros) value labels vs those macros."""
import itertools
import json
import os
import re

import matplotlib.text as mtext
from matplotlib.legend import Legend

NUMBERS = os.environ.get('PAPER_NUMBERS')


def macros():
    m = {}
    if not NUMBERS:
        return m
    for l in open(NUMBERS):
        x = re.match(r'\\newcommand\{\\(\w+)\}\{(.*)\}\s*$', l.strip())
        if x:
            m[x.group(1)] = x.group(2)
    return m


def _texts(fig):
    """visible, non-empty text artists that are not inside a legend; legends as whole boxes."""
    legends = [a for a in fig.findobj(Legend) if a.get_visible()]
    inside = set()
    for lg in legends:
        inside.update(id(t) for t in lg.get_texts())
        if lg.get_title():
            inside.add(id(lg.get_title()))
    items = []
    for t in fig.findobj(mtext.Text):
        if id(t) in inside or not t.get_visible() or not t.get_text().strip():
            continue
        items.append((f'text "{t.get_text()[:30]}"', t))
    for i, lg in enumerate(legends):
        items.append((f'legend {i}', lg))
    return items


def overlaps(fig, markers=()):
    """Return list of overlapping pairs among texts/legends, and text-vs-marker pairs.
    markers: list of (name, x_disp, y_disp, radius_px)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    items = [(n, a.get_window_extent(r)) for n, a in _texts(fig)]
    bad = []
    for (n1, b1), (n2, b2) in itertools.combinations(items, 2):
        if b1.overlaps(b2) and b1.width > 0 and b2.width > 0:
            bad.append((n1, n2))
    W, H = fig.bbox.width, fig.bbox.height
    for n, b in items:
        if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > W + 0.5 or b.y1 > H + 0.5:
            bad.append((n, 'outside figure'))
        for mn, x, y, rad in markers:
            if b.x0 - rad < x < b.x1 + rad and b.y0 - rad < y < b.y1 + rad:
                bad.append((n, mn))
    return bad, len(items)


def min_font(fig):
    return min(t.get_fontsize() for t in fig.findobj(mtext.Text) if t.get_visible() and t.get_text().strip())


def report(name, fig, markers=(), labels=None, out=None):
    bad, n = overlaps(fig, markers)
    rep = {'figure': name, 'text_items': n, 'overlaps': bad, 'min_font_pt': min_font(fig),
           'size_in': list(fig.get_size_inches())}
    if labels is not None and NUMBERS:
        mac = macros()
        rep['label_check'] = [(lab, mname, mac.get(mname), lab == mac.get(mname)) for lab, mname in labels]
    if out:
        json.dump(rep, open(out, 'w'), indent=1, ensure_ascii=False)
    return rep
