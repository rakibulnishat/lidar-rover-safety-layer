"""figcheck.py: fail a figure build when anything overlaps, touches or is clipped.

    from figcheck import save_checked
    save_checked(fig, "fig3a.png", width_px=3600, dpi=1000)

Tag background stage bands with artist.set_gid("band"); use diagram=True for box-and-arrow figures.
"""
from itertools import combinations

import numpy as np
from matplotlib.collections import LineCollection, PathCollection, PolyCollection
from matplotlib.legend import Legend
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from matplotlib.transforms import Bbox


def _grow(b, d):
    return Bbox.from_extents(b.x0 - d, b.y0 - d, b.x1 + d, b.y1 + d)


def _hit(a, b):
    return a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1


def _inside(a, b):
    return a.x0 >= b.x0 and a.y0 >= b.y0 and a.x1 <= b.x1 and a.y1 <= b.y1


def _disp(artist, path=None):
    return artist.get_transform().transform_path(artist.get_path() if path is None else path)


def _polys(path, closed):
    return [np.asarray(p, float) for p in path.to_polygons(closed_only=closed) if len(p) > 1]


def _polyline_hit(v, b):
    """True if any segment of the open polyline v (N x 2, NaN rows break it) touches bbox b."""
    if len(v) < 2:
        return False
    p, d = v[:-1], v[1:] - v[:-1]
    t0, t1 = np.zeros(len(p)), np.ones(len(p))
    for k, lo, hi in ((0, b.x0, b.x1), (1, b.y0, b.y1)):
        par = d[:, k] == 0
        with np.errstate(divide="ignore", invalid="ignore"):
            ta, tb = (lo - p[:, k]) / d[:, k], (hi - p[:, k]) / d[:, k]
        ins = (p[:, k] >= lo) & (p[:, k] <= hi)
        ta, tb = np.where(par, np.where(ins, -np.inf, np.inf), ta), np.where(par, np.inf, tb)
        t0, t1 = np.maximum(t0, np.minimum(ta, tb)), np.minimum(t1, np.maximum(ta, tb))
    return bool((t0 <= t1).any())


def _shape_hit(polys, b, filled):
    if any(_polyline_hit(v, b) for v in polys):
        return True
    c = ((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2)
    return filled and any(len(v) > 2 and MplPath(v).contains_point(c) for v in polys)


def _points_hit(xy, b, rad):
    g = _grow(b, rad)
    return bool(len(xy) and ((xy[:, 0] > g.x0) & (xy[:, 0] < g.x1) & (xy[:, 1] > g.y0) & (xy[:, 1] < g.y1)).any())


def _marks(fig, px):
    """Yield (name, artist, kind, bbox, test) for every drawn data mark; test(bbox) -> True on contact."""
    arrows = [t.arrow_patch for t in fig.findobj(Text) if getattr(t, "arrow_patch", None) is not None]
    for i, ax in enumerate(fig.axes):
        for ln in ax.lines:
            if not ln.get_visible():
                continue
            v = np.asarray(_disp(ln).vertices, float)
            rad = ln.get_markersize() * px / 2 if ln.get_marker() not in (None, "None", "", " ") else 0.0
            drawn = ln.get_linestyle() not in ("None", "", " ")
            half = ln.get_linewidth() * px / 2

            def test(b, v=v, rad=rad, drawn=drawn, half=half):
                return (rad > 0 and _points_hit(v, b, rad)) or (drawn and _polyline_hit(v, _grow(b, half)))
            yield "line " + repr(ln.get_label()), ln, "line", None, test
        for p in list(ax.patches) + [a for a in arrows if a.axes is ax or (a.axes is None and i == 0)]:
            if not p.get_visible():
                continue
            path = _disp(p)
            arrow = isinstance(p, FancyArrowPatch)
            polys = _polys(path, closed=not arrow)
            yield ("arrow " if arrow else "patch ") + repr(p.get_label() or p.get_gid() or ""), p, \
                "arrow" if arrow else "patch", path.get_extents(), (lambda b, polys=polys, f=not arrow: _shape_hit(polys, b, f))
        for c in ax.collections:
            if not c.get_visible() or type(c).__name__ in ("QuadMesh", "PolyQuadMesh"):
                continue
            if isinstance(c, PathCollection):
                xy = np.asarray(c.get_offset_transform().transform(c.get_offsets()), float)
                rad = float(np.sqrt(np.max(c.get_sizes()))) * px / 2 if len(c.get_sizes()) else 0.0
                yield "points " + repr(c.get_label()), c, "points", None, (lambda b, xy=xy, rad=rad: _points_hit(xy, b, rad))
            elif isinstance(c, (PolyCollection, LineCollection)):
                fill = isinstance(c, PolyCollection)
                polys = [v for p in c.get_paths() for v in _polys(_disp(c, p), closed=fill)]
                yield ("band " if fill else "lines ") + repr(c.get_label()), c, "area" if fill else "line", None, \
                    (lambda b, polys=polys, fill=fill: _shape_hit(polys, b, fill))


def check(fig, gap_pt=1.5, edge_pt=2.0, min_font_pt=6.0, diagram=False):
    """Return a list of failure messages (empty list = clean)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    px = fig.dpi / 72.0
    gap, edge = gap_pt * px, edge_pt * px
    fails = []
    legends = [lg for lg in fig.findobj(Legend) if lg.get_visible()]
    in_legend = {id(t) for lg in legends for t in lg.findobj(Text)}
    tick_ids, blocks = set(), []
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            tol = 1e-9 * max(1.0, abs(hi - lo))
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                for lab in (tick.label1, tick.label2):
                    tick_ids.add(id(lab))
                    if ax.axison and axis.get_visible() and lab.get_visible() and lab.get_text().strip() \
                            and lo - tol <= tick.get_loc() <= hi + tol:
                        blocks.append(("tick label " + repr(lab.get_text()), lab.get_window_extent(r), lab))
    for t in fig.findobj(Text):
        if id(t) in tick_ids or id(t) in in_legend or not t.get_visible() or not t.get_text().strip():
            continue
        blocks.append(("text " + repr(t.get_text()[:30]), Text.get_window_extent(t, r), t))  # text only, not an annotation arrow
    for t in [b[2] for b in blocks] + [t for lg in legends for t in lg.get_texts()]:
        if t.get_fontsize() < min_font_pt:
            fails.append(f"font below {min_font_pt} pt: {t.get_text()[:30]!r} ({t.get_fontsize():.1f} pt)")
    blocks += [("legend", lg.get_window_extent(r), lg) for lg in legends]

    inner = _grow(fig.bbox, -edge)
    for name, b, _ in blocks:
        if not _inside(b, inner):
            fails.append(f"clipped or touching the image edge: {name}")
    for (n1, b1, _), (n2, b2, _) in combinations(blocks, 2):
        if _hit(_grow(b1, gap), b2):
            fails.append(f"overlap: {n1} <-> {n2}")

    marks = list(_marks(fig, px))
    for name, b, art in blocks:
        for mname, mart, kind, mbox, test in marks:
            if mart.get_gid() == "ignore" or getattr(art, "arrow_patch", None) is mart:
                continue
            if kind == "patch" and _inside(b, mbox):
                continue  # a label fully inside its own box or bar is intended
            if test(_grow(b, gap)):
                fails.append(f"overlap: {name} <-> {mname}")
    for ax in fig.axes:
        if not ax.axison:
            continue
        for side, sp in ax.spines.items():
            if sp.get_visible():
                polys = _polys(_disp(sp), closed=False)
                fails += [f"overlap: {name} <-> {side} axis line" for name, b, _ in blocks if _shape_hit(polys, b, False)]
    for a1, a2 in combinations(fig.axes, 2):
        e1, e2 = a1.get_window_extent(r), a2.get_window_extent(r)
        if _inside(e1, e2) or _inside(e2, e1):
            continue  # twin or inset axes: inspect these by eye
        if _hit(a1.get_tightbbox(r), a2.get_tightbbox(r)):
            fails.append("overlap: two axes (with their labels) collide")
    if diagram:
        boxes = [(n, bb, a) for n, a, k, bb, _ in marks if k == "patch" and a.get_gid() != "band"]
        for (n1, b1, _), (n2, b2, _) in combinations(boxes, 2):
            if _hit(_grow(b1, gap), b2) and not (_inside(b1, b2) or _inside(b2, b1)):
                fails.append(f"overlap: box {n1} <-> box {n2}")
        for n, a, k, _, test in marks:
            if k == "arrow":
                fails += [f"arrow crosses box {bn}" for bn, bb, _ in boxes
                          if bb.width > 6 * gap and bb.height > 6 * gap and test(_grow(bb, -3 * gap))]
    return sorted(set(fails))


def save_checked(fig, path, width_px, dpi, **kw):
    """Check, save at a fixed pixel width, then confirm the file. Raises SystemExit listing every failure."""
    if abs(fig.get_figwidth() * dpi - width_px) > 1:
        raise SystemExit(f"{path}: figure is {fig.get_figwidth():.3f} in wide; needs {width_px / dpi:.3f} in for {width_px} px at {dpi} dpi")
    fails = check(fig, **kw)
    if fails:
        raise SystemExit(f"{path}: NOT SAVED, {len(fails)} problem(s)\n  " + "\n  ".join(fails))
    fig.savefig(path, dpi=dpi)  # never bbox_inches="tight": it changes the pixel size
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    im = np.asarray(Image.open(path).convert("RGB"))
    ring = max(2, int(dpi / 72))
    bg = im[0, 0]
    border = np.concatenate([im[:ring].reshape(-1, 3), im[-ring:].reshape(-1, 3), im[:, :ring].reshape(-1, 3), im[:, -ring:].reshape(-1, 3)])
    if im.shape[1] != width_px or (border != bg).any():
        raise SystemExit(f"{path}: saved file fails ({im.shape[1]} px wide; ink at the border: {bool((border != bg).any())})")
    print(f"{path}: clean, {im.shape[1]} x {im.shape[0]} px at {dpi} dpi")
