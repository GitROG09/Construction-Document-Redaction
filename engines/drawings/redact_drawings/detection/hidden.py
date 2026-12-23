"""
Hidden-content engine: detects and strips text covered by masks, off-page, or invisible.
"""

from __future__ import annotations

from typing import List, Tuple, Optional, Dict

import fitz

from ..core import config
from ..core.models import HiddenPlan
from ..core.glossary import norm, protected


def _finite(rect: "fitz.Rect") -> "fitz.Rect":
    """Clamp infinite / NaN rects so grids never overflow."""
    big = 1.0e6
    vals = [min(max(v, -big), big) if v == v else 0.0
            for v in (rect.x0, rect.y0, rect.x1, rect.y1)]
    return fitz.Rect(*vals)


def _index_rects(rects):
    """Uniform grid over rectangles -> (cell_size, grid, broad_indices)."""
    cell_size = 128.0
    grid: Dict[Tuple[int, int], List[int]] = {}
    broad: List[int] = []
    for index, rect in enumerate(rects):
        rect = _finite(rect)
        x0, y0 = int(rect.x0 // cell_size), int(rect.y0 // cell_size)
        x1, y1 = int(rect.x1 // cell_size), int(rect.y1 // cell_size)
        if (x1 - x0 + 1) * (y1 - y0 + 1) > 512:
            broad.append(index)
            continue
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                grid.setdefault((x, y), []).append(index)
    return cell_size, grid, broad


def _candidate_rect_indices(rect, cell_size, grid, broad):
    rect = _finite(rect)
    candidates = set(broad)
    for x in range(int(rect.x0 // cell_size), int(rect.x1 // cell_size) + 1):
        for y in range(int(rect.y0 // cell_size), int(rect.y1 // cell_size) + 1):
            candidates.update(grid.get((x, y), ()))
    return candidates


def _safe_chr(code) -> str:
    try:
        return chr(code)
    except (TypeError, ValueError, OverflowError):
        return "\ufffd"


def _is_space_code(code) -> bool:
    return isinstance(code, int) and _safe_chr(code).isspace()


def _union(a: "fitz.Rect", b: "fitz.Rect") -> "fitz.Rect":
    if a.is_empty:
        return fitz.Rect(b)
    return fitz.Rect(min(a.x0, b.x0), min(a.y0, b.y0),
                     max(a.x1, b.x1), max(a.y1, b.y1))


def _contiguous(run: "fitz.Rect", g: "fitz.Rect") -> bool:
    """True if glyph box g continues the run rather than starting somewhere else."""
    if run.is_empty:
        return True
    gap = 0.75 * max(g.width, g.height)
    grown = fitz.Rect(run.x0 - gap, run.y0 - gap, run.x1 + gap, run.y1 + gap)
    if not grown.intersects(g):
        return False
    horiz = abs(g.x0 - run.x1) <= abs(g.y0 - run.y1) + 1e-6 or g.width >= g.height * 0.2
    band = min(run.y1, g.y1) - max(run.y0, g.y0)
    band_x = min(run.x1, g.x1) - max(run.x0, g.x0)
    return (band >= 0.5 * min(run.height, g.height)) or (band_x >= 0.5 * min(run.width, g.width) and not horiz)


def _padded(rect: "fitz.Rect", pad: float = 0.25) -> "fitz.Rect":
    return fitz.Rect(rect.x0 - pad, rect.y0 - pad, rect.x1 + pad, rect.y1 + pad)


def _inset_box(g: "fitz.Rect") -> "fitz.Rect":
    """Deletion box for one hidden glyph."""
    dx = min(g.width * 0.08, 0.5)
    dy = g.height * 0.20
    r = fitz.Rect(g.x0 + dx, g.y0 + dy, g.x1 - dx, g.y1 - dy)
    return r if (r.width > 0.05 and r.height > 0.05) else fitz.Rect(g)


def _visible_rect(page) -> "fitz.Rect":
    """Visible page area in the same (unrotated) space as texttrace/drawings."""
    r = fitz.Rect(page.rect) * page.derotation_matrix
    r.normalize()
    return fitz.Rect(r.x0 - 1.0, r.y0 - 1.0, r.x1 + 1.0, r.y1 + 1.0)


def _fill_rgb(fill):
    if not fill:
        return None
    f = [float(v) for v in fill]
    if len(f) == 1:
        return (f[0], f[0], f[0])
    if len(f) == 4:
        c, m, y, k = f
        return ((1 - c) * (1 - k), (1 - m) * (1 - k), (1 - y) * (1 - k))
    return (f[0], f[1], f[2])


def _mask_class(rgb) -> Optional[str]:
    if rgb is None:
        return None
    if max(rgb) <= config.MASK_DARK_MAX:
        return "dark"
    if config.MASK_INCLUDE_WHITE and min(rgb) >= config.MASK_WHITE_MIN:
        return "white"
    return None


def _rect_items(items) -> List["fitz.Rect"]:
    out = []
    if not items:
        return out
    for item in items:
        kind = item[0]
        if kind == "re":
            out.append(fitz.Rect(item[1]).normalize())
        elif kind == "qu":
            q = item[1]
            if (abs(q.ul.y - q.ur.y) < 0.01 and abs(q.ul.x - q.ll.x) < 0.01
                    and abs(q.ll.y - q.lr.y) < 0.01 and abs(q.ur.x - q.lr.x) < 0.01):
                out.append(q.rect)
            else:
                return []
        else:
            return []
    return out


def _collect_covers(page) -> list:
    """Opaque, axis-aligned, filled rectangles in paint order."""
    try:
        drawings = page.get_drawings(extended=True)
    except TypeError:
        drawings = page.get_drawings()

    covers = []
    stack: list = []
    for d in drawings:
        level = d.get("level", 0)
        while stack and stack[-1][0] >= level:
            stack.pop()
        scissor, opaque = (stack[-1][1], stack[-1][2]) if stack else (None, True)
        kind = d.get("type")

        if kind == "clip":
            sc = d.get("scissor")
            sc = fitz.Rect(sc) if sc is not None else scissor
            if sc is not None and scissor is not None:
                sc = sc & scissor
            stack.append((level, sc, opaque))
            continue
        if kind == "group":
            ok = (d.get("opacity", 1.0) is None or d.get("opacity", 1.0) >= config.MASK_MIN_OPACITY)
            blend = str(d.get("blendmode") or "Normal").lower()
            ok = ok and blend in ("normal", "compatible")
            stack.append((level, scissor, opaque and ok))
            continue
        if kind not in ("f", "fs") or not opaque:
            continue

        alpha = d.get("fill_opacity")
        if alpha is not None and alpha < config.MASK_MIN_OPACITY:
            continue
        rgb = _fill_rgb(d.get("fill"))
        cls = _mask_class(rgb)
        seq = d.get("seqno")
        if cls is None or not isinstance(seq, int):
            continue
        for r in _rect_items(d.get("items", ())):
            if scissor is not None:
                r = r & scissor
            if r.is_empty or r.get_area() < config.MASK_MIN_AREA:
                continue
            covers.append((fitz.Rect(r), seq, cls, rgb))
    return covers


_IMAGE_SOLID_CACHE: Dict[Tuple[int, int], Optional[Tuple[float, float, float]]] = {}


def clear_solid_cache() -> None:
    _IMAGE_SOLID_CACHE.clear()


def _solid_image_rgb(doc, xref: int):
    """(0,0,0) / (1,1,1) if the image is a solid dark / white block, else None."""
    key = (id(doc), xref)
    if key in _IMAGE_SOLID_CACHE:
        return _IMAGE_SOLID_CACHE[key]
    result = None
    try:
        pix = fitz.Pixmap(doc, xref)
        if pix.alpha:
            raise ValueError("has alpha")
        if pix.colorspace is None or pix.colorspace.n != 3:
            pix = fitz.Pixmap(fitz.csRGB, pix)
        shrink = 0
        while (pix.width >> shrink) * (pix.height >> shrink) > 40000:
            shrink += 1
        if shrink:
            pix.shrink(shrink)
        data, n = pix.samples, pix.n
        total = dark = white = 0
        for i in range(0, len(data) - n + 1, n):
            r, g, b = data[i], data[i + 1], data[i + 2]
            total += 1
            if max(r, g, b) <= config.MASK_DARK_MAX * 255:
                dark += 1
            elif min(r, g, b) >= config.MASK_WHITE_MIN * 255:
                white += 1
        if total:
            if dark / total >= config.HIDDEN_IMAGE_SOLID_FRACTION:
                result = (0.0, 0.0, 0.0)
            elif config.MASK_INCLUDE_WHITE and white / total >= config.HIDDEN_IMAGE_SOLID_FRACTION:
                result = (1.0, 1.0, 1.0)
    except Exception:
        result = None
    _IMAGE_SOLID_CACHE[key] = result
    return result


def _image_covers(page) -> list:
    """Small solid dark/white images, with their paint-order index."""
    if not config.HIDDEN_IMAGE_COVERS:
        return []
    try:
        log = page.get_bboxlog()
        infos = page.get_image_info(xrefs=True)
    except Exception:
        return []
    page_area = page.rect.get_area()
    used = set()
    out = []
    for seq, (kind, rect) in enumerate(log):
        if kind != "fill-image":
            continue
        r = fitz.Rect(rect)
        if r.is_empty or r.get_area() > page_area * config.HIDDEN_IMAGE_MAX_PAGE_PCT / 100.0:
            continue
        match = None
        for i, info in enumerate(infos):
            if i in used:
                continue
            b = fitz.Rect(info["bbox"])
            if (abs(b.x0 - r.x0) < 1 and abs(b.y0 - r.y0) < 1
                    and abs(b.x1 - r.x1) < 1 and abs(b.y1 - r.y1) < 1):
                match = i
                break
        if match is None:
            continue
        used.add(match)
        info = infos[match]
        if info.get("has-mask") or not info.get("xref"):
            continue
        rgb = _solid_image_rgb(page.parent, info["xref"])
        cls = _mask_class(rgb)
        if cls:
            out.append((r, seq, cls, rgb))
    return out


def _cover_fraction(glyph, text_seq, covers, cell, grid, broad,
                    threshold: Optional[float] = None) -> float:
    """Share of the glyph box lying under opaque shapes painted after it."""
    area = glyph.get_area()
    if area <= 0:
        return 0.0
    cand = []
    for i in _candidate_rect_indices(glyph, cell, grid, broad):
        rect, seq = covers[i][0], covers[i][1]
        if seq > text_seq:
            inter = (glyph & rect).get_area()
            if inter > 0:
                cand.append((rect, inter))
    if not cand:
        return 0.0
    threshold = config.HIDDEN_COVER_FRACTION if threshold is None else threshold
    best = max(inter for _r, inter in cand) / area
    if best >= threshold or len(cand) == 1:
        return best
    if sum(inter for _r, inter in cand) / area < threshold:
        return best
    hit = 0
    for iy in range(6):
        y = glyph.y0 + (iy + 0.5) * glyph.height / 6
        for ix in range(6):
            x = glyph.x0 + (ix + 0.5) * glyph.width / 6
            if any(r.x0 <= x <= r.x1 and r.y0 <= y <= r.y1 for r, _i in cand[:60]):
                hit += 1
    return hit / 36.0


def analyze_hidden(page, invisible: Optional[bool] = None,
                   offpage: Optional[bool] = None,
                   collect_text: bool = False,
                   cover_fraction: Optional[float] = None) -> HiddenPlan:
    """Walk every glyph on the page and decide which are hidden."""
    plan = HiddenPlan()
    invisible = config.REMOVE_INVISIBLE_TEXT if invisible is None else invisible
    offpage = config.REMOVE_OFFPAGE_TEXT if offpage is None else offpage
    active = config.HIDDEN_CLEANUP
    frac = config.HIDDEN_COVER_FRACTION if cover_fraction is None else cover_fraction

    vis = _visible_rect(page)
    covers: list = []
    if active:
        plan.vector_covers = _collect_covers(page)
        covers = plan.vector_covers + _image_covers(page)
    cell, grid, broad = _index_rects([c[0] for c in covers]) if covers else (128.0, {}, [])

    for span in page.get_texttrace():
        seq = span.get("seqno")
        stype = span.get("type")
        d = span.get("dir") or (1.0, 0.0)
        angled = abs(d[0]) > 0.02 and abs(d[1]) > 0.02

        run = fitz.Rect()
        text_run: List[str] = []

        def flush():
            nonlocal run, text_run
            if not run.is_empty:
                plan.boxes.append(run)
                if collect_text and text_run:
                    plan.samples.append("".join(text_run))
            run = fitz.Rect()
            text_run = []

        for ch in span.get("chars", ()):
            if len(ch) < 4:
                continue
            code = ch[0]
            if _is_space_code(code):
                continue
            g = fitz.Rect(ch[3])
            if g.is_empty:
                continue
            plan.glyphs_all.append((code, g))
            if not active:
                continue

            reason = None
            if offpage and not g.intersects(vis):
                reason = "off"
            elif invisible and stype == 3:
                reason = "inv"
            elif (covers and isinstance(seq, int)
                  and _cover_fraction(g, seq, covers, cell, grid, broad, frac) >= frac):
                reason = "cover"

            if reason:
                if reason == "off":
                    plan.offpage_glyphs += 1
                elif reason == "inv":
                    plan.invisible_glyphs += 1
                else:
                    plan.cover_glyphs += 1
                box = _inset_box(g)
                if angled:
                    plan.boxes.append(box)
                    if collect_text:
                        plan.samples.append(_safe_chr(code))
                else:
                    if not _contiguous(run, box):
                        flush()
                    run = _union(run, box)
                    text_run.append(_safe_chr(code))
            else:
                flush()
        flush()

    # Consolidate off-page hidden boxes into at most 4 bounding quadrants (top, bottom, left, right).
    # This prevents MuPDF from choking on thousands of off-screen CAD coordinate/legend glyphs.
    if plan.boxes:
        onpage_boxes = []
        top = fitz.Rect()
        bottom = fitz.Rect()
        left = fitz.Rect()
        right = fitz.Rect()
        for b in plan.boxes:
            if b.y1 <= vis.y0:
                top.include_rect(b)
            elif b.y0 >= vis.y1:
                bottom.include_rect(b)
            elif b.x1 <= vis.x0:
                left.include_rect(b)
            elif b.x0 >= vis.x1:
                right.include_rect(b)
            else:
                onpage_boxes.append(b)
        offpage_quadrants = [r for r in (top, bottom, left, right) if not r.is_empty]
        plan.boxes = onpage_boxes + offpage_quadrants

    return plan


def plan_mask_sanitize(page, vector_covers: list) -> list:
    """Masks that are safe to wipe underneath."""
    if not (config.MASK_SANITIZE and vector_covers):
        return []
    cand = [c for c in vector_covers
            if min(c[0].width, c[0].height) >= config.MASK_SANITIZE_MIN_SIDE
            and c[0].get_area() >= config.MASK_SANITIZE_MIN_AREA]
    if not cand:
        return []
    cand.sort(key=lambda c: -c[0].get_area())
    cand = cand[:config.MASK_SANITIZE_MAX_PER_PAGE]

    log = page.get_bboxlog()
    rects = [fitz.Rect(r) for _k, r in log]
    cell, grid, broad = _index_rects(rects)
    cover_class = {c[1]: c[2] for c in vector_covers}

    out = []
    seen = set()
    for rect, seq, cls, rgb in cand:
        key = tuple(round(v, 2) for v in rect)
        if key in seen:
            continue
        seen.add(key)
        clean = True
        for idx in _candidate_rect_indices(rect, cell, grid, broad):
            if idx <= seq:
                continue
            kind = log[idx][0]
            if kind.startswith("clip") or kind.startswith("ignore"):
                continue
            other = rects[idx]
            if (rect & other).get_area() <= 0:
                continue
            if cover_class.get(idx) == cls:
                continue
            if kind == "stroke-path" and idx == seq + 1 and other.contains(rect):
                continue
            clean = False
            break
        if clean:
            out.append((rect, rgb))
    return out


def trace_term_boxes(page, pats, vis=None):
    """Approved terms inside text: invisible or fully off-page spans."""
    if not pats:
        return [], []
    vis = vis or _visible_rect(page)
    fills, deletes = [], []
    always = {norm(x) for x in config.ALWAYS_REDACT}
    for span in page.get_texttrace():
        chars = [c for c in span.get("chars", ()) if len(c) >= 4]
        if not chars:
            continue
        off = not fitz.Rect(span["bbox"]).intersects(vis)
        if span.get("type") != 3 and not off:
            continue
        s = "".join(_safe_chr(c[0]) for c in chars)
        for rx in pats:
            for m in rx.finditer(s):
                covered = s[m.start():m.end()]
                if protected(covered) and norm(covered) not in always:
                    continue
                r = fitz.Rect()
                pieces = []
                for c in chars[m.start():m.end()]:
                    if _is_space_code(c[0]):
                        continue
                    g = fitz.Rect(c[3])
                    if g.is_empty:
                        continue
                    if not _contiguous(r, g):
                        pieces.append(r)
                        r = fitz.Rect()
                    r = _union(r, g)
                pieces.append(r)
                for piece in pieces:
                    if piece.is_empty:
                        continue
                    (deletes if off else fills).append(
                        _inset_box(piece) if off else _padded(piece, config.BOX_PAD))
    return fills, deletes


def expand_edge_glyphs(boxes, glyphs, rounds: int = 2):
    """Black out any glyph overlapping a redaction box completely."""
    if not boxes or not glyphs:
        return []
    all_boxes = list(boxes)
    extra, done = [], set()
    for _ in range(rounds):
        cell, grid, broad = _index_rects(all_boxes)
        new = []
        for gi, (_code, g) in enumerate(glyphs):
            if gi in done:
                continue
            touched = contained = False
            for ci in _candidate_rect_indices(g, cell, grid, broad):
                b = all_boxes[ci]
                if (g & b).get_area() <= 0:
                    continue
                touched = True
                if b.contains(g):
                    contained = True
                    break
            if touched and not contained:
                done.add(gi)
                dx = min(g.width * 0.05, 0.3)
                dy = g.height * 0.05
                new.append(fitz.Rect(g.x0 + dx, g.y0 + dy, g.x1 - dx, g.y1 - dy))
        if not new:
            break
        extra.extend(new)
        all_boxes.extend(new)
    return extra

