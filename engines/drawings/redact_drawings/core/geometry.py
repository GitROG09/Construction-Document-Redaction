"""
Spatial clustering, bounding-box geometry, and margin helpers.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import List, Tuple, Sequence, Dict

import fitz

from . import config


def merge(boxes: Sequence["fitz.Rect"], iou: float = 0.6) -> List["fitz.Rect"]:
    """Merge overlapping bounding boxes."""
    out: List["fitz.Rect"] = []
    for b in sorted(boxes, key=lambda r: (round(r.y0, 1), r.x0)):
        hit = False
        for i, m in enumerate(out):
            inter = fitz.Rect(m) & b
            if inter.is_empty:
                continue
            small = min(m.get_area(), b.get_area()) or 1
            if inter.get_area() / small >= iou:
                out[i] = m | b
                hit = True
                break
        if not hit:
            out.append(fitz.Rect(b))
    return out


def vis_to_unrot(r: fitz.Rect, p: fitz.Page) -> fitz.Rect:
    """Accurately map visual/pixmap bounding rect to unrotated PDF page mediabox coordinates."""
    try:
        inv = ~p.rotation_matrix
        return r * inv
    except Exception:
        pass
    rot = p.rotation % 360
    mb = p.mediabox
    if rot == 0:
        return fitz.Rect(r)
    elif rot == 90:
        return fitz.Rect(r.y0, mb.height - r.x1, r.y1, mb.height - r.x0)
    elif rot == 180:
        return fitz.Rect(mb.width - r.x1, mb.height - r.y1, mb.width - r.x0, mb.height - r.y0)
    elif rot == 270:
        return fitz.Rect(mb.width - r.y1, r.x0, mb.width - r.y0, r.x1)
    return fitz.Rect(r)


class ExistingRedactionsIndex:
    """Fast spatial index for querying whether regions are already covered by pre-existing redactions."""

    def __init__(self, boxes: Sequence["fitz.Rect"]):
        self.boxes = boxes
        if not boxes:
            self.empty = True
            return
        self.empty = False
        self.total_bounds = fitz.Rect(boxes[0])
        for b in boxes[1:]:
            self.total_bounds |= b
        self.cell_size = 120.0
        self.grid: Dict[Tuple[int, int], List["fitz.Rect"]] = {}
        for b in boxes:
            x0 = int(b.x0 // self.cell_size)
            x1 = int(b.x1 // self.cell_size)
            y0 = int(b.y0 // self.cell_size)
            y1 = int(b.y1 // self.cell_size)
            for x in range(x0, x1 + 1):
                for y in range(y0, y1 + 1):
                    self.grid.setdefault((x, y), []).append(b)

    def is_redacted(self, rect: "fitz.Rect", threshold: float = 0.50) -> bool:
        if self.empty or rect.is_empty:
            return False
        if (rect & self.total_bounds).is_empty:
            return False
        cx = (rect.x0 + rect.x1) / 2.0
        cy = (rect.y0 + rect.y1) / 2.0
        area = max(rect.get_area(), 1e-3)
        cell = (int(cx // self.cell_size), int(cy // self.cell_size))
        candidates = self.grid.get(cell, [])
        covered_area = 0.0
        is_token = rect.width <= 75.0 and rect.height <= 25.0
        for eb in candidates:
            # If small single word token, check if center is covered by existing black box
            if is_token and eb.x0 <= cx <= eb.x1 and eb.y0 <= cy <= eb.y1:
                return True
            inter = rect & eb
            if not inter.is_empty:
                inter_area = inter.get_area()
                if (inter_area / area) >= threshold:
                    return True
                covered_area += inter_area
                if (covered_area / area) >= threshold:
                    return True
        return False


def get_page_mediabox(page) -> "fitz.Rect":
    """Return the unrotated page boundary rect matching get_text() and get_drawings() coordinates."""
    return fitz.Rect(page.mediabox)


def get_page_drawings(page) -> list:
    """Get all drawing paths on page once and cache them."""
    if hasattr(page, "_cached_drawings"):
        return page._cached_drawings
    try:
        drawings = page.get_drawings()
    except Exception:
        drawings = []
    try:
        page._cached_drawings = drawings
    except Exception:
        pass
    return drawings


def get_existing_redactions(page) -> List["fitz.Rect"]:
    """
    Detect all existing redaction boxes (solid black fills/rects and redaction annotations) on page.
    Caches result on page._cached_existing_redactions for instant repeated lookups.
    """
    if hasattr(page, "_cached_existing_redactions"):
        return page._cached_existing_redactions

    boxes: List["fitz.Rect"] = []
    try:
        if page.annots():
            for annot in page.annots():
                boxes.append(fitz.Rect(annot.rect))
    except Exception:
        pass

    try:
        for dr in get_page_drawings(page):
            fill = dr.get("fill")
            if fill is not None and all(c < 0.08 for c in fill):
                items = dr.get("items", [])
                if any(it[0] == "re" for it in items):
                    boxes.append(fitz.Rect(dr["rect"]))
                elif len(items) <= 5 and not any(it[0] in ("c", "v", "y") for it in items):
                    r = fitz.Rect(dr["rect"])
                    if r.width >= 15.0 and r.height >= 7.0:
                        boxes.append(r)
    except Exception:
        pass

    merged = merge(boxes, iou=0.1)
    try:
        page._cached_existing_redactions = merged
        page._cached_existing_redactions_index = ExistingRedactionsIndex(merged)
    except Exception:
        pass
    return merged


def get_existing_redactions_index(page) -> ExistingRedactionsIndex:
    """Return fast spatial index of existing redactions on page."""
    if not hasattr(page, "_cached_existing_redactions_index"):
        get_existing_redactions(page)
    return getattr(page, "_cached_existing_redactions_index", ExistingRedactionsIndex([]))


def is_already_redacted(rect: "fitz.Rect", existing_boxes: Any, threshold: float = 0.50) -> bool:
    """True if rect is significantly covered by any existing redaction box or its center is inside."""
    if not existing_boxes or rect.is_empty:
        return False

    if isinstance(existing_boxes, ExistingRedactionsIndex):
        return existing_boxes.is_redacted(rect, threshold)

    if len(existing_boxes) > 12:
        return ExistingRedactionsIndex(existing_boxes).is_redacted(rect, threshold)

    cx = (rect.x0 + rect.x1) / 2.0
    cy = (rect.y0 + rect.y1) / 2.0
    area = max(rect.get_area(), 1e-3)

    for eb in existing_boxes:
        if eb.x0 <= cx <= eb.x1 and eb.y0 <= cy <= eb.y1:
            return True
        inter = rect & eb
        if not inter.is_empty and (inter.get_area() / area) >= threshold:
            return True
    return False


def get_page_image_rects(page) -> List[Tuple[int, "fitz.Rect", int, int]]:
    """Get all candidate logo/stamp image rects on page once and cache them. Returns [(xref, rect, px_w, px_h), ...]."""
    if hasattr(page, "_cached_image_rects"):
        return page._cached_image_rects

    out: List[Tuple[int, "fitz.Rect", int, int]] = []
    try:
        for img in page.get_images(full=True):
            xref, w, h = img[0], img[2], img[3]
            # Stamp and brand marks are compact images (ignore CAD pattern slivers and large sheet raster scans)
            if w < 24 or h < 24 or w > 850 or h > 850:
                continue
            for r in page.get_image_rects(xref):
                rect = fitz.Rect(r)
                if not rect.is_empty:
                    out.append((xref, rect, w, h))
    except Exception:
        pass

    try:
        page._cached_image_rects = out
    except Exception:
        pass
    return out


def cluster(rects: List["fitz.Rect"], gap: float = 6.0) -> List["fitz.Rect"]:
    """
    Merge touching/near-touching rectangles into connected components.
    Uses a spatial grid + union-find for O(N) performance on dense CAD sheets.
    """
    n = len(rects)
    if n == 0:
        return []
    if n > config.MAX_ART_RECTS:
        rects = sorted(rects, key=lambda r: -r.get_area())[:config.MAX_ART_RECTS]
        n = len(rects)

    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        a, b = find(i), find(j)
        if a != b:
            parent[b] = a

    cell = max(gap * 4, 24.0)
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for i, r in enumerate(rects):
        for cx in range(int(r.x0 // cell), int(r.x1 // cell) + 1):
            for cy in range(int(r.y0 // cell), int(r.y1 // cell) + 1):
                grid[(cx, cy)].append(i)

    for bucket in grid.values():
        for a in range(len(bucket)):
            ra = rects[bucket[a]]
            ga = fitz.Rect(ra.x0 - gap, ra.y0 - gap, ra.x1 + gap, ra.y1 + gap)
            for b in range(a + 1, len(bucket)):
                if not (ga & rects[bucket[b]]).is_empty:
                    union(bucket[a], bucket[b])

    groups: Dict[int, "fitz.Rect"] = {}
    for i, r in enumerate(rects):
        k = find(i)
        groups[k] = (groups[k] | r) if k in groups else fitz.Rect(r)
    return list(groups.values())


def in_edge_band(r: "fitz.Rect", page) -> bool:
    """True if the rect lies in the outer margin (title-block zone)."""
    w, h = page.mediabox.width, page.mediabox.height
    b = config.LOGO_EDGE_BAND
    return (r.x1 <= w * b or r.x0 >= w * (1 - b) or
            r.y1 <= h * b or r.y0 >= h * (1 - b))


def aspect_ok(r: "fitz.Rect") -> bool:
    """True if rectangle is compact enough to be a brand mark rather than a border rule."""
    w = max(r.width, 1e-6)
    h = max(r.height, 1e-6)
    return max(w / h, h / w) <= config.LOGO_MAX_ASPECT


def words_inside(r: "fitz.Rect", words: Sequence["fitz.Rect"]) -> int:
    """Count words whose centre falls inside the rectangle."""
    n = 0
    for w in words:
        cx = (w.x0 + w.x1) / 2.0
        cy = (w.y0 + w.y1) / 2.0
        if r.x0 <= cx <= r.x1 and r.y0 <= cy <= r.y1:
            n += 1
    return n


def _qrect(r: "fitz.Rect", page, nd: int = 2) -> Tuple[float, float, float, float]:
    """Quantise a rect to page fractions so the same mark matches across pages."""
    w, h = page.mediabox.width, page.mediabox.height
    return (round(r.x0 / w, nd), round(r.y0 / h, nd),
            round(r.x1 / w, nd), round(r.y1 / h, nd))


def _text_runs(page) -> List[Tuple[str, "fitz.Rect"]]:
    """Group words into runs by (block, line). Returns [(text, rect), ...]."""
    runs = defaultdict(list)
    for x0, y0, x1, y1, w, b, l, n in page.get_text("words"):
        runs[(b, l)].append((n, w, fitz.Rect(x0, y0, x1, y1)))
    out = []
    for _key, ws in runs.items():
        ws.sort()
        r = fitz.Rect(ws[0][2])
        for _n, _w, rr in ws[1:]:
            r |= rr
        out.append((" ".join(w for _n, w, _r in ws), r))
    return out


def is_titleblock_vocab(txt: str) -> bool:
    """True if all words belong to common architectural drawing title-block vocabulary."""
    toks = re.findall(r"[A-Za-z]{2,}", txt)
    return bool(toks) and all(t.lower() in config.TITLEBLOCK_VOCAB for t in toks)


def looks_like_data(txt: str) -> bool:
    """Dates, dimensions, pure numbers and sheet references are data, not brand marks."""
    t = txt.strip()
    if not t:
        return True
    if re.fullmatch(r"[\d\s'\"/:.,\-x%()]+", t):        # dimensions / numerics
        return True
    if re.search(r"\d{4}", t):                          # years, ZIPs, phones
        return True
    if re.fullmatch(r"[A-Z]{1,3}\d{2,}[\w.\-]*", t):    # sheet refs e.g. AV110
        return True
    return False

