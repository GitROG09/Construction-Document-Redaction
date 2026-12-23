"""
Logo detection algorithms: vector clustering, raster consensus, colour pixel scan, and text wordmarks.
"""

from __future__ import annotations

from collections import defaultdict
import re
from typing import List, Tuple, Set, Optional, Dict, Any

import fitz

from ..core import config
from ..core.glossary import protected
from ..core.geometry import (
    aspect_ok,
    in_edge_band,
    words_inside,
    _qrect,
    _text_runs,
    merge,
    cluster,
    is_titleblock_vocab,
    looks_like_data,
)
from .fields import _LEARNED_ORGS, get_learned_orgs, restore_learned_orgs
from .hidden import clear_solid_cache
from .raster_evaluator import RasterImageEvaluator

_CONSENSUS: Optional[Set[Tuple[float, float, float, float]]] = None
_TEXT_MARKS: Optional[Set[Tuple[Tuple[float, float, float, float], str]]] = None
_RASTER_CONSENSUS: Optional[Set[Tuple[float, float, float, float]]] = None
_RASTER_TALLY: Optional[Dict[Tuple[float, float, float, float], int]] = None


def get_learned_snapshot() -> Tuple[Any, Any, Any, Any, Set[str]]:
    return (_CONSENSUS, _TEXT_MARKS, _RASTER_CONSENSUS, _RASTER_TALLY, get_learned_orgs())


def restore_learned(snapshot: Tuple[Any, Any, Any, Any, Set[str]]) -> None:
    global _CONSENSUS, _TEXT_MARKS, _RASTER_CONSENSUS, _RASTER_TALLY
    _CONSENSUS, _TEXT_MARKS, _RASTER_CONSENSUS, _RASTER_TALLY, orgs = snapshot
    restore_learned_orgs(orgs)


def reset_learned() -> None:
    """Logo / wordmark learning is per document; never carry it to the next."""
    global _CONSENSUS, _TEXT_MARKS, _RASTER_CONSENSUS, _RASTER_TALLY
    _CONSENSUS = None
    _TEXT_MARKS = None
    _RASTER_CONSENSUS = None
    _RASTER_TALLY = None
    _LEARNED_ORGS.clear()
    clear_solid_cache()


def _raster_candidates(page) -> List["fitz.Rect"]:
    """Embedded images that could be a logo: right size, compact, in title block, text-free, isolated."""
    a = page.rect.get_area()
    lo, hi = a * config.LOGO_MIN_AREA_PCT / 100.0, a * config.LOGO_MAX_AREA_PCT / 100.0
    words = [fitz.Rect(w[:4]) for w in page.get_text("words")]
    rects: List["fitz.Rect"] = []
    for img in page.get_images(full=True):
        try:
            if img[2] < 10 or img[3] < 10:
                continue
            rects.extend(fitz.Rect(r) for r in page.get_image_rects(img[0]))
        except Exception:
            continue
    out = []
    for i, r in enumerate(rects):
        if r.is_empty or not (lo <= r.get_area() <= hi) or not aspect_ok(r):
            continue
        grown = fitz.Rect(r.x0 - config.LOGO_TILE_GAP, r.y0 - config.LOGO_TILE_GAP,
                          r.x1 + config.LOGO_TILE_GAP, r.y1 + config.LOGO_TILE_GAP)
        if any(j != i and not (grown & o).is_empty for j, o in enumerate(rects)):
            continue
        small = r.get_area() <= a * config.LOGO_IMAGE_ALWAYS_UNDER_PCT / 100.0
        inset_x = min(8.0, r.width * 0.10)
        inset_y = min(8.0, r.height * 0.10)
        inner_r = fitz.Rect(r.x0 + inset_x, r.y0 + inset_y,
                            r.x1 - inset_x, r.y1 - inset_y)
        words_cnt = words_inside(inner_r, words) if not inner_r.is_empty else 0
        if (in_edge_band(r, page) or small) and words_cnt <= config.LOGO_MAX_WORDS_INSIDE:
            out.append(r)
    return out


def learn_raster_logos(doc) -> Set[Tuple[float, float, float, float]]:
    """Keep only raster marks that recur at the same spot on enough pages."""
    global _RASTER_CONSENSUS, _RASTER_TALLY
    if _RASTER_CONSENSUS is not None:
        return _RASTER_CONSENSUS
    n = doc.page_count
    tally: Dict[tuple, int] = defaultdict(int)
    if config.RASTER_EVAL_ENABLED:
        for pno, page in enumerate(doc, 1):
            for cand in RasterImageEvaluator.collect_raw_images(page, pno):
                if cand.is_isolated and cand.area_pct <= config.LOGO_MAX_AREA_PCT and aspect_ok(cand.rect):
                    tally[cand.qrect] += 1
    else:
        for page in doc:
            for r in _raster_candidates(page):
                tally[_qrect(r, page)] += 1
    _RASTER_TALLY = dict(tally)
    need = 1 if n == 1 else max(2, int(round(n * config.LOGO_RASTER_MIN_PAGE_FRACTION)))
    _RASTER_CONSENSUS = {k for k, c in tally.items() if c >= need}
    return _RASTER_CONSENSUS


def _raw_logo_candidates(page, stats, vector_only: bool = False) -> List["fitz.Rect"]:
    """Unfiltered candidates. Consensus filtering happens in find_logos()."""
    a = page.rect.get_area()
    lo, hi = a * config.LOGO_MIN_AREA_PCT / 100.0, a * config.LOGO_MAX_AREA_PCT / 100.0
    words = [fitz.Rect(w[:4]) for w in page.get_text("words")]

    def few_words(r):
        return words_inside(r, words) <= config.LOGO_MAX_WORDS_INSIDE

    out: List["fitz.Rect"] = []
    art = []
    for dr in page.get_drawings():
        r = fitz.Rect(dr["rect"])
        if r.is_empty:
            continue
        if r.width < 1.0:
            r = fitz.Rect(r.x0 - 1.0, r.y0, r.x1 + 1.0, r.y1)
        if r.height < 1.0:
            r = fitz.Rect(r.x0, r.y0 - 1.0, r.x1, r.y1 + 1.0)
        if max(r.width, r.height) < 3.0 or r.get_area() > hi:
            continue
        if not in_edge_band(r, page):
            continue
        if dr.get("fill") is not None or dr.get("color") is not None:
            art.append(r)

    for c in cluster(art, gap=30.0):
        if (lo <= c.get_area() <= hi and aspect_ok(c)
                and few_words(c) and in_edge_band(c, page)):
            out.append(c)
    return out


def learn_logos(doc) -> Set[Tuple[float, float, float, float]]:
    """Learn which vector clusters are true logos by cross-page consensus."""
    global _CONSENSUS
    if _CONSENSUS is not None:
        return _CONSENSUS

    n = doc.page_count
    step = max(1, n // config.LOGO_CONSENSUS_SAMPLE)
    sampled = list(range(0, n, step))[:config.LOGO_CONSENSUS_SAMPLE]
    tally: Dict[tuple, int] = defaultdict(int)
    dummy = defaultdict(int)

    for i in sampled:
        page = doc[i]
        for r in _raw_logo_candidates(page, dummy, vector_only=True):
            tally[_qrect(r, page)] += 1

    need = max(config.LOGO_MIN_PAGES_ABSOLUTE,
               int(len(sampled) * config.LOGO_MIN_PAGE_FRACTION))
    _CONSENSUS = {k for k, c in tally.items() if c >= need}
    return _CONSENSUS


def learn_text_marks(doc) -> Set[Tuple[Tuple[float, float, float, float], str]]:
    """Learn firm wordmarks rendered as TEXT rather than artwork."""
    global _TEXT_MARKS
    if _TEXT_MARKS is not None or not config.LOGO_TEXT_MARKS:
        return _TEXT_MARKS or set()

    tally: Dict[tuple, int] = defaultdict(int)
    text_occurrences: Dict[str, Set[Tuple[float, float, float, float]]] = defaultdict(set)
    text_page_counts: Dict[str, Set[int]] = defaultdict(set)
    n = doc.page_count
    for i in range(n):
        page = doc[i]
        for txt, r in _text_runs(page):
            if not in_edge_band(r, page):
                continue
            compact = txt.replace(" ", "")
            if not (config.LOGO_TEXT_MIN_CHARS <= len(compact) <= config.LOGO_TEXT_MAX_CHARS):
                continue
            if is_titleblock_vocab(txt) or looks_like_data(txt):
                continue
            if protected(txt) or txt.strip().endswith(":"):
                continue
            qr = _qrect(r, page)
            norm_t = txt.upper()
            tally[(qr, norm_t)] += 1
            text_occurrences[norm_t].add(qr)
            text_page_counts[norm_t].add(i)

    need = max(2, int(n * config.LOGO_TEXT_MIN_FRACTION))
    loose_need = max(2, int(n * 0.30))
    marks = {k for k, c in tally.items() if c >= need}
    for norm_t, pages in text_page_counts.items():
        if len(pages) >= loose_need:
            for qr in text_occurrences[norm_t]:
                marks.add((qr, norm_t))

    _TEXT_MARKS = marks
    return _TEXT_MARKS


def find_text_marks(page, stats) -> List["fitz.Rect"]:
    """Return boxes for learned wordmarks that appear on this page."""
    if not config.LOGO_TEXT_MARKS or not _TEXT_MARKS:
        return []
    out = []
    for txt, r in _text_runs(page):
        if (_qrect(r, page), txt.upper()) in _TEXT_MARKS:
            out.append(fitz.Rect(r.x0 - config.BOX_PAD, r.y0 - config.BOX_PAD,
                                 r.x1 + config.BOX_PAD, r.y1 + config.BOX_PAD))
            stats["logo_textmark"] += 1
    return out


def find_colour_logos(page, stats) -> List["fitz.Rect"]:
    """Detect COLOURED artwork by rendering page and analysing pixels."""
    if not config.LOGO_COLOUR:
        return []

    try:
        pm = page.get_pixmap(dpi=config.LOGO_SCAN_DPI)
    except Exception:
        return []
    w, h = pm.width, pm.height
    if w < 4 or h < 4:
        return []

    blk = config.LOGO_SCAN_BLOCK
    thr = int(config.LOGO_COLOUR_SATURATION * 255)
    samples, stride, channels = pm.samples, pm.stride, pm.n
    cells = set()
    for by in range(0, h, blk):
        for bx in range(0, w, blk):
            hit = False
            for y in range(by, min(by + blk, h), 2):
                for x in range(bx, min(bx + blk, w), 2):
                    offset = y * stride + x * channels
                    red, green, blue = samples[offset:offset + 3]
                    if max(red, green, blue) - min(red, green, blue) > thr:
                        hit = True
                        break
                if hit:
                    break
            if hit:
                cells.add((bx // blk, by // blk))
    if not cells:
        return []

    seen, comps = set(), []
    for c in cells:
        if c in seen:
            continue
        stack, comp = [c], []
        seen.add(c)
        while stack:
            cx, cy = stack.pop()
            comp.append((cx, cy))
            m = config.LOGO_COLOUR_MERGE_BLOCKS
            for dx in range(-m, m + 1):
                for dy in range(-m, m + 1):
                    nb = (cx + dx, cy + dy)
                    if nb in cells and nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
        comps.append(comp)

    a = page.rect.get_area()
    lo = a * config.LOGO_COLOUR_MIN_AREA_PCT / 100.0
    hi = a * config.LOGO_COLOUR_MAX_AREA_PCT / 100.0
    sx, sy = page.rect.width / w, page.rect.height / h

    words = [fitz.Rect(wd[:4]) for wd in page.get_text("words")]
    large_images = []
    for image in page.get_images(full=True):
        try:
            large_images.extend(
                rect for rect in map(fitz.Rect, page.get_image_rects(image[0]))
                if rect.get_area() > a * 0.02)
        except Exception:
            continue
    out = []
    for comp in comps:
        xs = [c[0] for c in comp]
        ys = [c[1] for c in comp]
        r = fitz.Rect((min(xs) * blk) * sx, (min(ys) * blk) * sy,
                      ((max(xs) + 1) * blk) * sx, ((max(ys) + 1) * blk) * sy)
        r = fitz.Rect(r.x0 - config.LOGO_COLOUR_PAD, r.y0 - config.LOGO_COLOUR_PAD,
                      r.x1 + config.LOGO_COLOUR_PAD, r.y1 + config.LOGO_COLOUR_PAD)
        if page.rotation:
            r = r * page.derotation_matrix
        r = r & fitz.Rect(page.mediabox)
        if r.is_empty or not (lo <= r.get_area() <= hi):
            continue
        if any((r & image).get_area() / max(r.get_area(), 1.0) >= 0.5
               for image in large_images):
            continue
        if not aspect_ok(r):
            continue
        if words_inside(r, words) > config.LOGO_MAX_WORDS_INSIDE:
            continue
        out.append(r)
        stats["logo_colour"] += 1
    return out


def find_project_logo_slots(page: "fitz.Page") -> List[fitz.Rect]:
    """Find the client/project branding compartment next to PROJECT labels in the title block."""
    slots = []
    for r in page.search_for("PROJECT"):
        rot = page.rotation % 360
        if rot == 270:
            if 1000 <= r.x0 <= 1300 and 2850 <= r.y0 <= 3024:
                slots.append(fitz.Rect(1020, 2750, 1185, 2980))
        elif rot == 0:
            if r.x0 >= 2800 and 900 <= r.y0 <= 1050:
                slots.append(fitz.Rect(2780, 850, 2980, 968))
    return slots


def find_logos(page, stats) -> List["fitz.Rect"]:
    """Locate organisation logos via raster, vector, colour, and wordmark detection."""
    if not config.LOGO_AUTO:
        return []

    out: List["fitz.Rect"] = []
    for ps in find_project_logo_slots(page):
        out.append(ps)
        stats["logo_brand"] = stats.get("logo_brand", 0) + 1
    consensus = _CONSENSUS or set()

    for r in _raw_logo_candidates(page, stats, vector_only=True):
        if _qrect(r, page) in consensus:
            out.append(r)
            stats["logo_vector"] += 1

    if config.RASTER_EVAL_ENABLED:
        tally = _RASTER_TALLY or {}
        tot_pages = getattr(page.parent, "page_count", 1)
        for cand in RasterImageEvaluator.collect_raw_images(page, page.number + 1):
            hits = tally.get(cand.qrect, 1)
            RasterImageEvaluator.score_candidate(cand, tot_pages, hits)
            if cand.confidence_score >= config.RASTER_CONFIDENCE_AUTO_REDACT:
                out.append(cand.rect)
                stats["logo_raster"] += 1
    else:
        rc = _RASTER_CONSENSUS or set()
        for r in _raster_candidates(page):
            if (_qrect(r, page) in rc or
                    r.get_area() <= page.mediabox.get_area() *
                    config.LOGO_IMAGE_ALWAYS_UNDER_PCT / 100.0):
                out.append(r)
                stats["logo_raster"] += 1

    out.extend(find_colour_logos(page, stats))

    if config.LOGO_TEXT_MARKS_AUTO:
        out.extend(find_text_marks(page, stats))

    # Explicit brand logo / wordmark detection (Perkins & Will, Harwood District, JJA, etc.)
    brand_rx = re.compile(
        r"\b(?:Perkins\s*(?:&|\+|and)?\s*Will|Harwood(?:\s+District)?|JJA(?:\s*,\s*Inc\.?)?)\b",
        re.IGNORECASE
    )
    for block in page.get_text("blocks"):
        txt = re.sub(r"\s+", " ", block[4]).strip()
        if brand_rx.search(txt):
            r = fitz.Rect(block[:4])
            # Check for graphic mark / icon directly above or adjacent to the brand text (e.g. Harwood cow logo)
            for img in page.get_images(full=True):
                try:
                    for img_r in page.get_image_rects(img[0]):
                        ir = fitz.Rect(img_r)
                        if not ir.is_empty and in_edge_band(ir, page):
                            # Image directly above or touching the brand text
                            if (ir & r).get_area() > 0 or (0 <= (r.y0 - ir.y1) <= 60.0 and abs(r.x0 - ir.x0) <= 80.0):
                                r |= ir
                except Exception:
                    continue
            out.append(fitz.Rect(r.x0 - config.BOX_PAD, r.y0 - config.BOX_PAD,
                                 r.x1 + config.BOX_PAD, r.y1 + config.BOX_PAD))
            stats["logo_brand"] += 1

    w, h = page.mediabox.width, page.mediabox.height
    for fx0, fy0, fx1, fy1 in config.LOGO_REGIONS:
        out.append(fitz.Rect(fx0 * w, fy0 * h, fx1 * w, fy1 * h))
        stats["logo_manual"] += 1

    return merge(out, iou=0.3)

