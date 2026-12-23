"""
Confidence evaluation pipeline for raster images in PDF drawing sets.
Detects, inspects, scores, and classifies raster images (logos, maps, drawing scans).
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional

import fitz

from ..core import config
from ..core.models import Cand
from ..core.geometry import aspect_ok, in_edge_band, words_inside, _qrect, get_existing_redactions, is_already_redacted
from .image_ocr import ocr_image_region, extract_sensitive_from_ocr


@dataclass
class RasterImageCandidate:
    """Evaluated raster image candidate with multi-factor confidence scoring."""
    page_num: int                      # 1-indexed
    rect: "fitz.Rect"                  # page coordinates
    qrect: Tuple[float, float, float, float]  # normalized (x0, y0, x1, y1)
    xref: int
    width: int
    height: int
    area_pct: float                    # % of page area
    aspect_ratio: float
    recurrence_hits: int = 1
    total_pages: int = 1
    recurrence_rate: float = 1.0
    in_margin: bool = False
    is_corner: bool = False
    is_isolated: bool = True
    words_count: int = 0
    is_solid_mask: bool = False
    has_map_label: bool = False
    confidence_score: float = 0.0
    confidence_tier: str = "low"       # "high", "medium", "low"
    reasons: List[str] = field(default_factory=list)
    ocr_text: Optional[str] = None
    ocr_findings: List[Tuple[str, str, str]] = field(default_factory=list)

    @property
    def label(self) -> str:
        tag = "MAP_IMAGE" if self.has_map_label else "RASTER_LOGO"
        return f"{tag}: p{self.page_num} [{self.qrect[0]:.2f}, {self.qrect[1]:.2f}, {self.qrect[2]:.2f}, {self.qrect[3]:.2f}]"

    def to_cand(self) -> Cand:
        """Convert into a review Cand for candidates.csv."""
        category = "map_image" if self.has_map_label else "raster_logo"
        reason_str = "; ".join(self.reasons[:2])
        ocr_note = f", ocr='{self.ocr_text[:30]}'" if self.ocr_text else ""
        ctx = f"Conf: {self.confidence_score:.2f} ({reason_str}{ocr_note}) [{self.width}x{self.height}px, {self.area_pct:.2f}% page]"
        return Cand(
            text=self.label,
            cat=category,
            conf=self.confidence_tier,
            pages=[self.page_num],
            hits=self.recurrence_hits,
            ctx=ctx[:160]
        )


class RasterImageEvaluator:
    """Multi-factor evaluator that scores raster images to separate brand marks from drawing content."""

    @staticmethod
    def _is_corner(r: "fitz.Rect", page) -> bool:
        """True if rect is in a title-block corner (both X and Y in margin band)."""
        w, h = page.mediabox.width, page.mediabox.height
        b = config.LOGO_EDGE_BAND
        in_x = (r.x1 <= w * b or r.x0 >= w * (1 - b))
        in_y = (r.y1 <= h * b or r.y0 >= h * (1 - b))
        return in_x and in_y

    @classmethod
    def collect_raw_images(cls, page, pno: int) -> List[RasterImageCandidate]:
        """Extract all raw raster images on a page with basic geometric properties."""
        from ..core.geometry import get_page_image_rects
        page_area = max(page.rect.get_area(), 1.0)
        raw_rects = [
            (xref, r, w, h)
            for (xref, r, w, h) in get_page_image_rects(page)
            if w >= 10 and h >= 10 and r.width >= 4.0 and r.height >= 4.0
        ]
        if not raw_rects:
            return []

        words = [fitz.Rect(w[:4]) for w in page.get_text("words")]

        candidates: List[RasterImageCandidate] = []
        for i, (xref, r, w, h) in enumerate(raw_rects):
            if r.is_empty:
                continue

            area_pct = (r.get_area() / page_area) * 100.0
            aspect = max(r.width / max(r.height, 1e-6), r.height / max(r.width, 1e-6))
            in_margin = in_edge_band(r, page)
            is_corner = cls._is_corner(r, page)

            # Check if isolated or touching adjacent image (tiled CAD export)
            grown = fitz.Rect(r.x0 - config.LOGO_TILE_GAP, r.y0 - config.LOGO_TILE_GAP,
                              r.x1 + config.LOGO_TILE_GAP, r.y1 + config.LOGO_TILE_GAP)
            is_isolated = not any(j != i and not (grown & o_rect).is_empty
                                  for j, (_x, o_rect, _w, _h) in enumerate(raw_rects))

            # Inset boundary slightly to ignore adjacent text touching transparent image borders
            inset_x = min(8.0, r.width * 0.10)
            inset_y = min(8.0, r.height * 0.10)
            inner_r = fitz.Rect(r.x0 + inset_x, r.y0 + inset_y,
                                r.x1 - inset_x, r.y1 - inset_y)
            words_cnt = words_inside(inner_r, words) if not inner_r.is_empty else 0

            cand = RasterImageCandidate(
                page_num=pno,
                rect=r,
                qrect=_qrect(r, page),
                xref=xref,
                width=w,
                height=h,
                area_pct=area_pct,
                aspect_ratio=aspect,
                in_margin=in_margin,
                is_corner=is_corner,
                is_isolated=is_isolated,
                words_count=words_cnt,
            )
            candidates.append(cand)
        return candidates

    @classmethod
    def score_candidate(cls, cand: RasterImageCandidate, total_pages: int,
                        recurrence_hits: int, has_map_label: bool = False) -> None:
        """Calculate composite confidence score and assign tier."""
        cand.total_pages = total_pages
        cand.recurrence_hits = recurrence_hits
        cand.recurrence_rate = recurrence_hits / max(total_pages, 1)
        cand.has_map_label = has_map_label
        reasons = []

        # GUARD 1: Map label association
        if has_map_label:
            cand.confidence_score = 0.95
            cand.confidence_tier = "high"
            cand.reasons = ["Directly associated with Location/Site Map label"]
            return

        # GUARD 2: Tiles of larger pictures are never logos
        if not cand.is_isolated:
            cand.confidence_score = 0.05
            cand.confidence_tier = "low"
            cand.reasons = ["Abuts adjacent image (tiled drawing slice)"]
            return

        # GUARD 3: Text inside rectangle rejects logos unless in title-block margin with few words
        if cand.words_count > config.LOGO_MAX_WORDS_INSIDE:
            if not (cand.in_margin and cand.words_count <= 10):
                cand.confidence_score = 0.05
                cand.confidence_tier = "low"
                cand.reasons = [f"Contains {cand.words_count} words inside (drawing / schedule)"]
                return

        # GUARD 4: Giant images are plan sheets / full scans
        if cand.area_pct > config.LOGO_MAX_AREA_PCT:
            cand.confidence_score = 0.02
            cand.confidence_tier = "low"
            cand.reasons = [f"Oversized ({cand.area_pct:.1f}% of sheet; drawing scan)"]
            return

        # ---- MULTI-FACTOR WEIGHTED SCORING ---------------------------------
        # 1. Recurrence Score (0.0 to 1.0)
        if total_pages == 1:
            score_recur = 0.75  # neutral on single-page document
            reasons.append("Single-page doc")
        elif cand.recurrence_rate >= config.LOGO_RASTER_MIN_PAGE_FRACTION:
            score_recur = min(1.0, 0.75 + (cand.recurrence_rate * 0.25))
            reasons.append(f"Recurs on {recurrence_hits}/{total_pages} sheets ({cand.recurrence_rate:.0%})")
        elif recurrence_hits >= config.LOGO_MIN_PAGES_ABSOLUTE:
            score_recur = 0.65
            reasons.append(f"Recurs on {recurrence_hits} sheets")
        elif cand.in_margin:
            score_recur = 0.55
            reasons.append("Single occurrence in title-block margin")
        else:
            score_recur = 0.20
            reasons.append("Single occurrence across set")

        # 2. Margin & Title-Block Position (0.0 to 1.0)
        if cand.is_corner:
            score_margin = 1.0
            reasons.append("Title-block corner position")
        elif cand.in_margin:
            score_margin = 0.90
            reasons.append("Outer title-block margin")
        else:
            score_margin = 0.15
            reasons.append("Interior drawing area")

        # 3. Aspect Ratio Score (0.0 to 1.0)
        if cand.aspect_ratio <= 1.5:
            score_aspect = 1.0
            reasons.append(f"Compact square aspect ({cand.aspect_ratio:.1f}:1)")
        elif cand.aspect_ratio <= 2.5:
            score_aspect = 0.85
            reasons.append(f"Logo aspect ({cand.aspect_ratio:.1f}:1)")
        elif cand.aspect_ratio <= config.LOGO_MAX_ASPECT:
            score_aspect = 0.50
            reasons.append(f"Elongated aspect ({cand.aspect_ratio:.1f}:1)")
        else:
            score_aspect = 0.0
            reasons.append(f"Hairline/strip aspect ({cand.aspect_ratio:.1f}:1)")

        # 4. Area Sizing Band Score (0.0 to 1.0)
        if 0.05 <= cand.area_pct <= 2.5:
            score_area = 1.0
            reasons.append("Optimal mark size")
        elif config.LOGO_MIN_AREA_PCT <= cand.area_pct <= 4.5:
            score_area = 0.70
        else:
            score_area = 0.20

        # Weighted composite score
        composite = (
            score_recur * config.RASTER_WEIGHT_RECURRENCE +
            score_margin * config.RASTER_WEIGHT_MARGIN +
            score_aspect * config.RASTER_WEIGHT_ASPECT +
            score_area * config.RASTER_WEIGHT_AREA +
            1.0 * config.RASTER_WEIGHT_ISOLATION
        )

        # Context bonuses & penalties
        if cand.in_margin:
            composite += 0.15
        if cand.area_pct <= config.LOGO_IMAGE_ALWAYS_UNDER_PCT and cand.in_margin:
            composite += 0.10
        if not cand.in_margin and total_pages > 1 and recurrence_hits == 1:
            composite -= 0.25

        score = max(0.0, min(1.0, composite))
        cand.confidence_score = round(score, 3)

        if cand.confidence_score >= config.RASTER_CONFIDENCE_AUTO_REDACT:
            cand.confidence_tier = "high"
        elif cand.confidence_score >= config.RASTER_CONFIDENCE_REVIEW:
            cand.confidence_tier = "medium"
        else:
            cand.confidence_tier = "low"

        cand.reasons = reasons

    @classmethod
    def evaluate_document(cls, doc) -> List[RasterImageCandidate]:
        """Full-document evaluation: tallies recurrence, evaluates geometry, and scores all images."""
        if not config.LOGO_AUTO or not config.RASTER_EVAL_ENABLED:
            return []

        total_pages = doc.page_count
        per_page_raw: Dict[int, List[RasterImageCandidate]] = {}
        tally: Dict[Tuple[float, float, float, float], int] = defaultdict(int)

        # 1. Collect raw image candidates and tally cross-page recurrence
        for pno in range(1, total_pages + 1):
            page = doc[pno - 1]
            raw = cls.collect_raw_images(page, pno)
            per_page_raw[pno] = raw
            for cand in raw:
                if cand.is_isolated and cand.area_pct <= config.LOGO_MAX_AREA_PCT and aspect_ok(cand.rect):
                    tally[cand.qrect] += 1

        # 2. Check map labels
        map_label_rx = re.compile(r"\b(?:LOCATION|AREA|VICINITY|SITE)\s+MAP\b", re.IGNORECASE)

        evaluated: List[RasterImageCandidate] = []
        for pno in range(1, total_pages + 1):
            page = doc[pno - 1]
            existing = get_existing_redactions(page) if config.IGNORE_ALREADY_REDACTED else []
            map_rects = []
            max_gap = max(64.0, page.mediabox.height * 0.05)
            for block in page.get_text("blocks"):
                if map_label_rx.search(re.sub(r"\s+", " ", block[4]).strip()):
                    map_rects.append(fitz.Rect(block[:4]))

            page_ocr_attempts = 0
            for cand in per_page_raw.get(pno, []):
                # Skip image candidate if already covered by existing redactions
                if existing and is_already_redacted(cand.rect, existing):
                    continue

                hits = tally.get(cand.qrect, 1)

                # Check proximity to map labels
                has_map = False
                for ml in map_rects:
                    overlap = max(0.0, min(ml.x1, cand.rect.x1) - max(ml.x0, cand.rect.x0))
                    overlap_ratio = overlap / max(min(ml.width, cand.rect.width), 1.0)
                    gap = cand.rect.y0 - ml.y1
                    if 0 <= gap <= max_gap and overlap_ratio >= 0.5:
                        has_map = True
                        break

                cls.score_candidate(cand, total_pages, hits, has_map_label=has_map)

                # 3. Optical Character Recognition (OCR) strictly on unredacted margin marks (max 2 per page)
                if (config.RASTER_OCR_ENABLED
                        and page_ocr_attempts < 2
                        and cand.is_isolated
                        and cand.in_margin
                        and cand.width >= 50 and cand.height >= 50
                        and cand.rect.width >= 35.0 and cand.rect.height >= 35.0
                        and 0.10 <= cand.area_pct <= config.RASTER_OCR_MAX_AREA_PCT):
                    page_ocr_attempts += 1
                    try:
                        extracted = ocr_image_region(page, cand.rect)
                        if extracted:
                            cand.ocr_text = extracted
                            findings = extract_sensitive_from_ocr(extracted)
                            cand.ocr_findings = findings
                            if findings:
                                cand.reasons.append(f"OCR sensitive: '{findings[0][0]}'")
                                is_brand = any(f[1] == "company_brand" for f in findings)
                                boost = 0.50 if is_brand else 0.30
                                cand.confidence_score = min(1.0, cand.confidence_score + boost)
                                if is_brand or cand.confidence_score >= config.RASTER_CONFIDENCE_AUTO_REDACT:
                                    cand.confidence_tier = "high"
                            elif len(extracted.split()) <= 4:
                                cand.reasons.append(f"OCR brand text: '{extracted}'")
                                cand.confidence_score = min(1.0, cand.confidence_score + 0.15)
                    except Exception:
                        pass

                evaluated.append(cand)

        return evaluated

