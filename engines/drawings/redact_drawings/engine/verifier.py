"""
Verification, audit, and reporting engine.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import List, Sequence, Dict, Optional

import fitz

from ..core import config
from ..detection.detectors import compile_terms
from ..detection.fields import find_labeled_field_values
from ..detection.hidden import analyze_hidden, plan_mask_sanitize, _safe_chr
from ..detection.logos import reset_learned
from .executor import _apply

_LAYOUT_PROBE: Optional[bool] = None


def redaction_preserves_layout() -> bool:
    """Probe installed MuPDF once to check if glyph removal shifts subsequent text."""
    global _LAYOUT_PROBE
    if _LAYOUT_PROBE is not None:
        return _LAYOUT_PROBE
    try:
        d = fitz.open()
        p = d.new_page(width=300, height=100)
        p.insert_text((20, 50), "ABCDEFGHIJKLMNOP", fontsize=12)

        def x_of(page, letter):
            return next(c[3][0] for s in page.get_texttrace() for c in s["chars"]
                        if _safe_chr(c[0]) == letter)
        chars = [c for s in p.get_texttrace() for c in s["chars"]]
        before = x_of(p, "I")
        r = fitz.Rect(chars[4][3]) | fitz.Rect(chars[6][3])
        r = fitz.Rect(r.x0 + 0.5, r.y0 + 2, r.x1 - 0.5, r.y1 - 2)
        p.add_redact_annot(r, fill=False)
        _apply(p, fitz.PDF_REDACT_IMAGE_NONE, fitz.PDF_REDACT_LINE_ART_NONE,
               fitz.PDF_REDACT_TEXT_REMOVE)
        _LAYOUT_PROBE = abs(x_of(p, "I") - before) < 0.5
        d.close()
    except Exception:
        _LAYOUT_PROBE = True
    return _LAYOUT_PROBE


def layout_warning() -> str:
    ver = getattr(fitz, "VersionFitz", "?")
    return (f"WARNING: this PyMuPDF build (MuPDF {ver}) shifts text that follows a "
            "deleted glyph run. Nothing leaks, but text after a redacted term on the "
            "same line moves left, and `verify` can flag glyphs that slid under a mask. "
            'Recommended:  pip install "pymupdf>=1.24,<1.27"')


def _trace_strings(page) -> str:
    """Every glyph on the page -- invisible, off-page and clipped included."""
    parts = []
    for span in page.get_texttrace():
        parts.append("".join(_safe_chr(c[0]) for c in span.get("chars", ()) if len(c) >= 4))
    return re.sub(r"\s+", " ", " ".join(parts))


def verify_terms(path: Path, terms: Sequence[str], quiet: bool = False) -> int:
    """Prove approved terms are gone from EVERY text layer, not just get_text()."""
    doc = fitz.open(path)
    pats = list(zip(terms, compile_terms(terms)))
    leaks: Dict[str, List[int]] = defaultdict(list)
    for pno, page in enumerate(doc, 1):
        flat = re.sub(r"\s+", " ", page.get_text("text").lower())
        trace = _trace_strings(page)
        for t, rx in pats:
            if re.sub(r"\s+", " ", t.lower()) in flat or rx.search(trace):
                leaks[t].append(pno)
        for _value, category, _rect in find_labeled_field_values(page):
            leaks[f"[remaining {category} field]"].append(pno)
    meta = json.dumps(doc.metadata or {}).lower()
    for t in terms:
        if t.lower() in meta:
            leaks["[metadata] " + t].append(0)
    doc.close()

    if not quiet:
        print("\n=== VERIFICATION: approved terms ===")
    if not leaks:
        if not quiet:
            print(f"PASS - none of the {len(terms)} terms are extractable from {path.name}")
        return 0
    if not quiet:
        print(f"FAIL - {len(leaks)} term(s) still present:")
        for t, pg in sorted(leaks.items(), key=lambda kv: -len(kv[1])):
            s = ",".join(map(str, pg[:15])) + (",..." if len(pg) > 15 else "")
            print(f"   - {t!r} on page(s) {s}")
    return 1


def verify_hidden(path: Path) -> int:
    """Re-run the hidden-content detector on the output."""
    doc = fitz.open(path)
    problems = []
    for pno, page in enumerate(doc, 1):
        try:
            hp = analyze_hidden(page, cover_fraction=config.HIDDEN_VERIFY_FRACTION)
        except Exception as exc:
            problems.append((pno, f"analysis error: {exc}"))
            continue
        n = hp.cover_glyphs + hp.offpage_glyphs + hp.invisible_glyphs
        if n:
            problems.append((pno, f"{n} glyph(s)"))
    doc.close()

    print("\n=== VERIFICATION: hidden content ===")
    if not problems:
        print("PASS - no extractable text remains under masks or off-page")
        return 0
    print("FAIL - hidden text is still extractable:")
    for pno, what in problems[:40]:
        print(f"   page {pno}: {what}")
    if not redaction_preserves_layout():
        print("   NOTE: " + layout_warning())
    return 1


def verify(path: Path, terms: Sequence[str], quiet: bool = False) -> int:
    rc = verify_terms(path, terms, quiet) if terms else 0
    if config.HIDDEN_CLEANUP:
        rc |= verify_hidden(path)
    return rc


def report(stats: Dict[str, int]) -> None:
    st = defaultdict(int, stats)
    print(f"\n=== SUMMARY ===\n"
          f"  pages                    : {st['pages']}\n"
          f"  boxes (visible redaction): {st['boxes']}\n"
          f"  refused (too large)      : {st['refused_area']}\n"
          f"  refused (glossary)       : {st['refused_glossary']}\n"
          f"  logos (raster)           : {st['logo_raster']}\n"
          f"  logos (vector)           : {st['logo_vector']}\n"
          f"  logos (colour)           : {st['logo_colour']}\n"
          f"  logos (text mark)        : {st['logo_textmark']}\n"
          f"  logos (manual)           : {st['logo_manual']}\n"
          f"  map regions              : {st['map_regions']}\n"
          f"  detector-pass hits       : {st['detector_pass']}\n"
          f"  plot-stamp firm names    : {st['stamp_orgs']}\n"
          f"  annotations removed      : {st['annots']}\n"
          f"  --- hidden content ---\n"
          f"  text under masks (glyphs): {st['hidden_glyphs']}\n"
          f"  off-page text (glyphs)   : {st['offpage_glyphs']}\n"
          f"  invisible text stripped  : {st['invisible_glyphs']}\n"
          f"  terms in invisible text  : {st['trace_term_boxes']}\n"
          f"  masks wiped underneath   : {st['masks_sanitized']}\n"
          f"  edge glyphs blacked out  : {st['edge_glyphs']}\n"
          f"  hidden-text boxes        : {st['hidden_boxes']}\n"
          f"  analysis errors          : {st['hidden_errors']}\n"
          f"  pages over box cap       : {st['truncated_pages']}")


def audit(pdf: Path, show_text: bool = False) -> int:
    """Read-only report of what is still extractable but not visible."""
    doc = fitz.open(pdf)
    reset_learned()
    print(f"Auditing {doc.page_count} page(s) of {pdf.name} ...\n")
    totals = defaultdict(int)
    rows = []
    for pno, page in enumerate(doc, 1):
        try:
            hp = analyze_hidden(page, invisible=True, offpage=True,
                                collect_text=show_text)
        except Exception as exc:
            rows.append((pno, f"analysis error: {exc}", []))
            continue
        masks = plan_mask_sanitize(page, hp.vector_covers)
        counts = (hp.cover_glyphs, hp.offpage_glyphs, hp.invisible_glyphs, len(masks))
        for k, v in zip(("cover", "off", "inv", "masks"), counts):
            totals[k] += v
        if any(counts):
            rows.append((pno,
                         f"under-mask={counts[0]}  off-page={counts[1]}  "
                         f"invisible={counts[2]}  wipeable-masks={counts[3]}",
                         hp.samples))
    doc.close()
    for pno, line, samples in rows:
        print(f"page {pno:>3}: {line}")
        for s in samples[:8]:
            print(f"           | {s[:100]!r}")
    print(f"\nTOTAL  text under masks: {totals['cover']} glyph(s)   "
          f"off-page: {totals['off']}   invisible (render mode 3): {totals['inv']}   "
          f"masks with art beneath: {totals['masks']}")
    print("Invisible text is normal in OCR'd scans; it is only removed with --strip-invisible.")
    return 0

