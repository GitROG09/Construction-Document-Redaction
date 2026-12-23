"""
Redaction execution: applying four-pass redaction, preview outlines, and metadata scrubbing.
"""

from __future__ import annotations

import fitz

from ..core import config
from ..core.models import PagePlan
from ..detection.hidden import _padded


def _apply(page, images, graphics, text):
    try:
        page.apply_redactions(images=images, graphics=graphics, text=text)
    except TypeError:
        page.apply_redactions(images=images, graphics=graphics)


def apply_plan(page, plan: PagePlan, stats) -> None:
    """
    Three passes:
      1. Hidden glyph runs (no visual change).
      2. Logos, maps, manual regions.
      3. Approved text and slanted character quads.
    """
    none_img = fitz.PDF_REDACT_IMAGE_NONE
    none_gfx = fitz.PDF_REDACT_LINE_ART_NONE
    txt_rm = fitz.PDF_REDACT_TEXT_REMOVE
    txt_none = getattr(fitz, "PDF_REDACT_TEXT_NONE", 0)

    # 1. hidden glyph runs: delete, paint nothing, touch nothing else
    if plan.hidden:
        for r in plan.hidden:
            page.add_redact_annot(r, fill=False, cross_out=False)
        _apply(page, none_img, none_gfx, txt_rm)

    # 2. logos / maps / manual regions
    if plan.art:
        for r in plan.art:
            page.add_redact_annot(r, fill=config.FILL_RGB, cross_out=False)
        _apply(page,
               fitz.PDF_REDACT_IMAGE_REMOVE_UNLESS_INVISIBLE if config.REMOVE_COVERED_IMAGES
               else none_img,
               fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED if config.REMOVE_VECTOR_UNDER_ART
               else none_gfx,
               txt_rm)

    # 3. approved text: blank pixels without deleting whole underlying image
    if plan.text or plan.quads:
        for r in list(plan.text) + list(plan.quads):
            page.add_redact_annot(r, fill=config.FILL_RGB, cross_out=False)
        _apply(page, fitz.PDF_REDACT_IMAGE_PIXELS,
               fitz.PDF_REDACT_LINE_ART_NONE if config.PRESERVE_LINE_ART
               else fitz.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
               txt_rm)


def preview_plan(page, plan: PagePlan) -> None:
    """Outlines only; nothing is removed. red=text, magenta=art, blue=hidden."""
    for r in plan.text:
        page.draw_rect(r, color=(1, 0, 0), width=1.0)
    for q in plan.quads:
        page.draw_quad(q, color=(1, 0, 0), width=1.0)
    for r in plan.art:
        page.draw_rect(r, color=(1, 0, 1), width=1.5)
    for r in plan.hidden:
        page.draw_rect(_padded(r, 1.0), color=(0, 0.3, 1), width=1.0)


def scrub(doc, stats) -> None:
    """Scrub document metadata, annotations, links, and embedded files."""
    doc.set_metadata({k: "" for k in
                      ("title", "author", "subject", "keywords", "creator",
                       "producer", "creationDate", "modDate", "trapped")})
    for fn in (doc.del_xml_metadata, lambda: doc.set_toc([])):
        try:
            fn()
        except Exception:
            pass
    try:
        for n in list(doc.embfile_names()):
            doc.embfile_del(n)
    except Exception:
        pass
    for page in doc:
        for a in list(page.annots() or []):
            page.delete_annot(a)
            stats["annots"] += 1
        for l in list(page.get_links()):
            try:
                page.delete_link(l)
            except Exception:
                pass
        for w in list(page.widgets() or []):
            try:
                page.delete_widget(w)
            except Exception:
                pass

