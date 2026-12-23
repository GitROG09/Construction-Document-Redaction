import fitz
from redact_drawings.engine.scanner import scan
from redact_drawings.core import config


def test_ocr_in_scan():
    # 1. Build a synthetic PDF with an embedded bitmap logo containing text
    doc = fitz.open()
    page = doc.new_page(width=800, height=600)
    page.insert_text((50, 50), "Standard architectural drawing note")

    # Create bitmap image with company name
    logo_doc = fitz.open()
    lp = logo_doc.new_page(width=260, height=70)
    lp.insert_text((10, 45), "SUMMIT ARCHITECTS, LLC", fontsize=14)
    logo_pix = lp.get_pixmap(dpi=150)
    logo_doc.close()

    # Insert in title-block bottom right corner
    logo_rect = fitz.Rect(580, 500, 780, 570)
    page.insert_image(logo_rect, pixmap=logo_pix)

    cands = scan(doc)
    doc.close()

    texts = [c.text for c in cands]
    # Check that OCR extracted company text is discovered
    assert any("SUMMIT ARCHITECTS" in t for t in texts)
    # Check that RASTER_LOGO candidate is also discovered
    assert any("RASTER_LOGO" in t for t in texts)

