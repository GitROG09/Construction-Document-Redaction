import fitz
from redact_drawings.detection.image_ocr import get_tessdata_dir

tdir = get_tessdata_dir()
doc = fitz.open(r"C:\Users\giteshp\OneDrive - DPR Construction\vCon Redaction\DIR_000009\FILE_000042.pdf")
p26 = doc[25] # Page 26

# Inspect Cover page (Image 13) and Conclusion page (Image 10)
for img_name, r in [
    ("Cover Page", fitz.Rect(144.0, 79.08, 654.0, 735.72)),
    ("Conclusion Page", fitz.Rect(654.0, 1433.52, 1164.0, 2093.28)),
]:
    pix = p26.get_pixmap(clip=r, dpi=130)
    m_doc = fitz.open()
    mp = m_doc.new_page(width=pix.width, height=pix.height)
    mp.insert_image(mp.rect, pixmap=pix)
    tp = mp.get_textpage_ocr(tessdata=tdir, language="eng")
    words = tp.extractWORDS()
    print(f"\n=== {img_name} ({r}) ===")
    for w in words:
        if any(k in w[4].upper() for k in ["PREPARED", "PERKINS", "BRYANT", "GAGNON", "SHWALTER", "CONSULTANTS", "CONCLUSION"]):
            print(f"  y0={w[1]:.1f}, y1={w[3]:.1f}, x0={w[0]:.1f}, x1={w[2]:.1f}: '{w[4]}'")
    m_doc.close()

# Inspect Page 27
p27 = doc[26]
print("\n--- Inspecting Page 27 ---")
for img in p27.get_images():
    for r in p27.get_image_rects(img[0]):
        if r.width < 250 or r.height < 350:
            continue
        pix = p27.get_pixmap(clip=r, dpi=130)
        m_doc = fitz.open()
        mp = m_doc.new_page(width=pix.width, height=pix.height)
        mp.insert_image(mp.rect, pixmap=pix)
        tp = mp.get_textpage_ocr(tessdata=tdir, language="eng")
        txt = tp.extractText().upper()
        if "FIRE FLOW ANALYSIS" in txt or "SNYDER" in txt:
            print(f"Page 27 Fire Flow Letter ({r}):")
            for w in tp.extractWORDS():
                if any(k in w[4].upper() for k in ["SNYDER", "PERKINS", "BRYANT", "FLOW", "SINCERELY", "CONSULTANTS"]):
                    print(f"  y0={w[1]:.1f}, y1={w[3]:.1f}, x0={w[0]:.1f}, x1={w[2]:.1f}: '{w[4]}'")
        m_doc.close()

doc.close()

