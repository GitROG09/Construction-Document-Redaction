import fitz
from redact_drawings.detection.image_ocr import get_tessdata_dir

tdir = get_tessdata_dir()
doc = fitz.open(r"C:\Users\giteshp\OneDrive - DPR Construction\vCon Redaction\DIR_000009\FILE_000042.pdf")
print("Total pages:", doc.page_count)

# The embedded subdocuments are usually in the first 50 pages (General series G02)
for p_no in range(min(50, doc.page_count)):
    p = doc[p_no]
    imgs = p.get_images()
    for img in imgs:
        for r in p.get_image_rects(img[0]):
            if r.width < 250 or r.height < 350:
                continue
            pix = p.get_pixmap(clip=r, dpi=100)
            m_doc = fitz.open()
            mp = m_doc.new_page(width=pix.width, height=pix.height)
            mp.insert_image(mp.rect, pixmap=pix)
            tp = mp.get_textpage_ocr(tessdata=tdir, language="eng")
            txt = tp.extractText().upper()
            m_doc.close()
            if "FIRE SERVICE ACCESS" in txt or "ELEVATOR NARRATIVE" in txt or "FIRE CONSULTANTS" in txt or "GAGNON" in txt:
                print(f"FOUND ELEVATOR NARRATIVE on Page {p_no + 1} in image {r}!")
                print("  Sample text:\n", txt[:300])
                break

doc.close()

