import fitz
from redact_drawings.detection.image_ocr import get_tessdata_dir

tdir = get_tessdata_dir()
doc = fitz.open(r"C:\Users\giteshp\OneDrive - DPR Construction\vCon Redaction\DIR_000009\FILE_000042.pdf")
p26 = doc[25] # 0-indexed page 25 is Page 26
print("Page 26 rect:", p26.rect)

# List all images on Page 26
for idx, img in enumerate(p26.get_images()):
    for r in p26.get_image_rects(img[0]):
        if r.width < 250 or r.height < 350:
            continue
        pix = p26.get_pixmap(clip=r, dpi=100)
        m_doc = fitz.open()
        mp = m_doc.new_page(width=pix.width, height=pix.height)
        mp.insert_image(mp.rect, pixmap=pix)
        tp = mp.get_textpage_ocr(tessdata=tdir, language="eng")
        txt = tp.extractText().upper()
        m_doc.close()
        first_line = txt.splitlines()[0] if txt.splitlines() else ""
        print(f"Img {idx} rect={r}: first_line='{first_line[:40]}'")
        for term in ["GAGNON", "SHWALTER", "PREPARED FOR", "PERKINS", "13-1635", "FIRE CONSULTANTS"]:
            if term in txt:
                print(f"   -> Contains '{term}'!")

doc.close()

