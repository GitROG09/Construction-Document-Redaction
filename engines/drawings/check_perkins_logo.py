import fitz

for fname in ["FILE_000042.pdf", "FILE_000044.pdf"]:
    doc = fitz.open(rf"C:\Users\giteshp\OneDrive - DPR Construction\vCon Redaction\DIR_000009\{fname}")
    print(f"\n=== {fname} ===")
    for pno in range(min(50, doc.page_count)):
        p = doc[pno]
        # Check text
        txt = p.get_text()
        for term in ["perkinswill.com", "ammee.snyder"]:
            if term in txt.lower():
                print(f"  P{pno+1} text hit '{term}':", p.search_for(term))
        # Check if the Perkins logo image (ratio ~ 6.9, w ~ 694, h ~ 100) appears on any page
        for img in p.get_images():
            for r in p.get_image_rects(img[0]):
                if 650 <= r.width <= 750 and 80 <= r.height <= 120 and r.y0 < 300:
                    print(f"  P{pno+1} Perkins logo image found at {r}!")
    doc.close()

