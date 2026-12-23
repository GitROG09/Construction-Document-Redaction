import fitz

doc = fitz.open(r"C:\Users\giteshp\OneDrive - DPR Construction\vCon Redaction\DIR_000009\FILE_000042.pdf")
p0 = doc[0] # Page 1 (Cover sheet)

print("Page 1 all text blocks:")
for b in p0.get_text("blocks"):
    print(f"  ({b[0]:.1f}, {b[1]:.1f}, {b[2]:.1f}, {b[3]:.1f}): {repr(b[4].strip())}")

print("\nPage 1 all images:")
for img in p0.get_images():
    for r in p0.get_image_rects(img[0]):
        print(f"  img rect: {r}")

doc.close()
