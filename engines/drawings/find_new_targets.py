import fitz
from pathlib import Path

files = [
    Path(r"C:\Users\giteshp\OneDrive - DPR Construction\vCon Redaction\DIR_000009\FILE_000042.pdf"),
    Path(r"C:\Users\giteshp\OneDrive - DPR Construction\vCon Redaction\DIR_000009\FILE_000044.pdf"),
    Path(r"C:\Users\giteshp\OneDrive - DPR Construction\vCon Redaction\DIR_000040\FILE_000221.pdf"),
]

for f in files:
    if not f.exists():
        continue
    doc = fitz.open(f)
    print(f"\n--- Checking {f.name} ({doc.page_count} pages) ---")
    pw_hits = []
    pw_com_hits = []
    fire_hits = []
    gagnon_hits = []
    for i in range(doc.page_count):
        p = doc[i]
        t = p.get_text()
        if "perkinswill" in t.lower():
            pw_com_hits.append(i + 1)
        if "perkins" in t.lower() and "will" in t.lower():
            pw_hits.append(i + 1)
        if "gagnon" in t.lower() or "shwalter" in t.lower() or "fire consultants" in t.lower():
            gagnon_hits.append(i + 1)
        if "elevator narrative" in t.lower():
            fire_hits.append(i + 1)
    print("  'perkinswill.com' pages:", pw_com_hits[:10])
    print("  'Perkins & Will' pages:", pw_hits[:10], f"(total: {len(pw_hits)})")
    print("  'gagnon / shwalter / fire consultants' pages:", gagnon_hits)
    print("  'elevator narrative' pages:", fire_hits)
    doc.close()

