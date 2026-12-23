import fitz
from pathlib import Path
from redact_drawings import partition_page_chunks, run, process_uploaded_pdf


def test_partitioning():
    p1 = partition_page_chunks(10, chunk_size=3)
    assert p1 == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]], f"Failed chunk_size=3: {p1}"

    p2 = partition_page_chunks(10, n_workers=3)
    assert p2 == [[0, 1, 2, 3], [4, 5, 6], [7, 8, 9]], f"Failed n_workers=3: {p2}"

    p3 = partition_page_chunks(1, chunk_size=5)
    assert p3 == [[0]], f"Failed 1 page: {p3}"


def test_concurrent_run(tmp_path):
    doc = fitz.open()
    for i in range(7):
        page = doc.new_page(width=400, height=400)
        page.insert_text((50, 50), f"Page {i} sensitive AcmeCorp confidential 123-456-7890")
    test_pdf = tmp_path / "test_multi.pdf"
    doc.save(str(test_pdf))
    doc.close()

    out_pdf = tmp_path / "out_multi.pdf"
    stats = run(test_pdf, out_pdf, terms=["AcmeCorp", "123-456-7890"], workers=3, chunk_size=2, quiet=True)
    assert out_pdf.exists()
    assert stats["boxes"] == 14

    out_doc = fitz.open(str(out_pdf))
    assert out_doc.page_count == 7
    for p in out_doc:
        txt = p.get_text()
        assert "AcmeCorp" not in txt
        assert "123-456-7890" not in txt
    out_doc.close()


def test_uploaded_pdf_concurrency():
    doc = fitz.open()
    for i in range(7):
        page = doc.new_page(width=400, height=400)
        page.insert_text((50, 50), f"Page {i} sensitive AcmeCorp confidential 123-456-7890")
    raw_pdf_bytes = doc.tobytes()
    doc.close()

    stats, redacted_bytes = process_uploaded_pdf(
        raw_pdf_bytes,
        terms=["AcmeCorp", "123-456-7890"],
        workers=2,
        chunk_size=3,
        quiet=True,
    )
    assert redacted_bytes is not None
    assert len(redacted_bytes) > 0
    assert stats["boxes"] == 14

    out_doc = fitz.open(stream=redacted_bytes, filetype="pdf")
    assert out_doc.page_count == 7
    for p in out_doc:
        txt = p.get_text()
        assert "AcmeCorp" not in txt
        assert "123-456-7890" not in txt
    out_doc.close()

