import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

import fitz

import gui


class ManualRedactionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "document.pdf"
        with fitz.open() as doc:
            for rotation in (0, 90):
                page = doc.new_page(width=400, height=300)
                page.insert_text((40, 60), "private@example.com")
                page.insert_text((40, 150), "Structural detail A-101")
                page.set_rotation(rotation)
            doc.save(self.path)

    def test_find_and_redact_all_pages_preserves_unselected_text(self):
        matches = gui.find_matches(self.path, "private@example.com")
        self.assertEqual([match["page"] for match in matches], [1, 2])
        self.assertEqual(gui.apply_manual(self.path, 0, [], "private@example.com", "all"), 2)
        with fitz.open(self.path) as doc:
            for page in doc:
                self.assertNotIn("private@example.com", page.get_text())
                self.assertIn("Structural detail A-101", page.get_text())

    def test_drawn_box_maps_correctly_on_rotated_page(self):
        with fitz.open(self.path) as doc:
            page = doc[1]
            rect = gui.display_rect(page, page.search_for("private@example.com")[0])
        self.assertEqual(gui.apply_manual(self.path, 1, [rect], "", "page"), 1)
        with fitz.open(self.path) as doc:
            self.assertIn("private@example.com", doc[0].get_text())
            self.assertNotIn("private@example.com", doc[1].get_text())
            self.assertIn("Structural detail A-101", doc[1].get_text())

    def test_invalid_box_leaves_original_bytes_unchanged(self):
        before = self.path.read_bytes()
        with self.assertRaises(ValueError):
            gui.apply_manual(self.path, 0, [[0, 0, 2, 1]], "", "page")
        self.assertEqual(self.path.read_bytes(), before)

    def test_current_page_search_leaves_other_page(self):
        self.assertEqual(gui.apply_manual(self.path, 0, [], "private@example.com", "page"), 1)
        with fitz.open(self.path) as doc:
            self.assertNotIn("private@example.com", doc[0].get_text())
            self.assertIn("private@example.com", doc[1].get_text())

    def test_midline_search_preserves_adjacent_text(self):
        self.assertEqual(gui.apply_manual(self.path, 0, [], "detail", "page"), 1)
        with fitz.open(self.path) as doc:
            text = doc[0].get_text()
            self.assertNotIn("detail", text.lower())
            self.assertIn("Structural", text)
            self.assertIn("A-101", text)

    def test_manual_box_removes_raster_pixels(self):
        image_path = Path(self.tmp.name) / "image.pdf"
        with fitz.open() as doc:
            page = doc.new_page(width=200, height=200)
            image = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 40, 40), False)
            image.clear_with(255)
            page.insert_image(fitz.Rect(20, 20, 180, 180), pixmap=image)
            doc.save(image_path)
        gui.apply_manual(image_path, 0, [[0.35, 0.35, 0.65, 0.65]], "", "page")
        with fitz.open(image_path) as doc:
            pixmap = doc[0].get_pixmap(alpha=False)
            self.assertEqual(pixmap.pixel(100, 100), (0, 0, 0))
            self.assertEqual(pixmap.pixel(30, 30), (255, 255, 255))


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.work_patch = patch.object(gui, "WORK", Path(self.tmp.name))
        self.work_patch.start()
        self.addCleanup(self.work_patch.stop)
        self.server = gui.ReviewServer(("127.0.0.1", 0))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop_server)
        self.base = f"http://127.0.0.1:{self.server.server_port}/{self.server.capability}/"
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((72, 72), "sample.person@example.com")
            page.insert_text((72, 400), "STRUCTURAL DETAIL A-101")
            self.pdf = doc.tobytes()

    def stop_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def call(self, path, body=None, headers=None):
        request = urllib.request.Request(self.base + path, data=body, headers=headers or {})
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.read()

    def test_upload_process_search_and_manual_redaction(self):
        headers = {"X-Redaction-Request": self.server.capability, "Content-Type": "application/pdf"}
        response = json.loads(self.call("api/jobs?kind=drawing&name=sample.pdf", self.pdf, headers))
        job_id = response["id"]
        for _ in range(200):
            status = json.loads(self.call(f"api/jobs/{job_id}"))
            if status["status"] != "processing":
                break
            time.sleep(0.1)
        self.assertEqual(status["status"], "ready", status)
        result = json.loads(self.call(f"api/jobs/{job_id}/search?term=STRUCTURAL&scope=page&page=1"))
        self.assertEqual(len(result["matches"]), 1)
        payload = json.dumps({
            "page": 1, "boxes": [], "term": "STRUCTURAL", "scope": "page", "revision": 0,
        }).encode()
        self.call(f"api/jobs/{job_id}/apply", payload, headers)
        with fitz.open(stream=self.call(f"api/jobs/{job_id}/download"), filetype="pdf") as doc:
            self.assertNotIn("STRUCTURAL", doc[0].get_text())
            self.assertNotIn("sample.person@example.com", doc[0].get_text())

    def test_specification_needs_consent_and_requests_need_token(self):
        headers = {"X-Redaction-Request": self.server.capability}
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.call("api/jobs?kind=specification&name=sample.pdf", self.pdf, headers)
        self.assertEqual(error.exception.code, 400)
        with self.assertRaises(urllib.error.HTTPError) as error:
            self.call("api/jobs?kind=drawing&name=sample.pdf", self.pdf)
        self.assertEqual(error.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
