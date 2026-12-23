"""Local PDF redaction and review interface."""

from __future__ import annotations

import argparse
import json
import math
import os
import secrets
import subprocess
import sys
import threading
import uuid
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import fitz


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "gui_assets"
WORK = ROOT / "gui_sessions"
MAX_UPLOAD = 100 * 1024 * 1024
MAX_JSON = 1024 * 1024


@dataclass
class Job:
    directory: Path
    name: str
    kind: str
    status: str = "processing"
    message: str = "Starting redaction..."
    pages: int = 0
    revision: int = 0
    manual_edits: bool = False
    lock: threading.RLock = field(default_factory=threading.RLock)

    @property
    def original(self) -> Path:
        return self.directory / "original.pdf"

    @property
    def output(self) -> Path:
        return self.directory / "output" / "original_redacted.pdf"


def inspect_pdf(path: Path) -> int:
    with fitz.open(path) as doc:
        if doc.needs_pass:
            raise ValueError("Password-protected PDFs are not supported.")
        if not doc.is_pdf or doc.page_count == 0:
            raise ValueError("Upload a PDF containing at least one page.")
        return doc.page_count


def process_job(job: Job, visual: bool) -> None:
    command = [sys.executable, str(ROOT / "redaction.py"), job.kind, str(job.original),
               "-o", str(job.output.parent)]
    if job.kind == "specification":
        command.extend(["--mode", "autonomous"])
        if visual:
            command.append("--visual-llm")
    try:
        with (job.directory / "processing.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(
                command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False
            )
        with job.lock:
            if result.returncode != 0 or not job.output.is_file():
                job.status = "failed"
                job.message = "Processing failed or the output was quarantined. See processing log."
                return
            pages = inspect_pdf(job.output)
            if pages != job.pages:
                job.status = "failed"
                job.message = "Output page count does not match the original."
                return
            job.status = "ready"
            job.message = "Processing complete. Review every page before sharing."
    except (OSError, RuntimeError, ValueError, fitz.FileDataError) as exc:
        with job.lock:
            job.status = "failed"
            job.message = f"Processing failed: {exc}"


def display_rect(page: fitz.Page, rect: fitz.Rect) -> list[float]:
    rotated = rect * page.rotation_matrix
    bounds = page.rect
    return [
        (rotated.x0 - bounds.x0) / bounds.width,
        (rotated.y0 - bounds.y0) / bounds.height,
        (rotated.x1 - bounds.x0) / bounds.width,
        (rotated.y1 - bounds.y0) / bounds.height,
    ]


def native_rect(page: fitz.Page, values: list[float]) -> fitz.Rect:
    if len(values) != 4 or any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
        or v < 0 or v > 1 for v in values
    ):
        raise ValueError("A box must contain four coordinates between 0 and 1.")
    x0, y0, x1, y1 = values
    if x1 <= x0 or y1 <= y0:
        raise ValueError("A box must have positive width and height.")
    bounds = page.rect
    rotated = fitz.Rect(
        bounds.x0 + x0 * bounds.width, bounds.y0 + y0 * bounds.height,
        bounds.x0 + x1 * bounds.width, bounds.y0 + y1 * bounds.height,
    )
    return rotated * page.derotation_matrix


def find_matches(path: Path, term: str, page_index: int | None = None) -> list[dict]:
    term = term.strip()
    if not term or len(term) > 200:
        raise ValueError("Enter search text between 1 and 200 characters.")
    matches = []
    with fitz.open(path) as doc:
        indexes = range(doc.page_count) if page_index is None else [page_index]
        for index in indexes:
            if index < 0 or index >= doc.page_count:
                raise ValueError("Page number is out of range.")
            page = doc[index]
            for rect in page.search_for(term):
                matches.append({"page": index + 1, "rect": display_rect(page, rect)})
                if len(matches) > 5000:
                    raise ValueError("Too many matches; use a more specific search.")
    return matches


def apply_manual(path: Path, page_index: int, boxes: list, term: str, scope: str) -> int:
    if not isinstance(boxes, list) or len(boxes) > 500:
        raise ValueError("At most 500 boxes can be applied at once.")
    if scope not in ("page", "all"):
        raise ValueError("Invalid search scope.")
    temporary = path.with_name(f".manual-{uuid.uuid4().hex}.pdf")
    rectangles: dict[int, list[fitz.Rect]] = {}
    try:
        with fitz.open(path) as doc:
            if page_index < 0 or page_index >= doc.page_count:
                raise ValueError("Page number is out of range.")
            page = doc[page_index]
            for box in boxes:
                if not isinstance(box, list):
                    raise ValueError("Invalid box.")
                rectangles.setdefault(page_index, []).append(native_rect(page, box))
            if term.strip():
                if len(term.strip()) > 200:
                    raise ValueError("Search text must be at most 200 characters.")
                indexes = range(doc.page_count) if scope == "all" else [page_index]
                for index in indexes:
                    for rect in doc[index].search_for(term.strip()):
                        rectangles.setdefault(index, []).append(rect)
                        if sum(map(len, rectangles.values())) > 5000:
                            raise ValueError("Too many matches; use a more specific search.")
            if not rectangles:
                raise ValueError("No boxes or matching text to redact.")
            for index, rects in rectangles.items():
                page = doc[index]
                if any(a.type[0] == fitz.PDF_ANNOT_REDACT for a in page.annots() or []):
                    raise ValueError("PDF already contains unapplied redaction annotations.")
                for rect in rects:
                    page.add_redact_annot(rect, fill=(0, 0, 0), cross_out=False)
                page.apply_redactions(
                    images=fitz.PDF_REDACT_IMAGE_PIXELS,
                    graphics=fitz.PDF_REDACT_LINE_ART_REMOVE_IF_TOUCHED,
                    text=fitz.PDF_REDACT_TEXT_REMOVE,
                )
            doc.save(str(temporary), garbage=4, deflate=True)
        with fitz.open(temporary) as verified:
            for index, rects in rectangles.items():
                words = verified[index].get_text("words")
                traces = verified[index].get_texttrace()
                for rect in rects:
                    if any((fitz.Rect(word[:4]) & rect).get_area() > 0.1 for word in words):
                        raise ValueError(
                            f"Text remains inside a selected region on page {index + 1}; no changes saved."
                        )
                    if any(
                        (fitz.Rect(char[3]) & rect).get_area() > 0.1
                        for trace in traces for char in trace.get("chars", ()) if len(char) >= 4
                    ):
                        raise ValueError(
                            f"Text trace remains inside a selected region on page {index + 1}; no changes saved."
                        )
        os.replace(temporary, path)
        return sum(map(len, rectangles.values()))
    finally:
        if temporary.exists():
            temporary.unlink()


class ReviewServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int]):
        super().__init__(address, ReviewHandler)
        self.capability = secrets.token_urlsafe(32)
        self.jobs: dict[str, Job] = {}
        self.jobs_lock = threading.Lock()


class ReviewHandler(BaseHTTPRequestHandler):
    server: ReviewServer

    def log_message(self, format: str, *args: object) -> None:
        pass

    def respond(self, status: int, data: bytes, content_type: str, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' blob:; style-src 'self'; script-src 'self'; "
            "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
        )
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def json(self, status: int, value: object) -> None:
        self.respond(status, json.dumps(value).encode("utf-8"), "application/json; charset=utf-8")

    def route(self) -> tuple[list[str], dict[str, list[str]]]:
        parsed = urlsplit(self.path)
        parts = [unquote(part) for part in parsed.path.split("/") if part]
        if not parts or not secrets.compare_digest(parts[0], self.server.capability):
            raise PermissionError("Not found.")
        return parts[1:], parse_qs(parsed.query)

    def body(self, maximum: int) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Invalid request length.") from exc
        if length <= 0 or length > maximum:
            raise ValueError("Request is empty or too large.")
        return self.rfile.read(length)

    def job(self, job_id: str) -> Job:
        with self.server.jobs_lock:
            job = self.server.jobs.get(job_id)
        if job is None:
            raise FileNotFoundError("Session not found.")
        return job

    def do_GET(self) -> None:
        try:
            parts, query = self.route()
            if not parts:
                return self.respond(200, (ASSETS / "index.html").read_bytes(), "text/html; charset=utf-8")
            if len(parts) == 1 and parts[0] in ("app.js", "style.css"):
                mime = "text/javascript" if parts[0].endswith(".js") else "text/css"
                return self.respond(200, (ASSETS / parts[0]).read_bytes(), f"{mime}; charset=utf-8")
            if len(parts) < 3 or parts[:2] != ["api", "jobs"]:
                raise FileNotFoundError("Not found.")
            job = self.job(parts[2])
            action = parts[3] if len(parts) == 4 else ""
            if len(parts) > 4:
                raise FileNotFoundError("Not found.")
            with job.lock:
                if not action:
                    return self.json(200, {
                        "status": job.status, "message": job.message, "name": job.name,
                        "kind": job.kind, "pages": job.pages, "revision": job.revision,
                        "manual_edits": job.manual_edits,
                    })
                if action == "log":
                    path = job.directory / "processing.log"
                    text = path.read_text(encoding="utf-8", errors="replace")[-20000:] if path.exists() else ""
                    return self.json(200, {"log": text})
                if job.status != "ready":
                    raise ValueError("The processed PDF is not ready.")
                if action == "image":
                    source = query.get("source", [""])[0]
                    if source not in ("original", "redacted"):
                        raise ValueError("Invalid image source.")
                    index = int(query.get("page", ["1"])[0]) - 1
                    with fitz.open(job.original if source == "original" else job.output) as doc:
                        if index < 0 or index >= doc.page_count:
                            raise ValueError("Page number is out of range.")
                        page = doc[index]
                        scale = min(1400 / max(page.rect.width, page.rect.height), 2)
                        image = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False).tobytes("png")
                    return self.respond(200, image, "image/png")
                if action == "search":
                    scope = query.get("scope", ["page"])[0]
                    if scope not in ("page", "all"):
                        raise ValueError("Invalid search scope.")
                    index = int(query.get("page", ["1"])[0]) - 1 if scope == "page" else None
                    matches = find_matches(job.output, query.get("term", [""])[0], index)
                    return self.json(200, {"matches": matches, "revision": job.revision})
                if action == "download":
                    return self.respond(200, job.output.read_bytes(), "application/pdf", {
                        "Content-Disposition": 'attachment; filename="redacted.pdf"',
                    })
                raise FileNotFoundError("Not found.")
        except (ValueError, KeyError, TypeError, fitz.FileDataError) as exc:
            self.json(400, {"error": str(exc)})
        except (PermissionError, FileNotFoundError):
            self.json(404, {"error": "Not found."})
        except OSError as exc:
            self.json(500, {"error": f"File error: {exc}"})

    def do_POST(self) -> None:
        try:
            if self.headers.get("X-Redaction-Request") != self.server.capability:
                raise PermissionError("Not found.")
            parts, query = self.route()
            if parts == ["api", "jobs"]:
                kind = query.get("kind", [""])[0]
                if kind not in ("drawing", "specification"):
                    raise ValueError("Select drawings or specifications.")
                if kind == "specification" and query.get("consent", [""])[0] != "yes":
                    raise ValueError("Confirm the Azure data-sharing notice.")
                content = self.body(MAX_UPLOAD)
                name = query.get("name", ["document.pdf"])[0][:200]
                if not name.lower().endswith(".pdf"):
                    raise ValueError("Select a PDF file.")
                WORK.mkdir(exist_ok=True)
                job_id = uuid.uuid4().hex
                directory = WORK / job_id
                directory.mkdir()
                job = Job(directory, name, kind)
                job.original.write_bytes(content)
                try:
                    job.pages = inspect_pdf(job.original)
                except (ValueError, RuntimeError, fitz.FileDataError):
                    job.original.unlink()
                    directory.rmdir()
                    raise
                with self.server.jobs_lock:
                    self.server.jobs[job_id] = job
                threading.Thread(
                    target=process_job, args=(job, query.get("visual", [""])[0] == "yes"),
                    daemon=True,
                ).start()
                return self.json(202, {"id": job_id})
            if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "apply":
                job = self.job(parts[2])
                data = json.loads(self.body(MAX_JSON))
                if not isinstance(data, dict):
                    raise ValueError("Invalid request.")
                with job.lock:
                    if job.status != "ready":
                        raise ValueError("The processed PDF is not ready.")
                    if data.get("revision") != job.revision:
                        raise ValueError("The PDF changed; refresh the page before applying.")
                    term = data.get("term", "")
                    if not isinstance(term, str):
                        raise ValueError("Invalid search text.")
                    count = apply_manual(
                        job.output, int(data.get("page", 0)) - 1,
                        data.get("boxes", []), term, data.get("scope", "page"),
                    )
                    job.revision += 1
                    job.manual_edits = True
                    return self.json(200, {"count": count, "revision": job.revision})
            raise FileNotFoundError("Not found.")
        except (ValueError, TypeError, json.JSONDecodeError, RuntimeError, fitz.FileDataError) as exc:
            self.json(400, {"error": str(exc)})
        except (PermissionError, FileNotFoundError):
            self.json(404, {"error": "Not found."})
        except OSError as exc:
            self.json(500, {"error": f"File error: {exc}"})


def main() -> None:
    parser = argparse.ArgumentParser(description="Local construction PDF redaction workspace")
    parser.add_argument("--port", type=int, default=0, help="Local port (default: automatic)")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    version = tuple(int(part) for part in fitz.VersionBind.split(".")[:2])
    if not ((1, 24) <= version < (1, 27)):
        raise SystemExit(
            "The review editor requires the drawing engine's PyMuPDF version. "
            "Start it with launch_gui.bat or the drawing environment."
        )
    server = ReviewServer(("127.0.0.1", args.port))
    url = f"http://127.0.0.1:{server.server_port}/{server.capability}/"
    print(f"\nRedaction workspace: {url}\nKeep this terminal open. Press Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping workspace.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
