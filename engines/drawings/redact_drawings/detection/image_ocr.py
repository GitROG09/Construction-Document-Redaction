"""
Optical Character Recognition (OCR) for embedded raster images and scanned stamp blocks.
Uses PyMuPDF's built-in Tesseract engine to extract text directly from image pixels.
"""

from __future__ import annotations

import os
import re
import tempfile
import urllib.request
from pathlib import Path
from typing import List, Tuple, Optional, Sequence

import fitz

from ..core import config
from ..core.glossary import protected, norm
from ..core.geometry import is_titleblock_vocab
from .detectors import DETECTORS, CO_STRONG, CO_SOFT

_TESSDATA_DIR: Optional[str] = None
_TESSDATA_CHECKED: bool = False

GITHUB_TESSDATA_URL = (
    "https://github.com/tesseract-ocr/tessdata_fast/raw/main/eng.traineddata"
)


def get_tessdata_dir() -> Optional[str]:
    """
    Locate or initialize the directory containing eng.traineddata.
    Checks environment variable, standard Windows local data, package resources, and temp.
    If missing, attempts to download eng.traineddata once and caches it locally.
    """
    global _TESSDATA_DIR, _TESSDATA_CHECKED
    if _TESSDATA_CHECKED:
        return _TESSDATA_DIR

    candidate_dirs = []
    # 1. Explicit environment variable
    if "TESSDATA_PREFIX" in os.environ and os.environ["TESSDATA_PREFIX"]:
        candidate_dirs.append(os.environ["TESSDATA_PREFIX"])

    # 2. Local AppData directory
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidate_dirs.append(os.path.join(local_app_data, "tessdata"))

    # 3. Package resources directory
    pkg_res = Path(__file__).resolve().parent.parent / "resources" / "tessdata"
    candidate_dirs.append(str(pkg_res))

    # 4. Standard Windows Tesseract installs
    candidate_dirs.extend([
        r"C:\Program Files\Tesseract-OCR\tessdata",
        r"C:\Program Files (x86)\Tesseract-OCR\tessdata",
        os.path.join(tempfile.gettempdir(), "tessdata"),
    ])

    for cdir in candidate_dirs:
        tfile = os.path.join(cdir, "eng.traineddata")
        if os.path.isfile(tfile) and os.path.getsize(tfile) > 1000:
            _TESSDATA_DIR = cdir
            _TESSDATA_CHECKED = True
            os.environ["TESSDATA_PREFIX"] = cdir
            return _TESSDATA_DIR

    # Not found on disk: attempt auto-download to LOCALAPPDATA or TEMP
    target_dir = os.path.join(local_app_data or tempfile.gettempdir(), "tessdata")
    try:
        os.makedirs(target_dir, exist_ok=True)
        target_file = os.path.join(target_dir, "eng.traineddata")
        urllib.request.urlretrieve(GITHUB_TESSDATA_URL, target_file)
        if os.path.isfile(target_file) and os.path.getsize(target_file) > 1000:
            _TESSDATA_DIR = target_dir
            _TESSDATA_CHECKED = True
            os.environ["TESSDATA_PREFIX"] = target_dir
            return _TESSDATA_DIR
    except Exception:
        pass

    _TESSDATA_CHECKED = True
    return None


def ocr_image_region(page: "fitz.Page", rect: "fitz.Rect", dpi: Optional[int] = None) -> str:
    """
    Render a raster crop of a page region and extract text using PyMuPDF's built-in OCR.
    """
    if not config.RASTER_OCR_ENABLED:
        return ""

    tdir = get_tessdata_dir()
    if not tdir:
        return ""

    dpi = dpi or config.RASTER_OCR_DPI
    try:
        # Render high-resolution pixmap of the image region
        # Reject slivers/hairlines (e.g. CAD hatch lines) to avoid Tesseract scaling overhead
        if rect.width < 20.0 or rect.height < 20.0:
            return ""
        pix = page.get_pixmap(clip=rect, dpi=dpi)
        if pix.width < 40 or pix.height < 40:
            return ""

        # Create lightweight in-memory single-page PDF to run OCR
        m_doc = fitz.open()
        m_page = m_doc.new_page(width=pix.width, height=pix.height)
        m_page.insert_image(m_page.rect, pixmap=pix)

        tp = m_page.get_textpage_ocr(tessdata=tdir, language="eng")
        raw_text = tp.extractText()
        m_doc.close()

        # Clean up whitespace and non-printable characters
        cleaned = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", raw_text)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned
    except Exception:
        return ""


# Regex to spot firm / company names inside image text (e.g. "Acme Studio, LLC")
_OCR_CO_LEGAL = re.compile(
    rf"\b([A-Z][A-Za-z0-9&.'\-]*(?:\s+(?:(?:and|of|the|for)\s+)?[A-Z&][A-Za-z0-9&.'\-]*){{0,5}}"
    rf",?\s+(?:{CO_STRONG}|{CO_SOFT})\.?)(?!\s*:)(?=\W|$)",
    re.IGNORECASE
)


def extract_sensitive_from_ocr(ocr_text: str) -> List[Tuple[str, str, str]]:
    """
    Analyze OCR-extracted text and return sensitive findings:
      [(matched_text, category, confidence), ...]
    """
    if not ocr_text or len(ocr_text.strip()) < 3:
        return []

    findings: List[Tuple[str, str, str]] = []
    seen = set()

    # 1. Match against core sensitive regex detectors (email, phone, address, etc.)
    for cat, conf, rx in DETECTORS:
        for m in rx.finditer(ocr_text):
            val = m.group(1) if (m.lastindex and m.group(1)) else m.group(0)
            val = val.strip(" .,;:-")
            k = norm(val)
            if not val or k in seen or len(val) < 3 or protected(val):
                continue
            seen.add(k)
            findings.append((val, cat, conf))

    # 2. Check for company / firm brand names
    for m in _OCR_CO_LEGAL.finditer(ocr_text):
        val = m.group(1).strip(" .,;:-")
        k = norm(val)
        if not val or k in seen or len(val) < 4 or protected(val):
            continue
        if is_titleblock_vocab(val):
            continue
        seen.add(k)
        findings.append((val, "company_legal", "high"))

    # 3. Explicit check for brand and entity variants (Perkins & Will, Harwood, JJA, etc.)
    for brand_rx in (
        re.compile(r"\bPerkins\s*(?:&|\+|and)?\s*Will\b", re.IGNORECASE),
        re.compile(r"\bHarwood(?:\s+District)?\b", re.IGNORECASE),
        re.compile(r"\bHarry\s+Hines(?:\s+Blvd\.?)?\b", re.IGNORECASE),
        re.compile(r"\bJJA(?:\s*,\s*Inc\.?)?\b", re.IGNORECASE),
        re.compile(r"\bNancy\s+J\.?\s+Esgano\b", re.IGNORECASE),
    ):
        for m in brand_rx.finditer(ocr_text):
            val = m.group(0).strip(" .,;:-")
            k = norm(val)
            if val and k not in seen:
                seen.add(k)
                findings.append((val, "company_brand", "high"))

    # 4. Professional stamp and registration indicators
    stamp_rx = re.compile(
        r"\b(?:LICENSED\s+ARCHITECT|REGISTERED\s+ARCHITECT|PROFESSIONAL\s+ENGINEER|"
        r"STATE\s+OF\s+[A-Za-z]+|COMMONWEALTH\s+OF\s+[A-Za-z]+|SEAL|STAMP|C\d{4,6})\b",
        re.IGNORECASE
    )
    for m in stamp_rx.finditer(ocr_text):
        val = m.group(0).strip(" .,;:-")
        k = norm(val)
        if val and k not in seen:
            seen.add(k)
            findings.append((val, "stamp", "high"))

    return findings
