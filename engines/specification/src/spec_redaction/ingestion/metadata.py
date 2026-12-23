"""
PDF metadata extraction and scrubbing.
"""
import fitz  # PyMuPDF
from typing import List, Dict, Any
import re


class MetadataScrubber:
    """Class wrapper around metadata functions for ingestion pipeline."""
    def __init__(self):
        pass

    def get_metadata_report(self, pdf_path: str) -> Dict[str, Any]:
        """Wrapper method that extracts all metadata."""
        return extract_all_metadata(pdf_path)



def extract_all_metadata(pdf_path: str) -> Dict[str, Any]:
    """
    Extract all metadata from PDF including hidden data.

    Args:
        pdf_path: Path to the PDF file

    Returns:
        Dictionary containing all metadata and hidden data
    """
    doc = fitz.open(pdf_path)

    metadata = {
        "info_dict": doc.metadata,  # Standard PDF info dictionary
        "xmp": None,  # XMP metadata
        "annotations": [],
        "bookmarks": [],
        "embedded_files": [],
        "page_labels": []
    }

    # Extract XMP metadata
    try:
        xmp_string = doc.xmp_metadata()
        if xmp_string:
            metadata["xmp"] = xmp_string
    except:
        pass  # XMP might not be present

    # Extract annotations
    for page_num in range(len(doc)):
        page = doc[page_num]
        annots = page.annots()
        if annots:
            for annot in annots:
                metadata["annotations"].append({
                    "page": page_num + 1,
                    "type": annot.type[0],  # Get the type name
                    "content": annot.info.get("content", ""),
                    "rect": annot.rect,
                    "flags": annot.flags
                })

    # Extract bookmarks/outline
    try:
        outline = doc.get_toc()
        if outline:
            metadata["bookmarks"] = outline
    except:
        pass

    # Extract embedded files
    try:
        ef_list = doc.embfile_names()
        for ef_name in ef_list:
            ef = doc.embfile_get(ef_name)
            metadata["embedded_files"].append({
                "name": ef_name,
                "size": len(ef) if ef else 0,
                "description": ""  # Could extract more if needed
            })
    except:
        pass

    # PyMuPDF exposes page-label ranges only on versions that implement
    # get_page_labels; do not call the non-existent per-page API.
    if hasattr(doc, "get_page_labels"):
        metadata["page_labels"] = doc.get_page_labels()

    doc.close()
    return metadata


def scrub_metadata(pdf_path: str, output_path: str = None) -> str:
    """
    Create a copy of PDF with metadata scrubbed.

    Args:
        pdf_path: Path to input PDF
        output_path: Path for output PDF (if None, overwrites input)

    Returns:
        Path to the scrubbed PDF
    """
    if output_path is None:
        output_path = pdf_path

    doc = fitz.open(pdf_path)

    # Clear metadata
    doc.set_metadata({
        "author": "",
        "creator": "",
        "producer": "",
        "title": "",
        "subject": "",
        "keywords": "",
        "creationDate": "",
        "modDate": "",
        "trapped": ""
    })

    # Remove XMP metadata
    try:
        doc.set_xmp_metadata("")
    except:
        pass

    # Remove annotations
    for page_num in range(len(doc)):
        page = doc[page_num]
        annots = list(page.annots() or [])
        if annots:
            for annot in annots:
                page.delete_annot(annot)

    # Remove bookmarks/outline
    try:
        doc.set_toc([])
    except:
        pass

    # Remove embedded files
    try:
        ef_list = doc.embfile_names()
        for ef_name in ef_list:
            doc.embfile_del(ef_name)
    except:
        pass

    doc.save(output_path, garbage=4, deflate=True, clean=True)
    doc.close()

    return output_path


def detect_hidden_content(pdf_path: str) -> Dict[str, Any]:
    """
    Detect hidden or problematic content in PDF.

    Args:
        pdf_path: Path to the PDF file

    Returns:
        Dictionary with flags for various content types
    """
    doc = fitz.open(pdf_path)

    flags = {
        "has_annotations": False,
        "has_bookmarks": False,
        "has_embedded_files": False,
        "has_xmp": False,
        "has_page_labels": False,
        "scanned_pages": [],
        "empty_text_pages": [],
        "image_only_pages": []
    }

    # Check for XMP
    try:
        xmp = doc.xmp_metadata()
        if xmp and len(xmp.strip()) > 0:
            flags["has_xmp"] = True
    except:
        pass

    # Check each page
    for page_num in range(len(doc)):
        page = doc[page_num]

        # Check for annotations
        if page.annots():
            flags["has_annotations"] = True

        # Check for text vs image content
        text = page.get_text().strip()
        image_list = page.get_images()

        if not text and image_list:
            flags["image_only_pages"].append(page_num + 1)
        elif not text and not image_list:
            flags["empty_text_pages"].append(page_num + 1)

        # Very short text might indicate scanned content
        if text and len(text) < 50:  # Arbitrary threshold
            flags["scanned_pages"].append(page_num + 1)

    # Check for bookmarks
    try:
        outline = doc.get_toc()
        if outline and len(outline) > 0:
            flags["has_bookmarks"] = True
    except:
        pass

    # Check for embedded files
    try:
        ef_list = doc.embfile_names()
        if ef_list and len(ef_list) > 0:
            flags["has_embedded_files"] = True
    except:
        pass

    doc.close()
    return flags