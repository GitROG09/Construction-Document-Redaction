"""
Pre-flight checks for PDF documents to detect scanning, images, and other issues.
"""
import fitz  # PyMuPDF
from typing import List, Dict, Any, Tuple
import re


def check_pdf_quality(pdf_path: str) -> Dict[str, Any]:
    """
    Perform quality checks on PDF to detect scanning, embedded images, etc.

    Args:
        pdf_path: Path to the PDF file

    Returns:
        Dictionary with quality flags and recommendations
    """
    doc = fitz.open(pdf_path)

    results = {
        "is_scanned": False,
        "has_embedded_images": False,
        "has_vector_content": False,
        "text_ratio": 0.0,
        "recommendations": [],
        "warnings": [],
        "page_details": []
    }

    total_text_chars = 0
    total_page_area = 0
    pages_with_little_text = 0
    pages_with_many_images = 0

    for page_num in range(len(doc)):
        page = doc[page_num]
        page_rect = page.rect
        page_area = page_rect.width * page_rect.height
        total_page_area += page_area

        # Get text content
        text = page.get_text()
        text_chars = len(text.strip())
        total_text_chars += text_chars

        # Get images
        image_list = page.get_images()
        image_count = len(image_list)

        # Get vector drawings/countries
        drawings = page.get_drawings()
        vector_count = len(drawings)

        # Analyze this page
        page_info = {
            "page_number": page_num + 1,
            "text_chars": text_chars,
            "image_count": image_count,
            "vector_count": vector_count,
            "text_density": text_chars / max(page_area, 1) * 10000  # chars per 10k units
        }
        results["page_details"].append(page_info)

        # Heuristics for scanned content
        if text_chars < 50 and image_count > 0:
            pages_with_little_text += 1
            results["warnings"].append(f"Page {page_num + 1}: Very little text, likely scanned")

        if image_count > 5:
            pages_with_many_images += 1
            results["warnings"].append(f"Page {page_num + 1}: High number of images ({image_count})")

        if vector_count > 10:
            results["has_vector_content"] = True

    # Overall assessments
    if len(doc) > 0:
        results["text_ratio"] = total_text_chars / max(total_page_area, 1) * 10000

        # Consider scanned if very low text density across document
        if results["text_ratio"] < 1.0:  # Arbitrary threshold
            results["is_scanned"] = True
            results["recommendations"].append("Document appears to be scanned - consider OCR preprocessing")

        if pages_with_little_text > len(doc) * 0.5:  # More than half pages have little text
            results["is_scanned"] = True
            results["recommendations"].append("Majority of pages have minimal text - likely scanned document")

    if total_page_area > 0:
        image_area_estimate = sum([len(page.get_images()) * 10000 for page in doc])  # Rough estimate
        if image_area_estimate > total_page_area * 0.3:  # Images cover more than 30% of area
            results["has_embedded_images"] = True
            results["recommendations"].append("Document contains significant embedded images")

    # Specific warnings
    if results["is_scanned"]:
        results["warnings"].append("Scanned PDF detected - text extraction may be incomplete or inaccurate")

    if results["has_embedded_images"]:
        results["warnings"].append("Embedded images detected - these may contain logos, stamps, or other identifying information")

    doc.close()
    return results


def needs_ocr_preprocessing(pdf_path: str) -> bool:
    """
    Determine if PDF needs OCR preprocessing.

    Args:
        pdf_path: Path to the PDF file

    Returns:
        True if OCR preprocessing is recommended
    """
    quality = check_pdf_quality(pdf_path)
    return quality["is_scanned"] or len(quality["warnings"]) > 0