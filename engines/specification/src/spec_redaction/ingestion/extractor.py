"""PDF text extraction with the original word geometry preserved."""
import os
import re
from typing import Any, Dict, List

import fitz

from ..models.document import Document, ImageWord, Span, TextBlock, ZoneType


def extract_text_with_coordinates(pdf_path: str, ocr_identity_images: bool = False,
                                  detect_graphics: bool = True) -> Document:
    """Extract searchable words and exact rectangles from a PDF."""
    pdf = fitz.open(pdf_path)
    blocks: List[TextBlock] = []
    spans: List[Span] = []
    page_heights: List[float] = []
    image_ocr_cache = {}
    global_char = 0

    for page_index, page in enumerate(pdf):
        page_number = page_index + 1
        page_height = page.rect.height
        page_heights.append(page_height)
        page_width = page.rect.width
        words = page.get_text("words", sort=True)
        rendered_ocr = not words and ocr_identity_images
        if rendered_ocr:
            words = _ocr_page_words(page)
            rectangles = {}
            for word in words:
                rectangle = fitz.Rect(word[:4])
                rectangles[word[5]] = rectangles[word[5]] | rectangle if word[5] in rectangles else rectangle
            dict_blocks = [
                {"type": 0, "bbox": list(rectangles.get(index, fitz.Rect()))}
                for index in range(max(rectangles, default=-1) + 1)
            ]
        else:
            dict_blocks = page.get_text("dict", sort=True).get("blocks", [])
        native_words = list(words)
        image_blocks = {}
        seal_blocks = set()
        seal_page = detect_graphics and bool(re.search(
            r"\b(?:SEALS?\s+PAGE|DESIGN\s+PROFESSIONALS?\s+OF\s+RECORD|"
            r"PROFESSIONAL\s+(?:SEALS?|CERTIFICATIONS?))\b",
            " ".join(word[4] for word in native_words), re.I,
        ))
        seal_regions = _seal_register_regions(page, native_words) if seal_page else []
        for region in seal_regions:
            block_number = len(dict_blocks)
            dict_blocks.append({"type": 0, "bbox": list(region)})
            image_blocks[block_number] = (list(region), 1, [])
            seal_blocks.add(block_number)
            words.append(tuple(region) + ("[professional_seal]", block_number, 0, 0))
        if ocr_identity_images or seal_page:
            try:
                masks = {image[0]: image[1] for image in page.get_images(full=True)}
                for image in page.get_image_info(xrefs=True):
                    image_rect = fitz.Rect(image["bbox"])
                    if image_rect.is_empty or not image_rect.intersects(page.rect):
                        continue
                    if any((image_rect & region).get_area() >= image_rect.get_area() * 0.9 for region in seal_regions):
                        continue
                    if rendered_ocr:
                        continue
                    if seal_page and _seal_near_license(native_words, image_rect, page.rect):
                        block_number = len(dict_blocks)
                        dict_blocks.append({"type": 0, "bbox": list(image_rect)})
                        image_blocks[block_number] = (list(image_rect), 1, [])
                        seal_blocks.add(block_number)
                        words.append(tuple(image_rect) + ("[professional_seal]", block_number, 0, 0))
                        continue
                    if not ocr_identity_images or rendered_ocr:
                        continue
                    xref = image.get("xref", 0)
                    mask = masks.get(xref, 0)
                    cache_key = (image["digest"], mask) if xref else (page_index, tuple(image_rect))
                    transform = fitz.Matrix(image["transform"])
                    if cache_key not in image_ocr_cache:
                        if xref:
                            pixmap = fitz.Pixmap(pdf, xref)
                            if pixmap.n - pixmap.alpha > 3:
                                pixmap = fitz.Pixmap(fitz.csRGB, pixmap)
                            if mask:
                                pixmap = fitz.Pixmap(pixmap, fitz.Pixmap(pdf, mask))
                            if pixmap.alpha:
                                with fitz.open() as image_pdf:
                                    image_page = image_pdf.new_page(width=pixmap.width, height=pixmap.height)
                                    image_page.insert_image(image_page.rect, pixmap=pixmap)
                                    pixmap = image_page.get_pixmap(alpha=False)
                        else:
                            visible = image_rect & page.rect
                            pixmap = page.get_pixmap(clip=visible, dpi=200, alpha=False)
                        image_ocr_cache[cache_key] = _ocr_image_words(pixmap)
                    if not xref:
                        visible = image_rect & page.rect
                        transform = fitz.Matrix(visible.width, 0, 0, visible.height, visible.x0, visible.y0)
                    recognized = image_ocr_cache[cache_key]
                    mapped_blocks = {}
                    image_words = []
                    for word in recognized:
                        rect = (fitz.Rect(word[:4]) * transform) & image_rect & page.rect
                        if rect.is_empty:
                            continue
                        if len(recognized) <= 12:
                            image_words.append(ImageWord(text=word[4], bbox=list(rect)))
                        source_block = word[5]
                        if source_block not in mapped_blocks:
                            mapped_blocks[source_block] = len(dict_blocks)
                            dict_blocks.append({"type": 0, "bbox": list(rect)})
                            image_blocks[len(dict_blocks) - 1] = (list(image_rect), len(recognized), image_words)
                        block_number = mapped_blocks[source_block]
                        dict_blocks[block_number]["bbox"] = list(
                            fitz.Rect(dict_blocks[block_number]["bbox"]) | rect
                        )
                        words.append(tuple(rect) + (word[4], block_number, word[6], word[7]))
            except (RuntimeError, ValueError) as error:
                pdf.close()
                raise RuntimeError(
                    "OCR of embedded document images failed; install/configure Tesseract "
                    "and check source images before releasing PDFs with rasterized identity text."
                ) from error
        # Build blocks from the same word stream used for spans. This keeps
        # detector character offsets and redaction geometry in sync.
        for block_number, block in enumerate(dict_blocks):
            if block.get("type") != 0:
                continue
            bbox = block.get("bbox", [0, 0, 0, 0])
            block_words = [word for word in words if word[5] == block_number]
            if not block_words:
                continue
            block_text = " ".join(word[4] for word in block_words)
            zone = _determine_zone(bbox, page_height, page_width)
            blocks.append(TextBlock(
                text=block_text,
                page_number=page_number,
                bbox=list(bbox),
                zone=zone,
                block_number=block_number,
            ))
            block_number += 1

        # PyMuPDF word tuples are x0,y0,x1,y1,text,block,line,word.
        current_block = current_line = None
        for word in words:
            x0, y0, x1, y1, text, word_block, line_number, word_number = word[:8]
            if not text:
                continue
            if current_block is not None and (
                word_block != current_block or line_number != current_line
            ):
                global_char += 1  # newline between lines/blocks
            elif current_block is not None:
                global_char += 1  # space between words
            start = global_char
            global_char += len(text)
            current_block, current_line = word_block, line_number
            zone = _determine_zone([x0, y0, x1, y1], page_height, page_width)
            spans.append(Span(
                text=text,
                start_char=start,
                end_char=global_char,
                page_number=page_number,
                bbox=[x0, y0, x1, y1],
                zone=zone,
                block_number=word_block,
                line_number=line_number,
                word_number=word_number,
                font_size=_font_size_for_word(page, word),
                has_superscript_suffix=not (rendered_ocr or word_block in image_blocks)
                and _word_has_superscript_suffix(dict_blocks, word),
                is_ocr=rendered_ocr or word_block in image_blocks,
                image_bbox=image_blocks.get(word_block, (None, 0))[0],
                image_word_count=image_blocks.get(word_block, (None, 0))[1],
                image_words=image_blocks.get(word_block, (None, 0, []))[2],
                image_kind="professional_seal" if word_block in seal_blocks else None,
            ))
        if words:
            global_char += 1

    metadata = pdf.metadata
    page_count = len(pdf)
    pdf.close()
    return Document(
        filename=os.path.basename(pdf_path),
        page_count=page_count,
        text_blocks=blocks,
        spans=spans,
        metadata=metadata,
        page_heights=page_heights,
    )


def _word_has_superscript_suffix(blocks: List[Dict[str, Any]], word: tuple) -> bool:
    match = re.fullmatch(r"([A-Za-z]{4,24})(\d{1,2})", word[4].strip(".,:;()[]"))
    if not match:
        return False
    rectangle = fitz.Rect(word[:4])
    for block in blocks:
        if block.get("type") != 0 or not rectangle.intersects(fitz.Rect(block["bbox"])):
            continue
        for line in block.get("lines", []):
            parts = [span for span in line.get("spans", [])
                     if rectangle.intersects(fitz.Rect(span["bbox"]))]
            if any(span.get("flags", 0) & 1 and span.get("text", "").strip() == match.group(2)
                   for span in parts) and any(
                not span.get("flags", 0) & 1 and match.group(1) in span.get("text", "")
                for span in parts
            ):
                return True
    return False


def _seal_register_regions(page, words):
    text = " ".join(word[4] for word in words)
    if not re.search(r"\b(?:Architect|(?:Civil|Structural|Mechanical|Electrical|Consulting)\s+Engineer)\b", text, re.I):
        return []
    drawings = [drawing for drawing in page.get_drawings()
                if drawing["rect"].get_area() < page.rect.get_area() * 0.5]
    regions = []
    for rect in page.cluster_drawings(drawings=drawings):
        if (rect.width >= 60 and rect.height >= 60 and 0.6 <= rect.width / rect.height <= 1.6
                and rect.height <= page.rect.height * 0.3 and rect.get_area() <= page.rect.get_area() * 0.1):
            regions.append(rect + (-1, -1, 1, 1))
    return regions


def _seal_near_license(words, image_rect, page_rect):
    if (image_rect.width < 30 or image_rect.height < 30
            or not 0.6 <= image_rect.width / image_rect.height <= 1.6
            or image_rect.height > page_rect.height * 0.25
            or image_rect.get_area() > page_rect.get_area() * 0.08):
        return False
    lines = {}
    for word in words:
        lines.setdefault((word[5], word[6]), []).append(word)
    for line in lines.values():
        text = " ".join(word[4] for word in line)
        if not re.search(r"\b(?:License|Registration|Certificate)\s*(?:No\.?|Number|#)?\s*[:.]?\s*\d{3,8}\b", text, re.I):
            continue
        rect = fitz.Rect(
            min(word[0] for word in line), min(word[1] for word in line),
            max(word[2] for word in line), max(word[3] for word in line),
        )
        if (0 <= image_rect.y0 - rect.y1 <= max(48, image_rect.height * 0.75)
                and rect.x1 > image_rect.x0 and rect.x0 < image_rect.x1):
            return True
    return bool(re.search(
        r"\b(?:(?:Civil|Structural|Mechanical|Electrical|Consulting)\s+Engineer|Architect)\b",
        " ".join(word[4] for word in words), re.I,
    ))


def _ocr_page_words(page: fitz.Page) -> List[tuple]:
    """Recognize sideways scans while returning unrotated PDF word coordinates."""
    import cv2
    import numpy as np
    from wordfreq import zipf_frequency

    rotation = page.rotation
    try:
        page.set_rotation(0)
        bounds = page.rect
        pixmap = page.get_pixmap(dpi=200, alpha=False)
        pixels = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width, 3)
        selected_words, selected_rotation, best_score = [], 0, -1.0
        for angle, operation in ((0, None), (90, cv2.ROTATE_90_CLOCKWISE),
                                 (180, cv2.ROTATE_180), (270, cv2.ROTATE_90_COUNTERCLOCKWISE)):
            oriented = pixels if operation is None else cv2.rotate(pixels, operation)
            candidate = fitz.Pixmap(fitz.csRGB, oriented.shape[1], oriented.shape[0], oriented.tobytes(), False)
            words = _ocr_image_words(candidate)
            recognized = [re.sub(r"[^A-Za-z]", "", word[4]).lower() for word in words]
            trusted = [text for text in recognized if len(text) >= 3 and zipf_frequency(text, "en") >= 3]
            score = sum(len(text) * (zipf_frequency(text, "en") - 2) for text in trusted)
            if angle == 0 or len(trusted) >= 3 and score > best_score * 1.2:
                selected_words, selected_rotation, best_score = words, angle, score
            if angle == 0 and len(trusted) >= 8 and len(trusted) >= len(words) * 0.65:
                break
        matrix = fitz.Matrix(1, 1).prerotate(selected_rotation)
        rotated = fitz.Rect(0, 0, 1, 1) * matrix
        matrix *= fitz.Matrix(1, 0, 0, 1, -rotated.x0, -rotated.y0)
        inverse = ~matrix
        recovered = []
        for word in selected_words:
            unit = fitz.Rect(word[:4]) * inverse
            rectangle = fitz.Rect(bounds.x0 + unit.x0 * bounds.width, bounds.y0 + unit.y0 * bounds.height,
                                  bounds.x0 + unit.x1 * bounds.width, bounds.y0 + unit.y1 * bounds.height) & bounds
            longest = max(rectangle.width, rectangle.height)
            if (longest > max(bounds.width, bounds.height) / 2
                    and longest > 40 * min(rectangle.width, rectangle.height)
                    and len(re.sub(r"[^A-Za-z0-9]", "", word[4])) <= 4):
                continue
            if not rectangle.is_empty:
                recovered.append(tuple(rectangle) + tuple(word[4:]))
        return recovered
    finally:
        page.set_rotation(rotation)


def _ocr_image_words(pixmap: fitz.Pixmap) -> List[tuple]:
    if min(pixmap.width, pixmap.height) < 3:
        return []
    pixmap.set_dpi(200, 200)
    try:
        with fitz.open("pdf", pixmap.pdfocr_tobytes()) as recognized:
            page = recognized[0]
            return [
                tuple(value / (page.rect.width if index % 2 == 0 else page.rect.height)
                      for index, value in enumerate(word[:4])) + tuple(word[4:])
                for word in page.get_text("words", sort=True)
            ]
    except Exception:
        return []


def _font_size_for_word(page: fitz.Page, word: tuple) -> float:
    """Return the source font size when available, with a safe geometry fallback."""
    # Word rectangles are reliable even when a PDF has mixed fonts. The
    # rectangle height is a safer insertion-size estimate than the first
    # span found in a block.
    return max(1.0, float(word[3] - word[1]))


def _determine_zone(bbox: List[float], page_height: float, page_width: float) -> ZoneType:
    x0, y0, x1, y1 = bbox
    if y1 < page_height * 0.1:
        return ZoneType.HEADER
    if y0 > page_height * 0.9:
        return ZoneType.FOOTER
    if x0 < page_width * 0.05 or x1 > page_width * 0.95:
        return ZoneType.MARGIN
    return ZoneType.BODY


def _extract_metadata(pdf_path: str) -> Dict[str, Any]:
    pdf = fitz.open(pdf_path)
    metadata = pdf.metadata
    pdf.close()
    return metadata
